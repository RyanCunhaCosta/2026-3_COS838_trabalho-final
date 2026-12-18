"""Baixa os dados brutos públicos para dados/brutos/ (já incluídos no repositório).

Uso:
    uv run python -m cos838.data.download b3 [--ativos milho boi cafe soja]   # ajustes da B3, um arquivo por pregão
    uv run python -m cos838.data.download externos                            # Yahoo, PTAX (BCB) e chuva (Open-Meteo)

B3: arquivo público "Pesquisa por pregão" (BVBG.086), disponível a partir de 2018-01-02. Cada pregão é
baixado uma vez para dados/cache/b3/ (retomável) e depois consolidado por ativo e ano.
Externos: as séries que aparecem em [[contexto]] nos ativos/*.toml, a PTAX de venda e a chuva dos polos.
"""

from __future__ import annotations

import argparse
import io
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import requests

from cos838.config import ATIVOS, BRUTOS, RAIZ, carregar
from cos838.data.raw import caminho_externo

UA = {"User-Agent": "Mozilla/5.0 (pesquisa academica)"}
INICIO, FIM = date(2018, 1, 2), date(2026, 10, 31)
CACHE = RAIZ / "dados" / "cache" / "b3"
URL_B3 = "https://www.b3.com.br/pesquisapregao/download?filelist=PR{:%y%m%d}.zip,"
MESES = {c: i + 1 for i, c in enumerate("FGHJKMNQUVXZ")}  # letra do vencimento → mês
CAMPOS = {  # tag do XML → coluna
    "AdjstdQt": "ajuste",
    "PrvsAdjstdQt": "ajuste_anterior",
    "AdjstdQtStin": "situacao_ajuste",
    "FrstPric": "abertura",
    "MinPric": "minimo",
    "MaxPric": "maximo",
    "LastPric": "ultimo",
    "TradAvrgPric": "medio",
    "RglrTraddCtrcts": "contratos",
    "TradQty": "negocios",
    "OpnIntrst": "contratos_abertos",
    "NtlFinVol": "volume_brl",
}
POLOS = {  # (latitude, longitude) dos polos de chuva usados em [[contexto]] do tipo chuva7
    "sorriso_mt": (-12.55, -55.71),
    "rio_verde_go": (-17.79, -50.92),
    "cascavel_pr": (-24.96, -53.46),
    "des_moines_ia": (41.59, -93.62),
    "champaign_il": (40.12, -88.24),
}


# ------------------------------------------------------------------------------------------ B3


def _get(url: str, **kw) -> requests.Response:
    for tentativa in range(4):
        try:
            r = requests.get(url, headers=UA, timeout=180, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if tentativa == 3:
                raise
            time.sleep(5 * 2**tentativa)


def xml_do_pregao(dia: date) -> bytes | None:
    """XML do boletim do dia (a última versão publicada), ou None em feriado."""
    externo = zipfile.ZipFile(io.BytesIO(_get(URL_B3.format(dia)).content))
    if not externo.namelist():
        return None
    interno = zipfile.ZipFile(io.BytesIO(externo.read(externo.namelist()[0])))
    xmls = sorted(n for n in interno.namelist() if n.endswith(".xml"))
    return interno.read(xmls[-1]) if xmls else None


def extrair(xml: bytes, dia: date, produtos: dict[str, str]) -> pd.DataFrame:
    """Linhas dos futuros (sem opções) dos produtos {código B3: ativo} no pregão `dia`."""
    futuro = re.compile(r"^(%s)([FGHJKMNQUVXZ])(\d{2})$" % "|".join(produtos))
    linhas = []
    for blk in re.findall(rb"<PricRpt>.*?</PricRpt>", xml, flags=re.DOTALL):
        bloco = blk.decode("utf-8")
        ticker = re.search(r"<TckrSymb>([^<]+)<", bloco).group(1)
        m = futuro.match(ticker)
        if not m or re.search(r"<Dt>([^<]+)<", bloco).group(1) != dia.isoformat():
            continue  # o arquivo também traz linhas do pregão seguinte
        reg = {
            "ativo": produtos[m.group(1)],
            "data": dia.isoformat(),
            "ticker": ticker,
            "vencimento": f"20{m.group(3)}-{MESES[m.group(2)]:02d}",
        }
        for tag, col in CAMPOS.items():
            v = re.search(rf"<{tag}(?: [^>]*)?>([^<]+)<", bloco)
            reg[col] = v.group(1) if v else None
        linhas.append(reg)
    df = pd.DataFrame(linhas, columns=["ativo", "data", "ticker", "vencimento", *CAMPOS.values()])
    num = [c for c in CAMPOS.values() if c != "situacao_ajuste"]
    df[num] = df[num].apply(pd.to_numeric)
    return df.drop_duplicates(["data", "ticker"], keep="last")


def baixar_b3(ativos: list[str], workers: int = 4) -> None:
    produtos = {carregar(a)["b3_produto"]: a for a in ativos}
    CACHE.mkdir(parents=True, exist_ok=True)
    dias = [INICIO + timedelta(k) for k in range((FIM - INICIO).days + 1)]
    dias = [d for d in dias if d.weekday() < 5 and not any(CACHE.glob(f"{d}.*"))]

    def um_dia(d: date) -> None:
        xml = xml_do_pregao(d)
        if xml is None:
            (CACHE / f"{d}.vazio").touch()
        else:
            extrair(xml, d, produtos).to_parquet(CACHE / f"{d}.parquet", index=False)

    print(f"B3: {len(dias)} dias a baixar", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(um_dia, dias))
    df = pd.concat([pd.read_parquet(a) for a in sorted(CACHE.glob("*.parquet"))], ignore_index=True)
    for (ativo, ano), g in df.groupby(["ativo", df["data"].str[:4]]):
        p = BRUTOS / "b3" / f"ativo={ativo}" / f"ano={ano}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        g.sort_values(["data", "vencimento"]).to_parquet(p, index=False)
    print(df.groupby("ativo")["data"].nunique().rename("pregões").to_string())


# ------------------------------------------------------------------------------------ externos


def _gravar(df: pd.DataFrame, fonte: str, serie: str) -> None:
    p = caminho_externo(fonte, serie)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.assign(fonte=fonte, serie=serie).to_parquet(p, index=False)
    print(f"{fonte}/{serie}: {len(df)} dias")


def baixar_externos(inicio: str = "2015-01-01") -> None:
    import yfinance as yf

    fim = (FIM + timedelta(1)).isoformat()
    contexto = [c for a in ATIVOS for c in carregar(a).get("contexto", [])]
    for tk in sorted({c["serie"] for c in contexto if c["tipo"] == "yahoo_brl"}):
        d = yf.download(tk, start=inicio, end=fim, auto_adjust=False, progress=False, threads=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d.reset_index().rename(columns=str.lower).rename(columns={"date": "data", "close": "valor"})
        d["data"] = pd.to_datetime(d["data"]).dt.strftime("%Y-%m-%d")
        _gravar(d.dropna(subset=["valor"]), "yahoo", tk)

    partes = []
    for ano in range(int(inicio[:4]), FIM.year + 1):
        a, b = max(date.fromisoformat(inicio), date(ano, 1, 1)), min(FIM, date(ano, 12, 31))
        r = _get(
            "https://api.bcb.gov.br/dados/serie/bcdata.sgs.1/dados",
            params={"formato": "json", "dataInicial": f"{a:%d/%m/%Y}", "dataFinal": f"{b:%d/%m/%Y}"},
        )
        partes.append(pd.DataFrame(r.json()))
    d = pd.concat(partes)
    d = pd.DataFrame(
        {"data": pd.to_datetime(d["data"], dayfirst=True).dt.strftime("%Y-%m-%d"), "valor": d["valor"].astype(float)}
    )
    _gravar(d, "bcb", "ptax_venda")

    for polo in sorted({p for c in contexto if c["tipo"] == "chuva7" for p in c["polos"]}):
        lat, lon = POLOS[polo]
        r = _get(
            "https://archive-api.open-meteo.com/v1/archive",
            params={
                "latitude": lat,
                "longitude": lon,
                "start_date": inicio,
                "end_date": FIM.isoformat(),
                "daily": "precipitation_sum",
                "timezone": "America/Sao_Paulo",
            },
        )
        d = pd.DataFrame(r.json()["daily"]).rename(columns={"time": "data", "precipitation_sum": "valor"})
        _gravar(d, "openmeteo", polo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fonte", choices=["b3", "externos"])
    ap.add_argument("--ativos", nargs="+", default=ATIVOS, choices=ATIVOS)
    a = ap.parse_args()
    baixar_b3(a.ativos) if a.fonte == "b3" else baixar_externos()


if __name__ == "__main__":
    main()
