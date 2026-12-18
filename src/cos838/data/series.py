"""Série diária do contrato negociado, a mesma para todos os modelos.

No pregão t, negocia-se o vencimento com mais contratos em aberto no fechamento de t−1 (desempate: o mais
próximo). O alvo é ΔF_t = ajuste_{t+1} − ajuste_t no MESMO ticker, de modo que a troca de vencimento não
cria saltos. Os ajustes passados de cada linha vão só até t−1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cos838.config import carregar, periodo
from cos838.data.raw import ler_b3


def data_vencimento(venc: pd.Series, regra) -> pd.Series:
    """'AAAA-MM' → data de vencimento: dia fixo do mês ou "ultimo_util" (último dia útil)."""
    if regra == "ultimo_util":
        fim = pd.to_datetime(venc + "-01") + pd.offsets.MonthEnd(0)
        return fim - pd.to_timedelta(np.maximum(fim.dt.weekday - 4, 0), unit="D")
    return pd.to_datetime(venc + f"-{int(regra):02d}")


def montar_serie(ativo: str, n_passados: int = 21) -> pd.DataFrame:
    cfg = carregar(ativo)
    b3 = ler_b3(ativo).dropna(subset=["ajuste"])
    b3["data"] = pd.to_datetime(b3["data"])
    b3["venc_dt"] = data_vencimento(b3["vencimento"], cfg["dia_vencimento"])
    # os contratos em aberto publicados em D são os do fim de D: na decisão de t só se conhece o de t−1
    oi = b3.pivot_table(index="data", columns="ticker", values="contratos_abertos", aggfunc="last")
    oi_ant = oi.sort_index().shift(1).stack().rename("oi").reset_index()
    b3 = b3.merge(oi_ant, on=["data", "ticker"], how="left")
    b3["oi"] = b3["oi"].fillna(0)

    datas = np.sort(b3["data"].unique())
    prox = dict(zip(datas[:-1], datas[1:]))
    ant = dict(zip(datas[1:], datas[:-1]))
    escolhido = (
        b3.sort_values(["data", "oi", "venc_dt"], ascending=[True, False, True]).groupby("data", as_index=False).first()
    )
    aj = b3.set_index(["data", "ticker"])["ajuste"]
    sit = b3.set_index(["data", "ticker"])["situacao_ajuste"]

    def ajuste_em(d, tk):
        return aj.get((d, tk), np.nan) if d is not None else np.nan

    linhas = []
    for r in escolhido.itertuples():
        t, tk = r.data, r.ticker
        t1 = prox.get(t)
        passados, d = [], ant.get(t)
        for _ in range(n_passados):  # ajustes de t−1, t−2, ... no mesmo ticker
            passados.append(ajuste_em(d, tk))
            d = ant.get(d) if d is not None else None
        linhas.append(
            {
                "data": t,
                "ticker": tk,
                "ajuste": r.ajuste,
                "ajuste_t1": ajuste_em(t1, tk),
                "data_t1": t1,
                "provisorio": (sit.get((t, tk)) == "P") or (sit.get((t1, tk)) == "P"),
                "dias_venc": (r.venc_dt - t).days,
                "aj_m1": passados[0],
                "aj_m2": passados[1],
                "aj_m6": passados[5],
                "rets_20": np.diff(np.log(np.array(passados[::-1], dtype=float))),
            }
        )
    s = pd.DataFrame(linhas)
    s["delta"] = s["ajuste_t1"] - s["ajuste"]
    s["troca"] = (s["ticker"] != s["ticker"].shift()) & (s.index > 0)
    s = s.dropna(subset=["delta"]).reset_index(drop=True)  # sem ajuste em t+1 (contrato vencido)
    s["teto"] = s["delta"].abs() * cfg["tamanho_contrato"]
    s["periodo"] = s["data"].map(periodo)
    s.attrs["ativo"] = ativo
    return s


def retornos_realizados(ativo: str) -> pd.Series:
    """ln(ajuste_{t+1}/ajuste_t) do contrato da série, indexado pela data em que fica conhecido (t+1)."""
    s = montar_serie(ativo)
    return pd.Series(
        np.log(s["ajuste_t1"].values / s["ajuste"].values), index=pd.to_datetime(s["data_t1"])
    ).sort_index()
