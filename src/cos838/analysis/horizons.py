"""Outros horizontes de decisão (exploratório, só treino e validação; o teste não é montado).

Uso:
    uv run python -m cos838.analysis.horizons          →  resultados/horizontes.md (lê as respostas gravadas do L)
    uv run python -m cos838.analysis.horizons --llm    # chama o Ollama para as datas que faltarem

Alvo: ajuste(t+h) − ajuste(t) no mesmo ticker; uma decisão a cada h pregões dentro de cada período, sem
sobreposição, para que as posições sejam independentes e o % do teto comparável entre horizontes. B0: momento
de 1, 5 ou 20 pregões, escolhido no treino pelo maior acerto médio anual; "sempre compra" como referência.
L: o prompt escolhido para o teste diário (anonimizado, probabilidade), com o horizonte trocado no texto.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from cos838.analysis import common as C
from cos838.config import RESULTADOS, carregar
from cos838.data.raw import ler_b3
from cos838.llm import client
from cos838.llm import decide as L
from cos838.llm import prompts as P
from cos838.results.metrics import metricas

HORIZONTES = [1, 5, 21]


def com_horizonte(s: pd.DataFrame, ativo: str, h: int) -> pd.DataFrame:
    """Troca delta e teto pelos do horizonte h e mantém uma decisão a cada h pregões por período."""
    b = ler_b3(ativo).dropna(subset=["ajuste"])
    b["data"] = pd.to_datetime(b["data"])
    aj = b.pivot_table(index="data", columns="ticker", values="ajuste", aggfunc="last").sort_index()
    pos = {d: i for i, d in enumerate(aj.index)}
    futuro = [aj[r.ticker].iat[pos[r.data] + h] if pos[r.data] + h < len(aj) else np.nan for r in s.itertuples()]
    s = s.assign(delta=np.array(futuro) - s["ajuste"].values).dropna(subset=["delta"])
    s["teto"] = s["delta"].abs() * carregar(ativo)["tamanho_contrato"]
    return pd.concat([g.iloc[::h] for _, g in s.groupby("periodo", sort=False)])


def regras(s: pd.DataFrame) -> dict[str, pd.Series]:
    r = np.stack([np.asarray(x) for x in s["rets_pct"]])
    sinal = lambda x: pd.Series(np.sign(x), index=s.index).fillna(0)
    return {
        "momento_1": sinal(r[:, -1]),
        "momento_5": sinal(r[:, -5:].sum(1)),
        "momento_20": sinal(r[:, -20:].sum(1)),
        "sempre_compra": pd.Series(1.0, index=s.index),
    }


def escolher(s: pd.DataFrame, cand: dict) -> str:
    treino = s[s["periodo"] == "treino"]
    nota = {
        nome: np.nanmean([metricas(g, lado[g.index])["acerto"] for _, g in treino.groupby(treino["data"].dt.year)])
        for nome, lado in cand.items()
        if nome != "sempre_compra"
    }
    return max(nota, key=nota.get)


def lado_llm(s: pd.DataFrame, ativo: str, h: int, chamar: bool) -> pd.Series:
    """Lado do L nas datas de s com resposta gravada; com chamar=True, completa as da validação no Ollama."""
    con = L.conectar()
    if chamar:
        cfg = carregar(ativo)
        eid = L.experimento(
            con,
            ativo,
            f"decisao_h{h}",
            "anonimizado",
            "prob",
            "no_think",
            client.info_modelo() | {"horizonte": h, "sem_sobreposicao": True},
        )
        L.responder(
            con,
            eid,
            s[s["periodo"] == "validacao"],
            lambda r: P.prompt(r, cfg, "anonimizado", "prob", h),
            P.SCHEMAS["prob"],
            False,
            L.ler_valor("prob"),
        )
    lado = L.lados(con, f"{ativo}/decisao_h{h}/anonimizado/prob/no_think")
    return pd.Series(lado.reindex(s["data"]).values, index=s.index)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", action="store_true", help="chama o Ollama para as datas sem resposta gravada")
    a = ap.parse_args()
    linhas = []
    for ativo in C.PRINCIPAIS:
        base = P.amostras(ativo)
        base = base[base["periodo"].isin(["treino", "validacao"])]
        for h in HORIZONTES:
            s = com_horizonte(base, ativo, h)
            cand = regras(s)
            esc = escolher(s, cand)
            estrategias = {
                f"B0 ({esc})": cand[esc],
                "momento_5": cand["momento_5"],
                "sempre compra": cand["sempre_compra"],
                "L": lado_llm(s, ativo, h, a.llm),
            }
            for nome, lado in estrategias.items():
                for per in ["treino", "validacao"]:
                    ld = lado[s["periodo"] == per]
                    if ld.isna().all():
                        continue
                    m = metricas(s.loc[ld.index], ld.fillna(0))
                    linhas.append(
                        {
                            "ativo": ativo,
                            "h": h,
                            "estratégia": nome,
                            "período": per,
                            "decisões": m["n"],
                            "acerto": 100 * m["acerto"],
                            "% teto": 100 * m["pct_teto"],
                        }
                    )
    tab = pd.DataFrame(linhas)
    texto = (
        "# Horizontes de decisão (exploratório: treino e validação)\n\nGerado por "
        "`python -m cos838.analysis.horizons`. Uma decisão a cada h pregões, sem sobreposição.\n\n"
        + tab.to_markdown(index=False, floatfmt=".1f")
        + "\n"
    )
    (RESULTADOS / "horizontes.md").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
