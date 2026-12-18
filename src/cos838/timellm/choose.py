"""Escolhe, só na validação, o limiar k e a variante do Time-LLM, e grava a escolha.

Uso:
    uv run python -m cos838.timellm.choose --ativos milho boi --backbones gpt2 qwen3-1.7b
    uv run python -m cos838.timellm.choose --ativos milho boi --backbones gpt2 --grupo noticias

Para cada variante, o k da grade é o de maior % do teto na validação, na média das sementes 0, 1 e 2; a
variante escolhida é a de maior % do teto no seu k. Grupos de variantes comparadas entre si:
  prompt    contexto × original;
  noticias  news × placebo (o placebo entra como comparação, não como candidato ao teste).
A escolha fica gravada no experimento e não muda depois; o teste (cos838.timellm.evaluate) só a aplica.
"""

from __future__ import annotations

import argparse

import pandas as pd

from cos838.config import ATIVOS, carregar
from cos838.results import store
from cos838.results.metrics import faixa_morta, metricas
from cos838.timellm.train import BACKBONES

GRADE_K = [0.0, 0.05, 0.1, 0.2, 0.3]
SEEDS = [0, 1, 2]
GRUPOS = {"prompt": ["contexto", "original"], "noticias": ["news", "placebo"]}


def com_teto(inf: pd.DataFrame, ativo: str) -> pd.DataFrame:
    return inf.assign(teto=inf["delta"].abs() * carregar(ativo)["tamanho_contrato"])


def grade_validacao(con, eid: str, ativo: str, seeds=SEEDS) -> pd.DataFrame:
    """% do teto, acerto e cobertura na validação para cada (semente, k)."""
    inf = com_teto(store.inferencias(con, eid), ativo)
    inf = inf[(inf["periodo"] == "validacao") & inf["seed"].isin(seeds)]
    assert sorted(inf["seed"].unique()) == sorted(seeds), f"{eid}: faltam sementes"
    return pd.DataFrame(
        [
            {"seed": sd, "k": k, **metricas(g, faixa_morta(g["pred"].values, g["vol20"].values, k))}
            for sd, g in inf.groupby("seed")
            for k in GRADE_K
        ]
    )


def escolher(con, ativo: str, backbone: str, variantes: list[str]) -> dict:
    media = {
        v: grade_validacao(con, f"{ativo}/T/{backbone}/{v}", ativo).groupby("k")["pct_teto"].mean() for v in variantes
    }
    k = {v: float(m.idxmax()) for v, m in media.items()}
    teto = {v: float(media[v][k[v]]) for v in variantes}
    melhor = max(variantes, key=teto.get)
    for v in variantes:
        store.gravar_escolha(
            con,
            f"{ativo}/T/{backbone}/{v}",
            {"k": k[v], "variante_escolhida": melhor, "k_por_variante": k, "seeds": SEEDS, "pct_teto_validacao": teto},
        )
    return {"ativo": ativo, "backbone": backbone, "variante_escolhida": melhor, "k": k, "pct_teto_validacao": teto}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ativos", nargs="+", default=ATIVOS, choices=ATIVOS)
    ap.add_argument("--backbones", nargs="+", default=["gpt2"], choices=list(BACKBONES))
    ap.add_argument("--grupo", default="prompt", choices=list(GRUPOS))
    a = ap.parse_args()
    con = store.conectar()
    for ativo in a.ativos:
        for backbone in a.backbones:
            print(escolher(con, ativo, backbone, GRUPOS[a.grupo]))


if __name__ == "__main__":
    main()
