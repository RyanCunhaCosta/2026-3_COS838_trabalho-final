"""Regras primárias do B0 e a escolha da regra só no treino.

Candidatas: momento de 1 e de 5 pregões, sazonalidade mensal e o sinal das variáveis de contexto listadas em
[b0].regras_contexto do .toml do ativo (ex.: retorno de Chicago em R$). Vence a de maior acerto médio por ano
no treino (2018–2022), com os parâmetros de cada ano estimados nos demais anos (leave-one-year-out; só a
sazonalidade tem parâmetros).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cos838.config import FIM_TREINO
from cos838.results.metrics import metricas


def sinal(x: pd.Series) -> pd.Series:
    return np.sign(x).fillna(0)


def candidatas(s: pd.DataFrame, cfg: dict) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Para cada regra: (lado com parâmetros do treino inteiro, lado leave-one-year-out no treino)."""
    treino = s[s["data"] <= FIM_TREINO]
    mes = s["data"].dt.month
    sazonal = mes.map(treino.groupby(treino["data"].dt.month)["delta"].mean())
    sazonal_loyo = sazonal.copy()
    for ano in treino["data"].dt.year.unique():  # no ano y, médias mensais dos OUTROS anos do treino
        outros = treino[treino["data"].dt.year != ano]
        no_ano = s["data"].dt.year == ano
        sazonal_loyo[no_ano] = mes[no_ano].map(outros.groupby(outros["data"].dt.month)["delta"].mean())
    regras = {rc["nome"]: sinal(s[rc["feature"]]) for rc in cfg["b0"]["regras_contexto"]}
    regras |= {"momento_1": sinal(s["ret1"]), "momento_5": sinal(s["ret5"])}
    out = {nome: (lado, lado) for nome, lado in regras.items()}
    out["sazonal"] = (sinal(sazonal), sinal(sazonal_loyo))
    return out


def escolher(s: pd.DataFrame, cand: dict) -> tuple[str, dict[str, float]]:
    """Regra de maior acerto médio anual (leave-one-year-out) no treino."""
    treino = s["data"] <= FIM_TREINO
    anos = s["data"].dt.year
    nota = {
        nome: float(
            np.mean(
                [
                    metricas(s[treino & (anos == y)], loyo[treino & (anos == y)])["acerto"]
                    for y in sorted(anos[treino].unique())
                ]
            )
        )
        for nome, (_, loyo) in cand.items()
    }
    return max(nota, key=nota.get), nota
