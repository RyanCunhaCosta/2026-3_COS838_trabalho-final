"""Decisões por pregão de cada estratégia, lidas dos bancos de resultados, num formato único.

Formato: uma linha por (semente, data), com periodo, delta, teto e lado (+1, −1 ou 0). O B0 e o L têm uma
semente (0); o T tem as sementes gravadas, decididas com a faixa morta e o k escolhido na validação.
"""

from __future__ import annotations

import sqlite3
from functools import cache

import numpy as np
import pandas as pd

from cos838.config import RESULTADOS, carregar
from cos838.llm import decide as L
from cos838.results import store
from cos838.results.metrics import LADOS, faixa_morta, metricas

# Ativos na ordem do artigo: milho e boi no estudo principal, café e soja na replicação.
PRINCIPAIS = ["milho", "boi"]
DO_ARTIGO = [*PRINCIPAIS, "cafe", "soja"]


@cache
def con_exp() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{RESULTADOS / 'experimentos.sqlite'}?mode=ro", uri=True)


@cache
def con_llm() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{RESULTADOS / 'llm_texto.sqlite'}?mode=ro", uri=True)


def _teto(df: pd.DataFrame, ativo: str) -> pd.DataFrame:
    return df.assign(teto=df["delta"].abs() * carregar(ativo)["tamanho_contrato"])


@cache
def calendario(ativo: str) -> pd.DataFrame:
    """Pregões da série (data, periodo, delta, teto), lidos do B0."""
    inf = store.inferencias(con_exp(), f"{ativo}/B0/regra")
    return _teto(inf[["data", "periodo", "delta"]], ativo).set_index("data")


def b0(ativo: str, variante: str = "regra") -> pd.DataFrame:
    inf = store.inferencias(con_exp(), f"{ativo}/B0/{variante}")
    return _teto(inf, ativo).assign(lado=inf["lado"].map(LADOS))


def escolha_t(ativo: str, backbone: str, variante: str | None = None) -> tuple[str, float]:
    """(variante, k) escolhidos na validação; sem variante, a escolhida entre contexto e original."""
    e = store.escolha(con_exp(), f"{ativo}/T/{backbone}/{variante or 'contexto'}")
    variante = variante or e["variante_escolhida"]
    return variante, e["k_por_variante"][variante]


def t(ativo: str, backbone: str, variante: str | None = None, k: float | None = None, seeds=(0, 1, 2)) -> pd.DataFrame:
    variante, k_escolhido = escolha_t(ativo, backbone, variante)
    k = k_escolhido if k is None else k
    inf = store.inferencias(con_exp(), f"{ativo}/T/{backbone}/{variante}")
    inf = _teto(inf[inf["seed"].isin(seeds)], ativo)
    return inf.assign(lado=faixa_morta(inf["pred"].values, inf["vol20"].values, k))


def llm(
    ativo: str, tarefa: str = "decisao", variante: str = "anonimizado", formato: str = "prob", modo: str = "no_think"
) -> pd.DataFrame:
    """Respostas da LLM nas datas chamadas (inválidas = fora)."""
    lado = L.lados(con_llm(), f"{ativo}/{tarefa}/{variante}/{formato}/{modo}")
    cal = calendario(ativo).loc[lado.index]
    return cal.reset_index().assign(seed=0, lado=lado.fillna(0).values)


def resumo(dec: pd.DataFrame, periodo: str) -> dict:
    """Métricas no período, na média das sementes, e a faixa (mín., máx.) do % do teto entre sementes."""
    por_seed = pd.DataFrame([metricas(g, g["lado"]) for _, g in dec[dec["periodo"] == periodo].groupby("seed")])
    out = por_seed.mean().to_dict()
    out["faixa"] = (por_seed["pct_teto"].min(), por_seed["pct_teto"].max()) if len(por_seed) > 1 else None
    return out


def br(v: float, casas: int = 1) -> str:
    """Número no formato do artigo (vírgula decimal, sinal de menos)."""
    s = f"{v:.{casas}f}".replace(".", ",")
    return s.replace("-", "−") if v < 0 and s.strip("-0,") else s.lstrip("-")


def pct(v: float) -> str:
    return br(100 * v) if np.isfinite(v) else ""
