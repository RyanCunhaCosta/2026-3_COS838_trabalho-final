"""Caminhos, ativos e períodos. Tudo o que é específico de um ativo fica em ativos/<ativo>.toml."""

from __future__ import annotations

import os
import tomllib
from functools import cache
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
BRUTOS = RAIZ / "dados" / "brutos"
# bancos e tabelas; COS838_RESULTADOS aponta para outra pasta (variações sem tocar nos resultados do artigo)
RESULTADOS = Path(os.environ.get("COS838_RESULTADOS") or RAIZ / "resultados")
CHECKPOINTS = RESULTADOS / "checkpoints"  # pesos do Time-LLM, fora do git
# notícias coletadas (textos de terceiros, fora do git); COS838_NOTICIAS aponta para outra pasta
NOTICIAS = Path(os.environ.get("COS838_NOTICIAS") or RAIZ / "dados" / "noticias")

PERIODOS = {  # nome: (início, fim), inclusive
    "aquecimento": ("2018-01-01", "2018-12-31"),
    "treino": ("2019-01-01", "2022-12-31"),
    "validacao": ("2023-01-01", "2024-12-31"),
    "teste": ("2025-01-01", "2026-10-31"),
}
FIM_TREINO = pd.Timestamp("2022-12-31")
ATIVOS = sorted(p.stem for p in (RAIZ / "ativos").glob("*.toml"))  # um ativo por arquivo em ativos/


@cache
def carregar(ativo: str) -> dict:
    """Configuração do ativo (ativos/<ativo>.toml)."""
    assert ativo in ATIVOS, f"ativo desconhecido: {ativo!r}"
    return tomllib.loads((RAIZ / "ativos" / f"{ativo}.toml").read_text(encoding="utf-8"))


def periodo(d: pd.Timestamp) -> str:
    for nome, (a, b) in PERIODOS.items():
        if pd.Timestamp(a) <= d <= pd.Timestamp(b):
            return nome
    return "fora"
