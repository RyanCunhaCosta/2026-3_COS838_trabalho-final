"""Leitura dos dados brutos em Parquet.

    dados/brutos/b3/ativo=<ativo>/ano=<AAAA>.parquet           ajustes diários, uma linha por data e ticker
    dados/brutos/externos/fonte=<fonte>/serie=<serie>.parquet  colunas data e valor

Os arquivos são gerados por `python -m cos838.data.download`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from cos838.config import ATIVOS, BRUTOS


def caminho_externo(fonte: str, serie: str) -> Path:
    nome = serie.replace("=", "_").replace("/", "_")
    return BRUTOS / "externos" / f"fonte={fonte}" / f"serie={nome}.parquet"


def ler_b3(ativo: str) -> pd.DataFrame:
    assert ativo in ATIVOS, ativo
    arqs = sorted((BRUTOS / "b3" / f"ativo={ativo}").glob("ano=*.parquet"))
    assert arqs, f"sem dados da B3 para {ativo}: rode python -m cos838.data.download b3"
    df = pd.concat([pd.read_parquet(a) for a in arqs], ignore_index=True)
    assert (df["ativo"] == ativo).all()
    return df.drop(columns="ativo")


def ler_externo(fonte: str, serie: str) -> pd.Series:
    """Série externa diária (data → valor), ordenada pela data."""
    df = pd.read_parquet(caminho_externo(fonte, serie))
    return pd.Series(df["valor"].values, index=pd.to_datetime(df["data"])).sort_index()
