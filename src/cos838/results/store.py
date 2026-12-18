"""Banco de resultados do B0 e do Time-LLM (resultados/experimentos.sqlite).

Um experimento é `<ativo>/B0/<regra|meta>` ou `<ativo>/T/<backbone>/<variante>`. O banco guarda só fatos
(previsões por pregão, perdas por época, custos e a escolha feita na validação); todas as métricas são
recalculadas a partir deles (cos838.analysis).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from cos838.config import RESULTADOS

CAMINHO = RESULTADOS / "experimentos.sqlite"

ESQUEMA = """
CREATE TABLE IF NOT EXISTS experimentos (
    id TEXT PRIMARY KEY, ativo TEXT NOT NULL, braco TEXT NOT NULL, variante TEXT NOT NULL,
    config_json TEXT, criado_em TEXT,
    escolha_json TEXT, escolhido_em TEXT);    -- k e variante escolhidos na validação
CREATE TABLE IF NOT EXISTS inferencias (
    experimento_id TEXT NOT NULL, ativo TEXT NOT NULL, seed INTEGER NOT NULL, data TEXT NOT NULL,
    periodo TEXT NOT NULL, ticker TEXT,
    pred REAL,          -- T: retorno previsto (%); B0 regra: lado; B0 meta: probabilidade de acerto
    vol20 REAL,         -- volatilidade de 20 pregões (%), para a faixa morta do T
    delta REAL,         -- F_{t+1} − F_t
    lado TEXT,          -- COMPRA, VENDA ou FORA (B0)
    latencia_ms REAL,
    PRIMARY KEY (experimento_id, seed, data));
CREATE TABLE IF NOT EXISTS perdas (
    experimento_id TEXT NOT NULL, ativo TEXT NOT NULL, seed INTEGER NOT NULL, epoca INTEGER NOT NULL,
    mse_treino REAL, mse_validacao REAL, PRIMARY KEY (experimento_id, seed, epoca));
CREATE TABLE IF NOT EXISTS custos (
    experimento_id TEXT NOT NULL, ativo TEXT NOT NULL, seed INTEGER NOT NULL, dados_json TEXT NOT NULL,
    PRIMARY KEY (experimento_id, seed));
"""


def agora() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def conectar(caminho=CAMINHO) -> sqlite3.Connection:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(caminho, timeout=60)
    con.executescript(ESQUEMA)
    return con


def criar_experimento(con, eid: str, config: dict) -> None:
    """Cria o experimento (ou atualiza a configuração), sem apagar o que já foi gravado."""
    ativo, braco, variante = eid.split("/", 2)
    with con:
        con.execute(
            "INSERT INTO experimentos (id, ativo, braco, variante, config_json, criado_em) "
            "VALUES (?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET config_json = excluded.config_json",
            (eid, ativo, braco, variante, json.dumps(config, ensure_ascii=False, default=str), agora()),
        )


def apagar(con, eid: str, seed: int | None = None) -> None:
    """Apaga as linhas de uma semente (ou o experimento inteiro, com seed=None)."""
    with con:
        for t in ("inferencias", "perdas", "custos"):
            if seed is None:
                con.execute(f"DELETE FROM {t} WHERE experimento_id = ?", (eid,))
            else:
                con.execute(f"DELETE FROM {t} WHERE experimento_id = ? AND seed = ?", (eid, seed))
        if seed is None:
            con.execute("DELETE FROM experimentos WHERE id = ?", (eid,))


def _sql(v):
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


def gravar(con, tabela: str, eid: str, df: pd.DataFrame) -> None:
    df = df.assign(experimento_id=eid, ativo=eid.split("/")[0])
    cols = list(df.columns)
    with con:
        con.executemany(
            f"INSERT OR REPLACE INTO {tabela} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
            [[_sql(v) for v in linha] for linha in df.itertuples(index=False)],
        )


def gravar_custos(con, eid: str, seed: int, custos: dict) -> None:
    gravar(con, "custos", eid, pd.DataFrame([{"seed": seed, "dados_json": json.dumps(custos, default=_sql)}]))


def inferencias(con, eid: str) -> pd.DataFrame:
    df = pd.read_sql("SELECT * FROM inferencias WHERE experimento_id = ? ORDER BY seed, data", con, params=(eid,))
    assert len(df), f"sem inferências: {eid}"
    df["data"] = pd.to_datetime(df["data"])
    return df


def gravar_escolha(con, eid: str, escolha: dict) -> None:
    """Grava a escolha feita na validação; ela não muda depois (o teste é avaliado com ela)."""
    r = con.execute("SELECT escolha_json FROM experimentos WHERE id = ?", (eid,)).fetchone()
    assert r is not None, f"experimento inexistente: {eid}"
    assert r[0] is None, f"{eid} já tem escolha gravada"
    with con:
        con.execute(
            "UPDATE experimentos SET escolha_json = ?, escolhido_em = ? WHERE id = ?",
            (json.dumps(escolha, ensure_ascii=False), agora(), eid),
        )


def escolha(con, eid: str) -> dict:
    r = con.execute("SELECT escolha_json FROM experimentos WHERE id = ?", (eid,)).fetchone()
    assert r and r[0], f"{eid}: sem escolha gravada na validação"
    return json.loads(r[0])
