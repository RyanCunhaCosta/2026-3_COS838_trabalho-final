"""Braço L: o Qwen3-8B (Ollama local, temperatura 0) decide a cada pregão lendo os dados em texto.

Uso (com `ollama serve` ativo e `ollama pull qwen3:8b`):
    uv run python -m cos838.llm.decide decisao --ativo milho --variante anonimizado --formato prob
    uv run python -m cos838.llm.decide decisao --ativo milho --modo think --amostra 100   # padrão: anonimizado, prob
    uv run python -m cos838.llm.decide decisao --ativo milho --periodo teste      # só a configuração escolhida
    uv run python -m cos838.llm.decide memoria --ativo milho                       # sonda de vazamento

Na validação foram comparados formatos, variantes e o modo com raciocínio (think); a configuração escolhida
para o teste foi a anonimizada, com probabilidade de alta e resposta direta (ESCOLHIDA). As respostas ficam
em resultados/llm_texto.sqlite (retomável: datas já respondidas são puladas); as métricas saem de
cos838.analysis.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from cos838.config import RESULTADOS, carregar
from cos838.llm import client
from cos838.llm import prompts as P
from cos838.timellm.samples import textos_noticias

CAMINHO = RESULTADOS / "llm_texto.sqlite"
ESCOLHIDA = {"variante": "anonimizado", "formato": "prob", "modo": "no_think"}  # escolhida na validação
ESQUEMA = """
CREATE TABLE IF NOT EXISTS experimentos (
    id TEXT PRIMARY KEY,            -- <ativo>/<tarefa>/<variante>/<formato>/<modo>
    ativo TEXT NOT NULL, tarefa TEXT NOT NULL, variante TEXT NOT NULL, formato TEXT NOT NULL,
    modo TEXT NOT NULL, config_json TEXT, criado_em TEXT);
CREATE TABLE IF NOT EXISTS chamadas (
    experimento_id TEXT NOT NULL, ativo TEXT NOT NULL, data TEXT NOT NULL, periodo TEXT NOT NULL,
    mensagens_json TEXT, resposta TEXT, raciocinio TEXT,
    valor TEXT,                     -- lado (livre, forcado) ou P(alta) (prob); NULL se a resposta é inválida
    latencia_s REAL, tokens_prompt INTEGER, tokens_saida INTEGER, criado_em TEXT,
    PRIMARY KEY (experimento_id, data));
"""


def conectar(caminho=CAMINHO) -> sqlite3.Connection:
    con = sqlite3.connect(caminho)
    con.executescript(ESQUEMA)
    return con


def experimento(con, ativo: str, tarefa: str, variante: str, formato: str, modo: str, config: dict) -> str:
    eid = f"{ativo}/{tarefa}/{variante}/{formato}/{modo}"
    with con:
        con.execute(
            "INSERT OR IGNORE INTO experimentos VALUES (?,?,?,?,?,?,?,?)",
            (
                eid,
                ativo,
                tarefa,
                variante,
                formato,
                modo,
                json.dumps(config, default=str),
                datetime.now(UTC).isoformat(timespec="seconds"),
            ),
        )
    return eid


def valores(con, eid: str) -> pd.Series:
    """Resposta válida de cada data (NaN se inválida)."""
    q = pd.read_sql("SELECT data, valor FROM chamadas WHERE experimento_id = ? ORDER BY data", con, params=(eid,))
    return pd.Series(q["valor"].values, index=pd.to_datetime(q["data"]))


def lados(con, eid: str) -> pd.Series:
    """+1, −1 ou 0 por data; no formato prob, sinal(P − 0,5). NaN = resposta inválida."""
    v = valores(con, eid)
    if "/prob/" in eid:
        return np.sign(pd.to_numeric(v, errors="coerce") - 0.5)
    return v.map({"COMPRA": 1.0, "VENDA": -1.0, "FORA": 0.0})


def responder(
    con, eid: str, s: pd.DataFrame, montar_msgs, schema: dict, pensar: bool, ler_valor, opcoes: dict | None = None
) -> None:
    """Uma chamada por pregão de `s` ainda sem resposta gravada."""
    feitas = {d for (d,) in con.execute("SELECT data FROM chamadas WHERE experimento_id = ?", (eid,))}
    ativo = eid.split("/")[0]
    for n, r in enumerate(r for r in s.itertuples() if f"{r.data:%Y-%m-%d}" not in feitas):
        msgs = montar_msgs(r)
        res = client.chat(msgs, schema, pensar, opcoes)
        with con:
            con.execute(
                "INSERT OR REPLACE INTO chamadas VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    eid,
                    ativo,
                    f"{r.data:%Y-%m-%d}",
                    r.periodo,
                    json.dumps(msgs, ensure_ascii=False),
                    res["resposta"],
                    res["raciocinio"],
                    ler_valor(res["json"] or {}),
                    res["latencia_s"],
                    res["tokens_prompt"],
                    res["tokens_saida"],
                    datetime.now(UTC).isoformat(timespec="seconds"),
                ),
            )
        if (n + 1) % 25 == 0:
            print(f"[{eid}] {n + 1} chamadas", flush=True)


def ler_valor(formato: str):
    def ler(j: dict):
        if formato == "prob":
            p = j.get("p_alta")
            return p if isinstance(p, (int, float)) and 0 <= p <= 1 else None
        return j.get("lado") if j.get("lado") in ("COMPRA", "VENDA", "FORA") else None

    return ler


def amostra_por_mes(sub: pd.DataFrame, n: int, semente: int) -> pd.DataFrame:
    """n pregões sorteados, estratificados por mês (alocação proporcional, maiores restos)."""
    mes = sub["data"].dt.to_period("M")
    tam = mes.value_counts().sort_index()
    cota = tam / tam.sum() * n
    k = np.floor(cota).astype(int)
    for m in (cota - k).sort_values(ascending=False, kind="stable").index[: n - k.sum()]:
        k[m] += 1
    rng = np.random.default_rng(semente)
    return sub.loc[sorted(i for m in tam.index for i in rng.choice(sub.index[mes == m], size=k[m], replace=False))]


def cmd_decisao(a) -> None:
    if a.periodo == "teste":
        assert {"variante": a.variante, "formato": a.formato, "modo": a.modo} == ESCOLHIDA and not a.amostra, (
            f"o teste só é avaliado na configuração escolhida na validação: {ESCOLHIDA}"
        )
    s = P.amostras(a.ativo, ate=a.periodo)
    s = s[s["periodo"] == a.periodo]
    if a.variante.endswith(("_news", "_placebo")):
        s["noticias"] = s["data"].map(textos_noticias(a.ativo, a.variante.rsplit("_", 1)[1]))
        assert s["noticias"].notna().all(), "pregões sem notícias"
    config = client.info_modelo()
    if a.amostra:
        s = amostra_por_mes(s, a.amostra, a.semente)
        config |= {"amostra": a.amostra, "semente_amostra": a.semente}
    opcoes = {"num_ctx": 8192} if a.modo == "think" else None  # o raciocínio não cabe em 4096 tokens
    con = conectar()
    eid = experimento(con, a.ativo, "decisao", a.variante, a.formato, a.modo, config | {"opcoes_extra": opcoes})
    cfg = carregar(a.ativo)
    responder(
        con,
        eid,
        s,
        lambda r: P.prompt(r, cfg, a.variante, a.formato),
        P.SCHEMAS[a.formato],
        a.modo == "think",
        ler_valor(a.formato),
        opcoes,
    )


def cmd_memoria(a) -> None:
    s = P.amostras(a.ativo)
    cfg = carregar(a.ativo)
    con = conectar()
    eid = experimento(con, a.ativo, "memoria", "ajuste_forcado", "livre", "no_think", client.info_modelo())
    responder(
        con,
        eid,
        P.datas_memoria(s),
        lambda r: P.prompt_memoria(r, cfg),
        P.SCHEMA_MEMORIA,
        False,
        lambda j: json.dumps(j, ensure_ascii=False) if j else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("decisao")
    d.add_argument("--ativo", required=True)
    d.add_argument("--variante", default=ESCOLHIDA["variante"], choices=P.VARIANTES)
    d.add_argument("--formato", default=ESCOLHIDA["formato"], choices=P.FORMATOS)
    d.add_argument("--modo", default=ESCOLHIDA["modo"], choices=["no_think", "think"])
    d.add_argument("--periodo", default="validacao", choices=["treino", "validacao", "teste"])
    d.add_argument("--amostra", type=int, default=0, help="n pregões sorteados, estratificados por mês")
    d.add_argument("--semente", type=int, default=0)
    m = sp.add_parser("memoria")
    m.add_argument("--ativo", required=True)
    a = ap.parse_args()
    cmd_decisao(a) if a.cmd == "decisao" else cmd_memoria(a)


if __name__ == "__main__":
    main()
