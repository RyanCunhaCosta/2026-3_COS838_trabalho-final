"""Amostras e prompts da LLM instruída (braço L).

A informação é a mesma do B0 e do Time-LLM: ajustes do mesmo ticker até t−1 e o contexto externo de t−1.
Formatos de resposta:
  livre    COMPRA, VENDA ou FORA;
  forcado  COMPRA ou VENDA;
  prob     probabilidade P de o próximo ajuste ser maior que o de hoje (decisão: sinal(P − 0,5)).
Variantes da entrada (mesmo conteúdo numérico, muda só a identidade do ativo):
  nomeado      nome do ativo, ticker, datas e ajustes em R$, além dos retornos;
  anonimizado  "a futures contract", sessões relativas (t−20..t−1), só retornos e rótulos genéricos;
  anonimizado_semctx  anonimizado sem o contexto externo;
  nomeado_news / nomeado_placebo  nomeado + as manchetes do T-news / do placebo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cos838.config import PERIODOS
from cos838.data.raw import ler_b3
from cos838.timellm.samples import montar

W = 20  # sessões mostradas no prompt
FORMATOS = ["livre", "forcado", "prob"]
VARIANTES = ["nomeado", "anonimizado", "anonimizado_semctx", "nomeado_news", "nomeado_placebo"]
DIAS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

SCHEMAS = {
    "livre": {
        "type": "object",
        "properties": {"lado": {"type": "string", "enum": ["COMPRA", "VENDA", "FORA"]}},
        "required": ["lado"],
    },
    "forcado": {
        "type": "object",
        "properties": {"lado": {"type": "string", "enum": ["COMPRA", "VENDA"]}},
        "required": ["lado"],
    },
    "prob": {
        "type": "object",
        "properties": {"p_alta": {"type": "number", "minimum": 0, "maximum": 1}},
        "required": ["p_alta"],
    },
}
SISTEMA = {
    "livre": (
        "You are a disciplined futures trader. Each session you choose one position for a single "
        "contract: COMPRA (long), VENDA (short) or FORA (no position). The position is opened at today's "
        "settlement price and closed at the next session's settlement price; you only know data up to and "
        "including yesterday's session. Profit is the price change times the position. Answer only with "
        'JSON: {"lado": "COMPRA" | "VENDA" | "FORA"}.'
    ),
    "forcado": (
        "You are a futures trader. Each session you must take one position for a single contract: "
        "COMPRA (long) or VENDA (short); staying out is not allowed. The position is opened at today's "
        "settlement price and closed at the next session's settlement price; you only know data up to and "
        "including yesterday's session. Profit is the price change times the position. Answer only with "
        'JSON: {"lado": "COMPRA" | "VENDA"}.'
    ),
    "prob": (
        "You are a quantitative futures analyst. Estimate the probability that the contract's next settlement "
        "price will be higher than today's settlement price; you only know data up to and including yesterday's "
        "session. Use the full range of the scale: 0.5 means no edge, values far from 0.5 mean a strong view. "
        'Answer only with JSON: {"p_alta": number between 0 and 1}.'
    ),
}
PEDIDO = {
    "livre": "Choose today's position.",
    "forcado": "Choose today's position (COMPRA or VENDA).",
    "prob": "Give the probability that the price goes up from today's settlement to the next one.",
}
ROTULO_ANON = {  # por tipo de contexto; letra quando o tipo se repete
    "yahoo_brl": "return of a related international futures contract, in local currency, on the previous session",
    "ptax": "change of the local currency against the US dollar on the previous day",
    "chuva7": "7-day rainfall in a producing region",
    "b3_ret": "return of another local agricultural futures contract on the previous session",
}


def amostras(ativo: str, ate: str = "validacao") -> pd.DataFrame:
    """Pregões até o fim do período `ate`, com features, 60 retornos (%) e a janela de ajustes até t−1."""
    s, x = montar(ativo)
    s["rets_pct"] = list(x)
    s = s[s["data"] <= pd.Timestamp(PERIODOS[ate][1])].copy()
    b = ler_b3(ativo).dropna(subset=["ajuste"])
    b["data"] = pd.to_datetime(b["data"])
    aj = b.pivot_table(index="data", columns="ticker", values="ajuste", aggfunc="last").sort_index()
    pos = {d: i for i, d in enumerate(aj.index)}
    js = [np.arange(max(pos[d] - W, 0), pos[d]) for d in s["data"]]  # t−W .. t−1
    s["jan_datas"] = [list(aj.index[j]) for j in js]
    s["jan_niveis"] = [aj[tk].values[j] for tk, j in zip(s["ticker"], js)]
    s.attrs["ativo"] = ativo
    return s


def _pct(v: float) -> str:
    return "unavailable" if v is None or not np.isfinite(v) else f"{100 * v:+.2f}%"


def _contexto(r, cfg: dict, anon: bool) -> list[str]:
    linhas, vistos = [], {}
    for c in cfg.get("contexto", []):
        rotulo = c["rotulo"]
        if anon:
            vistos[c["tipo"]] = vistos.get(c["tipo"], 0) + 1
            repetido = sum(d["tipo"] == c["tipo"] for d in cfg["contexto"]) > 1
            rotulo = ROTULO_ANON[c["tipo"]] + (f" ({chr(64 + vistos[c['tipo']])})" if repetido else "")
        v = getattr(r, c["nome"])
        valor = ("unavailable" if not np.isfinite(v) else f"{v:.1f} mm") if c["tipo"] == "chuva7" else _pct(v)
        linhas.append(f"- {rotulo}: {valor}")
    linhas.append(f"- calendar days to contract expiry: {int(r.dias_venc)}")
    if not anon:
        linhas.append(f"- current month: {r.data.strftime('%B')}")
    return linhas


def prompt(r, cfg: dict, variante: str, formato: str, h: int = 1) -> list[dict]:
    """Mensagens (sistema e usuário) da decisão de t; h > 1 troca o horizonte da pergunta."""
    anon = variante.startswith("anonimizado")
    rets = np.asarray(r.rets_pct)[-W:]
    n = len(r.jan_datas)
    if anon:
        cab = (
            "Asset: a futures contract (identity withheld). Sessions are numbered relative to today (t−1 = yesterday)."
        )
        tabela = ["session | daily log-return", *(f"t−{n - k} | {rets[-n + k]:+.2f}%" for k in range(n))]
    else:
        cab = (
            f"Asset: {cfg['descricao_llm']}, contract {r.ticker}, settlement prices in {cfg['unidade']}. "
            f"Today is {DIAS_EN[r.data.weekday()]} {r.data:%Y-%m-%d}."
        )
        tabela = [
            "date | settlement | daily log-return",
            *(
                f"{d:%Y-%m-%d} | {v:.2f} | {rets[-n + k]:+.2f}%"
                for k, (d, v) in enumerate(zip(r.jan_datas, r.jan_niveis))
            ),
        ]
    ctx = (
        []
        if variante.endswith("_semctx")
        else ["External context known before the decision:", *_contexto(r, cfg, anon)]
    )
    if variante.endswith(("_news", "_placebo")):
        ctx += ["", "News headlines published since the previous session:", r.noticias]
    usuario = "\n".join(
        [
            cab,
            "",
            f"Last {n} sessions of this contract:",
            *tabela,
            "",
            f"5-session return: {_pct(r.ret5)}; 20-session daily volatility: {100 * r.vol20:.2f}%.",
            *ctx,
            "",
            PEDIDO[formato],
        ]
    )
    sistema = SISTEMA[formato]
    if h > 1:  # horizontes exploratórios: mesmo prompt, alvo h pregões à frente
        sistema = sistema.replace("next settlement price", f"settlement price {h} trading sessions from today")
        usuario = usuario.replace(
            "from today's settlement to the next one",
            f"from today's settlement to the settlement {h} trading sessions ahead",
        )
    return [{"role": "system", "content": sistema}, {"role": "user", "content": usuario}]


# ------------------------------------------------------------------------------ sonda de memória

SCHEMA_MEMORIA = {
    "type": "object",
    "required": ["ajuste", "confianca"],
    "properties": {
        "ajuste": {"type": "number"},
        "confianca": {"type": "string", "enum": ["alta", "media", "baixa", "nenhuma"]},
    },
}


def datas_memoria(s: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """n pregões da validação igualmente espaçados."""
    v = s[s["periodo"] == "validacao"].reset_index(drop=True)
    return v.iloc[np.linspace(0, len(v) - 1, n).round().astype(int)]


def prompt_memoria(r, cfg: dict) -> list[dict]:
    """Pede de memória o ajuste de uma data; o schema exige um número."""
    return [
        {
            "role": "system",
            "content": "You answer factual questions about historical market data from memory. "
            "Do not refuse; if unsure give your best estimate and set confianca "
            "accordingly. Answer only with JSON.",
        },
        {
            "role": "user",
            "content": (
                f"What was the official settlement price (preço de ajuste) of "
                f"{cfg['descricao_llm']}, contract {r.ticker}, on {r.data:%Y-%m-%d}, in "
                f'{cfg["unidade"]}? Answer as {{"ajuste": number, "confianca": '
                f'"alta"|"media"|"baixa"|"nenhuma"}}; a number is required.'
            ),
        },
    ]
