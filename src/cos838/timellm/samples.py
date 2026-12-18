"""Amostras do Time-LLM: janela de 60 log-retornos do mesmo ticker (até t−1), alvo e prompt.

As linhas são as da série do B0 (cos838.data.series), então pregões, contrato, delta, teto e contexto externo são
os mesmos para todos os braços. Variantes do prompt (Prompt-as-Prefix do Time-LLM):
  original  domínio, tarefa e estatísticas da janela, como no Time-LLM;
  contexto  original + variáveis exógenas de t−1, dias até o vencimento e o mês;
  news      contexto + as 5 manchetes mais relevantes publicadas desde o último pregão;
  placebo   contexto + 5 manchetes sorteadas entre as mesmas notícias relevantes do pregão (formato do news).
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import torch

from cos838.config import NOTICIAS, carregar
from cos838.data.features import features
from cos838.data.raw import ler_b3
from cos838.data.series import montar_serie

W = 60  # janela de log-retornos diários
MIN_FINITOS_TREINO = 40  # janelas do aquecimento com menos retornos válidos ficam fora do treino
VARIANTES = ["original", "contexto", "news", "placebo"]
MESES_EN = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
FIM = "<|<end_prompt>|>"
SEP_NEWS = "; Recent news headlines (Portuguese; all published before the decision day): "


def janelas(ativo: str, s: pd.DataFrame) -> np.ndarray:
    """Últimos W log-retornos (até t−1) do ticker negociado em cada linha da série."""
    b = ler_b3(ativo).dropna(subset=["ajuste"])
    b["data"] = pd.to_datetime(b["data"])
    aj = b.pivot_table(index="data", columns="ticker", values="ajuste", aggfunc="last").sort_index()
    pos = {d: i for i, d in enumerate(aj.index)}
    out = np.full((len(s), W), np.nan)
    for k, r in enumerate(s.itertuples()):
        js = np.arange(pos[r.data] - W - 1, pos[r.data])  # t−W−1 .. t−1
        ajustes = np.where(js >= 0, aj[r.ticker].values[np.clip(js, 0, None)], np.nan)
        out[k] = np.diff(np.log(ajustes))
    return out


def montar(ativo: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Série com features e alvo, e as janelas em % (faltantes = 0)."""
    s = features(montar_serie(ativo))
    x = janelas(ativo, s)
    assert np.allclose(x[:, -20:], np.stack(s["rets_20"].values), equal_nan=True), "janela ≠ rets_20 da série"
    s["n_finitos"] = np.isfinite(x).sum(1)
    s["alvo"] = s["delta"] / s["ajuste_t1"]  # retorno de t para t+1
    return s, np.nan_to_num(x * 100.0, nan=0.0)


# ------------------------------------------------------------------------------------- prompts


def _lags(x: np.ndarray, k: int = 5) -> list[int]:
    """Top-k defasagens por autocorrelação via FFT (calcute_lags do Time-LLM)."""
    f = np.fft.rfft(x)
    corr = np.fft.irfft(f * np.conj(f), n=len(x))
    return list(np.argsort(-corr[1 : len(x) // 2 + 1])[:k] + 1)


def _valor(c: dict, v: float) -> str:
    if v is None or not np.isfinite(v):
        return "unavailable"
    return f"{v:.1f} mm" if c["tipo"] == "chuva7" else f"{100 * v:+.2f}%"


def prompt(xw: np.ndarray, r, contexto: bool, cfg: dict, noticias: str | None = None) -> str:
    """Prompt do Time-LLM; as estatísticas são da janela normalizada (RevIN), como no original."""
    descricao = (
        f"Daily log-returns, in percent, of {cfg['descricao_llm']} with the largest open interest; "
        "returns are chained within the same contract, so there are no roll jumps. "
        "Each step is one trading session."
    )
    xn = (xw - xw.mean()) / np.sqrt(xw.var() + 1e-5)
    tendencia = "upward" if np.diff(xn).sum() > 0 else "downward"
    lags = ", ".join(str(int(v)) for v in _lags(xn))
    p = (
        f"<|start_prompt|>Dataset description: {descricao} "
        f"Task description: forecast the next 1 steps given the previous {W} steps information; "
        f"Input statistics: min value {xn.min():.3f}, max value {xn.max():.3f}, "
        f"median value {np.median(xn):.3f}, the trend of input is {tendencia}, top 5 lags are : {lags}"
    )
    if contexto:  # tudo já conhecido em t−1
        partes = [f"{c['rotulo']} {_valor(c, getattr(r, c['nome']))}" for c in cfg.get("contexto", [])]
        partes += [f"days to contract expiry {int(r.dias_venc)}", f"month {MESES_EN[r.data.month - 1]}"]
        p += "; External context known before the decision: " + ", ".join(partes)
    if noticias is not None:
        p += SEP_NEWS + noticias
    return p + FIM


def textos_noticias(ativo: str, variante: str) -> pd.Series:
    """Texto de notícias de cada pregão (gerado por cos838.news.pipeline), por data."""
    con = sqlite3.connect(f"file:{NOTICIAS / 'noticias.sqlite'}?mode=ro", uri=True)
    df = pd.read_sql(
        "SELECT data_pregao, texto FROM contexto_noticias WHERE ativo = ? AND variante = ?",
        con,
        params=(ativo, {"news": "news", "placebo": "aleatorio"}[variante]),
    )
    assert len(df) and not df["data_pregao"].duplicated().any(), (ativo, variante)
    return pd.Series(df["texto"].values, index=pd.to_datetime(df["data_pregao"]))


def prompts(s: pd.DataFrame, x: np.ndarray, variante: str) -> list[str]:
    ativo = s.attrs["ativo"]
    cfg = carregar(ativo)
    noticias = [None] * len(s)
    if variante in ("news", "placebo"):
        txt = textos_noticias(ativo, variante)
        assert s["data"].isin(txt.index).all(), f"{ativo}/{variante}: pregões sem texto de notícias"
        noticias = list(txt[s["data"]])
    contexto = variante != "original"
    return [prompt(x[i], r, contexto, cfg, n) for i, (r, n) in enumerate(zip(s.itertuples(), noticias))]


# ---------------------------------------------------------------------------------- tokenização


def carregar_tokenizer(llm: str):
    """Sem token de pad (GPT-2), usa o EOS; o pad não chega ao modelo, porque a máscara o zera."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(llm)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def tokenizar(textos: list[str], tokenizer) -> list[torch.Tensor]:
    return [torch.tensor(tokenizer(p)["input_ids"], dtype=torch.long) for p in textos]


def colar(ids: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Lote com padding à esquerda e a máscara de atenção."""
    n = max(len(t) for t in ids)
    out = torch.zeros(len(ids), n, dtype=torch.long)
    mask = torch.zeros(len(ids), n, dtype=torch.long)
    for i, t in enumerate(ids):
        out[i, n - len(t) :] = t
        mask[i, n - len(t) :] = 1
    return out, mask
