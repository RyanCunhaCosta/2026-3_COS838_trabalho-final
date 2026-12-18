"""Métricas comuns a todos os modelos.

Resultado do pregão: π_t = s_t (F_{t+1} − F_t) Q. Teto: |F_{t+1} − F_t| Q. Métrica principal: % do teto,
Σ π_t / Σ teto_t. Acerto: fração dos pregões operados em que o lado coincide com o sinal de ΔF
(ΔF = 0 conta como erro).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LADOS = {"COMPRA": 1.0, "VENDA": -1.0, "FORA": 0.0}


def metricas(sub: pd.DataFrame, lado) -> dict:
    """sub: linhas da série (delta, teto); lado: +1, −1 ou 0 por linha."""
    lado = np.nan_to_num(np.asarray(lado, dtype=float))
    direcao, teto = np.sign(sub["delta"].to_numpy()), sub["teto"].to_numpy()
    op = lado != 0
    pnl = (lado * direcao * teto).sum()  # = Σ s_t ΔF_t Q, porque teto = |ΔF| Q
    return {
        "n": len(sub),
        "operados": int(op.sum()),
        "cobertura": op.mean(),
        "acerto": (np.sign(lado[op]) == direcao[op]).mean() if op.any() else np.nan,
        "pnl": pnl,
        "pct_teto": pnl / teto.sum(),
    }


def faixa_morta(pred: np.ndarray, vol20: np.ndarray, k: float) -> np.ndarray:
    """Decisão do Time-LLM: sinal(pred) se |pred| > k·vol20, senão fora (pred e vol20 em %)."""
    limiar = np.zeros_like(pred) if k == 0 else k * vol20
    return np.nan_to_num(np.where(np.abs(pred) > limiar, np.sign(pred), 0.0), nan=0.0)


def lado_texto(lado: pd.Series) -> np.ndarray:
    return np.select([lado > 0, lado < 0], ["COMPRA", "VENDA"], "FORA")
