"""Variáveis conhecidas na decisão de t (informação até t−1).

Comuns: ret1, ret5 e vol20 do próprio contrato, mes_sen e mes_cos; dias_venc vem da série.
Contexto externo, conforme [[contexto]] no ativos/<ativo>.toml, sempre de t−1:
  yahoo_brl  retorno de ln(preço no exterior × PTAX) de t−2 para t−1 (PTAX do mesmo dia ou anterior);
  ptax       variação de ln PTAX de t−2 para t−1;
  chuva7     chuva somada de t−7 a t−1, média dos polos;
  b3_ret     retorno realizado do contrato de outro ativo da B3 no pregão t−1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cos838.config import carregar
from cos838.data.raw import ler_externo


def asof(serie: pd.Series, datas: pd.Series, defasagem: int) -> np.ndarray:
    """Valor da série no k-ésimo dia disponível estritamente antes de cada data (k = defasagem)."""
    pos = np.searchsorted(serie.index.values, datas.values, side="left") - defasagem
    return np.where(pos >= 0, serie.values[np.clip(pos, 0, None)], np.nan)


def contexto(s: pd.DataFrame, c: dict) -> np.ndarray:
    """Uma variável de contexto externo, alinhada às datas da série."""
    ptax = ler_externo("bcb", "ptax_venda")
    if c["tipo"] == "yahoo_brl":
        px = ler_externo("yahoo", c["serie"])
        ptax_px = pd.Series(asof(ptax, pd.Series(px.index + pd.Timedelta(days=1)), 1), index=px.index)
        brl = np.log(px * ptax_px)
        return asof(brl, s["data"], 1) - asof(brl, s["data"], 2)
    if c["tipo"] == "ptax":
        lp = np.log(ptax)
        return asof(lp, s["data"], 1) - asof(lp, s["data"], 2)
    if c["tipo"] == "chuva7":
        chuva = pd.DataFrame({p: ler_externo("openmeteo", p) for p in c["polos"]})
        return chuva.rolling(7).sum().shift(1).mean(axis=1).reindex(s["data"]).values
    if c["tipo"] == "b3_ret":
        from cos838.data.series import retornos_realizados

        return asof(retornos_realizados(c["ativo_ref"]), s["data"], 1)
    raise ValueError(f"tipo de contexto desconhecido: {c['tipo']}")


def features(s: pd.DataFrame) -> pd.DataFrame:
    cfg = carregar(s.attrs["ativo"])
    for c in cfg.get("contexto", []):
        s[c["nome"]] = contexto(s, c)
    s["ret1"] = np.log(s["aj_m1"] / s["aj_m2"])
    s["ret5"] = np.log(s["aj_m1"] / s["aj_m6"])
    s["vol20"] = s["rets_20"].map(lambda r: np.nanstd(r) if np.isfinite(r).sum() >= 10 else np.nan)
    mes = s["data"].dt.month
    s["mes_sen"] = np.sin(2 * np.pi * mes / 12)
    s["mes_cos"] = np.cos(2 * np.pi * mes / 12)
    return s
