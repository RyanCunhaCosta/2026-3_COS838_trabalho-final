"""Meta-labeling do B0: decide quando seguir a regra escolhida.

Regressão logística em walk-forward, re-treinada no 1º pregão de cada mês só com os pares já realizados
(data_t1 anterior ao mês); o B0 meta opera quando a probabilidade de a regra acertar passa de 0,5.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def meta_walk_forward(s: pd.DataFrame, lado: pd.Series, feats: list[str]) -> pd.Series:
    """Probabilidade de a regra acertar em t, com modelo re-treinado todo mês só com pares já realizados."""
    acertou = (lado * s["delta"] > 0).astype(int)
    p = pd.Series(np.nan, index=s.index)
    mes = s["data"].dt.to_period("M")
    for m in mes[s["data"] >= "2019-01-01"].unique():
        idx = s.index[mes == m]
        treino = s.index[(s["data_t1"] < s.loc[idx[0], "data"]) & (lado != 0)]
        modelo = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
        modelo.fit(s.loc[treino, feats], acertou[treino])
        p[idx] = modelo.predict_proba(s.loc[idx, feats])[:, 1]
    return p
