"""B0: regra simples escolhida só no treino, mais um filtro de meta-labeling.

Uso:
    uv run python -m cos838.baseline.run [--ativos milho boi cafe soja]

Monta a série e as variáveis do ativo, escolhe a regra (rules.py), calcula a probabilidade de acerto (meta.py)
e grava `<ativo>/B0/regra` e `<ativo>/B0/meta` em resultados/experimentos.sqlite. Roda em segundos, em CPU.
"""

from __future__ import annotations

import argparse

import pandas as pd

from cos838.baseline.meta import meta_walk_forward
from cos838.baseline.rules import candidatas, escolher
from cos838.config import ATIVOS, carregar
from cos838.data.features import features
from cos838.data.series import montar_serie
from cos838.results import store
from cos838.results.metrics import lado_texto, metricas


def rodar(con, ativo: str) -> pd.DataFrame:
    cfg = carregar(ativo)
    s = features(montar_serie(ativo))
    cand = candidatas(s, cfg)
    regra, nota = escolher(s, cand)
    lado = cand[regra][0]
    p_meta = meta_walk_forward(s, lado, cfg["b0"]["feats"])
    lado_meta = lado * (p_meta > 0.5)
    resumo = []
    for variante, ld, pred in [("regra", lado, lado), ("meta", lado_meta, p_meta)]:
        eid = f"{ativo}/B0/{variante}"
        store.apagar(con, eid)
        store.criar_experimento(con, eid, {"feats": cfg["b0"]["feats"]})
        store.gravar_escolha(con, eid, {"regra": regra, "acerto_loyo_treino": nota})
        store.gravar(
            con,
            "inferencias",
            eid,
            pd.DataFrame(
                {
                    "seed": 0,
                    "data": s["data"].dt.strftime("%Y-%m-%d"),
                    "periodo": s["periodo"],
                    "ticker": s["ticker"],
                    "pred": pred,
                    "delta": s["delta"],
                    "lado": lado_texto(ld),
                }
            ),
        )
        for per in ["treino", "validacao", "teste"]:
            m = s["periodo"] == per
            resumo.append(
                {"ativo": ativo, "estrategia": f"B0 {variante} ({regra})", "periodo": per, **metricas(s[m], ld[m])}
            )
    return pd.DataFrame(resumo)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ativos", nargs="+", default=ATIVOS, choices=ATIVOS)
    a = ap.parse_args()
    con = store.conectar()
    res = pd.concat([rodar(con, ativo) for ativo in a.ativos])
    print(res.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
