"""Avalia o Time-LLM no teste (jan/2025 a out/2026), uma única vez, com a escolha feita na validação.

Uso (GPU com CUDA, depois de cos838.timellm.choose):
    uv run python -m cos838.timellm.evaluate --ativos milho boi --backbones gpt2 qwen3-1.7b
    uv run python -m cos838.timellm.evaluate --ativos milho boi --backbones gpt2 --grupo noticias

Exige a escolha gravada e nenhuma previsão de teste já existente. Carrega o checkpoint de cada semente,
prevê os pregões de teste um a um e grava as previsões; a decisão (faixa morta com o k escolhido) e as
métricas saem de cos838.analysis.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from cos838.config import ATIVOS
from cos838.results import store
from cos838.timellm.choose import GRUPOS, SEEDS
from cos838.timellm.model import TimeLLM
from cos838.timellm.samples import carregar_tokenizer, montar, prompts, tokenizar
from cos838.timellm.train import (
    BACKBONES,
    HP,
    checkpoint,
    deterministico,
    prever_um_a_um,
)


def testar(con, ativo: str, backbone: str, variante: str) -> None:
    eid = f"{ativo}/T/{backbone}/{variante}"
    store.escolha(con, eid)  # sem escolha gravada, o teste não abre
    n = con.execute(
        "SELECT COUNT(*) FROM inferencias WHERE experimento_id = ? AND periodo = 'teste'", (eid,)
    ).fetchone()[0]
    assert n == 0, f"{eid}: o teste já foi avaliado ({n} previsões)"
    s, x = montar(ativo)
    te = np.flatnonzero(s["periodo"] == "teste")
    s, x = s.iloc[te].reset_index(drop=True), x[te]
    s.attrs["ativo"] = ativo
    ids = tokenizar(prompts(s, x, variante), carregar_tokenizer(BACKBONES[backbone]))
    X = torch.tensor(x, dtype=torch.float32)
    for seed in SEEDS:
        torch.manual_seed(seed)
        modelo = TimeLLM(**HP, llm=BACKBONES[backbone]).to("cuda")
        modelo.load_state_dict(
            torch.load(checkpoint(ativo, backbone, variante, seed), map_location="cuda"), strict=False
        )
        pred, lat = prever_um_a_um(modelo, X, ids, "cuda")
        store.gravar(
            con,
            "inferencias",
            eid,
            pd.DataFrame(
                {
                    "seed": seed,
                    "data": s["data"].dt.strftime("%Y-%m-%d"),
                    "periodo": "teste",
                    "ticker": s["ticker"],
                    "pred": pred,
                    "vol20": s["vol20"] * 100,
                    "delta": s["delta"],
                    "latencia_ms": lat,
                }
            ),
        )
        del modelo
        torch.cuda.empty_cache()
    print(f"[{eid}] teste avaliado: {len(s)} pregões × {len(SEEDS)} sementes", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ativos", nargs="+", default=ATIVOS, choices=ATIVOS)
    ap.add_argument("--backbones", nargs="+", default=["gpt2"], choices=list(BACKBONES))
    ap.add_argument("--grupo", default="prompt", choices=list(GRUPOS))
    a = ap.parse_args()
    deterministico()
    con = store.conectar()
    for ativo in a.ativos:
        for backbone in a.backbones:
            for variante in GRUPOS[a.grupo]:
                testar(con, ativo, backbone, variante)


if __name__ == "__main__":
    main()
