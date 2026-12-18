"""Treina o Time-LLM e grava as previsões de treino e validação. O teste nem é montado aqui.

Uso (GPU com CUDA):
    uv run python -m cos838.timellm.train --ativos milho boi --backbones gpt2 --variantes original contexto
    uv run python -m cos838.timellm.train --ativos milho boi --backbones gpt2 --variantes news placebo

Por (ativo, backbone, variante, semente): Adam com MSE, lote 32, até 30 épocas, parada antecipada pela MSE
da validação (paciência 5). As linhas do teste são descartadas antes de montar os prompts. Com os algoritmos
determinísticos do PyTorch ligados, a mesma semente reproduz o mesmo resultado. Grava em
resultados/experimentos.sqlite (`<ativo>/T/<backbone>/<variante>`) e o melhor estado em resultados/checkpoints/.
O GPT-2 leva de 3 a 4 minutos por semente numa RTX 4060 Ti (8 GB).
"""

from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch

from cos838.config import ATIVOS, CHECKPOINTS, FIM_TREINO
from cos838.results import store
from cos838.timellm.model import TimeLLM
from cos838.timellm.samples import (
    MIN_FINITOS_TREINO,
    VARIANTES,
    carregar_tokenizer,
    colar,
    montar,
    prompts,
    tokenizar,
)

BACKBONES = {
    "gpt2": "gpt2",
    "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
}
HP = dict(seq_len=60, pred_len=1, patch_len=12, stride=6, d_model=16, n_heads=8, d_ff=32, num_tokens=1000, dropout=0.1)
TREINO = dict(lr=1e-3, batch=32, epocas=30, paciencia=5)


def deterministico() -> None:
    """Kernels determinísticos (a atenção cai para a SDPA "math"): mesma semente, mesmo resultado."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)


def checkpoint(ativo: str, backbone: str, variante: str, seed: int):
    return CHECKPOINTS / f"{ativo}_{backbone}_{variante}_seed{seed}.pt"


def lotes(n: int, tamanho: int, rng: np.random.Generator | None):
    idx = rng.permutation(n) if rng is not None else np.arange(n)
    for i in range(0, n, tamanho):
        yield idx[i : i + tamanho]


def _forward(modelo, X, ids, dev):
    pid, pm = colar(ids)
    with torch.autocast("cuda", dtype=torch.bfloat16):  # cabe nos 8 GB
        return modelo(X.unsqueeze(-1).to(dev), pid.to(dev), pm.to(dev))[:, 0, 0]


def prever(modelo, X, ids, dev, tamanho: int = 64) -> np.ndarray:
    modelo.eval()
    with torch.no_grad():
        return np.concatenate(
            [
                _forward(modelo, X[b], [ids[i] for i in b], dev).float().cpu().numpy()
                for b in lotes(len(X), tamanho, None)
            ]
        )


def prever_um_a_um(modelo, X, ids, dev) -> tuple[np.ndarray, np.ndarray]:
    """Uma inferência por pregão, como numa decisão diária: previsão (%) e latência (ms)."""
    modelo.eval()
    pred, lat = np.empty(len(X)), np.empty(len(X))
    with torch.no_grad():
        for i in range(len(X)):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred[i] = _forward(modelo, X[i : i + 1], [ids[i]], dev)[0].float().item()
            lat[i] = 1000 * (time.perf_counter() - t0)
    return pred, lat


def ajustar(modelo, X, y, ids, tr, va, seed: int, rotulo: str):
    """Adam + MSE com parada antecipada pela MSE de validação; devolve o melhor estado (sem o backbone)."""
    rng = np.random.default_rng(seed)
    Y = torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.Adam([p for p in modelo.parameters() if p.requires_grad], lr=TREINO["lr"])
    melhor, sem_melhora, estado, perdas = np.inf, 0, None, []
    for ep in range(1, TREINO["epocas"] + 1):
        modelo.train()
        soma = 0.0
        for b in lotes(len(tr), TREINO["batch"], rng):
            bi = tr[b]
            opt.zero_grad(set_to_none=True)
            out = _forward(modelo, X[bi], [ids[i] for i in bi], "cuda")
            loss = torch.nn.functional.mse_loss(out.float(), Y[bi].to("cuda"))
            loss.backward()
            opt.step()
            soma += loss.item() * len(bi)
        mse_va = float(np.mean((prever(modelo, X[va], [ids[i] for i in va], "cuda") - y[va]) ** 2))
        perdas.append({"epoca": ep, "mse_treino": soma / len(tr), "mse_validacao": mse_va})
        print(f"[{rotulo}] época {ep}: treino {soma / len(tr):.4f}  validação {mse_va:.4f}", flush=True)
        if mse_va < melhor - 1e-6:
            melhor, sem_melhora = mse_va, 0
            estado = copy.deepcopy({k: v for k, v in modelo.state_dict().items() if not k.startswith("llm.")})
        else:
            sem_melhora += 1
            if sem_melhora >= TREINO["paciencia"]:
                break
    return estado, pd.DataFrame(perdas)


def treinar(con, s: pd.DataFrame, x: np.ndarray, backbone: str, variante: str, seed: int) -> None:
    ativo = s.attrs["ativo"]
    eid = f"{ativo}/T/{backbone}/{variante}"
    hf = BACKBONES[backbone]
    textos = prompts(s, x, variante)
    ids = tokenizar(textos, carregar_tokenizer(hf))
    tr = np.flatnonzero(
        (s["data"] <= FIM_TREINO) & (s["data_t1"] <= FIM_TREINO) & (s["n_finitos"] >= MIN_FINITOS_TREINO)
    )
    va = np.flatnonzero(s["periodo"] == "validacao")
    X = torch.tensor(x, dtype=torch.float32)
    y = s["alvo"].values * 100.0  # retorno de t para t+1, em %

    torch.manual_seed(seed)
    np.random.seed(seed)
    modelo = TimeLLM(**HP, llm=hf).to("cuda")
    assert max(map(len, ids)) + modelo.patch_nums <= modelo.llm.config.max_position_embeddings, (
        "prompt + patches excedem as posições do backbone"
    )
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    estado, perdas = ajustar(modelo, X, y, ids, tr, va, seed, f"{eid} s{seed}")
    t_treino = time.perf_counter() - t0
    modelo.load_state_dict(estado, strict=False)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    torch.save(estado, checkpoint(ativo, backbone, variante, seed))
    pred, lat = prever_um_a_um(modelo, X, ids, "cuda")

    store.criar_experimento(con, eid, {"hf_id": hf, "variante": variante, "hp": HP, "treino": TREINO})
    store.apagar(con, eid, seed)
    store.gravar(con, "perdas", eid, perdas.assign(seed=seed))
    store.gravar(
        con,
        "inferencias",
        eid,
        pd.DataFrame(
            {
                "seed": seed,
                "data": s["data"].dt.strftime("%Y-%m-%d"),
                "periodo": s["periodo"],
                "ticker": s["ticker"],
                "pred": pred,
                "vol20": s["vol20"] * 100,
                "delta": s["delta"],
                "latencia_ms": lat,
            }
        ),
    )
    store.gravar_custos(
        con,
        eid,
        seed,
        {
            "params_treinaveis": modelo.n_treinaveis(),
            "params_total": modelo.n_total(),
            "epocas": len(perdas),
            "melhor_epoca": int(perdas["mse_validacao"].idxmin()) + 1,
            "gpu_treino_s": t_treino,
            "ms_por_pregao": float(lat.mean()),
            "vram_pico_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "tokens_prompt_medio": float(np.mean([len(t) for t in ids])),
            "gpu": torch.cuda.get_device_name(0),
        },
    )
    print(f"[{eid} s{seed}] {t_treino:.0f} s, {len(perdas)} épocas", flush=True)
    del modelo, estado
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ativos", nargs="+", default=ATIVOS, choices=ATIVOS)
    ap.add_argument("--backbones", nargs="+", default=["gpt2"], choices=list(BACKBONES))
    ap.add_argument("--variantes", nargs="+", default=["original", "contexto"], choices=VARIANTES)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--refazer", action="store_true", help="treina de novo sementes já gravadas")
    a = ap.parse_args()
    deterministico()
    con = store.conectar()
    for ativo in a.ativos:
        s, x = montar(ativo)
        fora_do_teste = (s["periodo"] != "teste").values  # o teste sai antes de qualquer prompt
        s, x = s[fora_do_teste].reset_index(drop=True), x[fora_do_teste]
        s.attrs["ativo"] = ativo
        for backbone in a.backbones:
            for variante in a.variantes:
                for seed in a.seeds:
                    eid = f"{ativo}/T/{backbone}/{variante}"
                    feito = con.execute(
                        "SELECT 1 FROM custos WHERE experimento_id = ? AND seed = ?", (eid, seed)
                    ).fetchone()
                    if feito and not a.refazer:
                        print(f"[{eid} s{seed}] já gravado", flush=True)
                        continue
                    treinar(con, s, x, backbone, variante, seed)


if __name__ == "__main__":
    main()
