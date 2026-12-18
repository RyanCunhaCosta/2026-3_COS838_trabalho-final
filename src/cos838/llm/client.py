"""Cliente mínimo da API local do Ollama (/api/chat), com resposta em JSON por schema."""

from __future__ import annotations

import json
import os
import time

import requests

URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
MODELO = "qwen3:8b"  # Q4_K_M
OPCOES = {"temperature": 0.0, "top_p": 1.0, "top_k": 1, "seed": 0, "num_ctx": 4096}


def info_modelo() -> dict:
    """Digest e quantização do modelo instalado, gravados com cada experimento."""
    det = requests.post(f"{URL}/api/show", json={"model": MODELO}, timeout=30).json().get("details", {})
    tags = {m["name"]: m for m in requests.get(f"{URL}/api/tags", timeout=10).json()["models"]}
    return {
        "modelo": MODELO,
        "digest": tags.get(MODELO, {}).get("digest"),
        "opcoes": OPCOES,
        "quantizacao": det.get("quantization_level"),
        "ollama": requests.get(f"{URL}/api/version", timeout=5).json()["version"],
    }


def chat(mensagens: list[dict], schema: dict, pensar: bool, opcoes: dict | None = None) -> dict:
    """Uma chamada sem streaming: resposta, JSON lido (ou None), raciocínio, tokens e latência."""
    corpo = {
        "model": MODELO,
        "messages": mensagens,
        "stream": False,
        "think": pensar,
        "format": schema,
        "options": OPCOES | (opcoes or {}),
        "keep_alive": "30m",
    }
    t0 = time.perf_counter()
    r = requests.post(f"{URL}/api/chat", json=corpo, timeout=1800)
    r.raise_for_status()
    j = r.json()
    msg = j.get("message", {})
    try:
        lido = json.loads(msg.get("content", ""))
    except json.JSONDecodeError:
        lido = None
    return {
        "resposta": msg.get("content", ""),
        "json": lido,
        "raciocinio": msg.get("thinking"),
        "latencia_s": time.perf_counter() - t0,
        "tokens_prompt": j.get("prompt_eval_count"),
        "tokens_saida": j.get("eval_count"),
    }
