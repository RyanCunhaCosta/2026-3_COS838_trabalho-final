"""Time-LLM enxuto (uma GPU, sem accelerate/deepspeed): o braço T do trabalho.

Adaptado de Time-LLM (Jin et al., "Time-LLM: Time Series Forecasting by Reprogramming Large
Language Models", ICLR 2024), https://github.com/KimMeen/Time-LLM, licença Apache-2.0:
models/TimeLLM.py (Model, FlattenHead, ReprogrammingLayer), layers/Embed.py (PatchEmbedding,
TokenEmbedding, ReplicationPad1d) e layers/StandardNorm.py (Normalize/RevIN).
Copyright dos autores originais; alterações deste arquivo:
  - backbone decoder-only qualquer do Hugging Face (AutoModel), congelado e inteiro, sem quantização;
    d_llm vem de config.hidden_size; GPT-2 em fp32 com autocast, os demais carregados em bf16;
  - protótipos de texto: se o vocabulário tiver mais de N_PROTO_FONTE (50 257, o do GPT-2) linhas, usa
    um subconjunto fixo e semeado de N_PROTO_FONTE linhas da tabela de embeddings de entrada, para que a
    mapping layer (V → num_tokens) tenha o mesmo tamanho em todos os backbones; no GPT-2 é a tabela toda,
    na ordem original;
  - prompt montado e tokenizado fora do modelo (uma vez por amostra) e passado já em ids, com
    padding à esquerda e attention_mask (o original concatena sem máscara);
  - série univariada (N = 1) e horizonte 1; sem o caminho de imputação/classificação.
"""

from __future__ import annotations

from math import sqrt

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoModel

N_PROTO_FONTE = 50257  # linhas de embedding que alimentam a mapping layer (= vocabulário do GPT-2)
SEED_PROTO = 0  # semente do subconjunto de linhas (fixa, independe da semente do treino)


def dtype_backbone(llm: str) -> torch.dtype:
    return torch.float32 if AutoConfig.from_pretrained(llm).model_type == "gpt2" else torch.bfloat16


def indices_proto(vocab: int, n: int = N_PROTO_FONTE, seed: int = SEED_PROTO) -> np.ndarray | None:
    """None = usa a tabela toda na ordem original; senão n linhas sorteadas (ordenadas) sem reposição."""
    if vocab <= n:
        return None
    return np.sort(np.random.default_rng(seed).choice(vocab, size=n, replace=False))


class Normalize(nn.Module):
    """RevIN sem parâmetros afins (como no Time-LLM, affine=False)."""

    def __init__(self, eps: float = 1e-5):
        super().__init__()
        self.eps = eps

    def norm(self, x):  # x: [B, T, N]
        self.mean = x.mean(dim=1, keepdim=True).detach()
        self.std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()
        return (x - self.mean) / self.std

    def denorm(self, x):
        return x * self.std + self.mean


class TokenEmbedding(nn.Module):
    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        self.conv = nn.Conv1d(c_in, d_model, kernel_size=3, padding=1, padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.conv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):  # [B*N, P, patch_len] -> [B*N, P, d_model]
        return self.conv(x.permute(0, 2, 1)).transpose(1, 2)


class PatchEmbedding(nn.Module):
    def __init__(self, d_model: int, patch_len: int, stride: int, dropout: float):
        super().__init__()
        self.patch_len, self.stride = patch_len, stride
        self.pad = nn.ReplicationPad1d((0, stride))
        self.value_embedding = TokenEmbedding(patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  # x: [B, N, T]
        n_vars = x.shape[1]
        x = self.pad(x).unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = x.reshape(x.shape[0] * x.shape[1], x.shape[2], x.shape[3])
        return self.dropout(self.value_embedding(x)), n_vars


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_keys: int, d_llm: int, dropout: float = 0.1):
        super().__init__()
        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(dropout)

    def forward(self, target, source, value):
        B, L, _ = target.shape
        S, _ = source.shape
        H = self.n_heads
        q = self.query_projection(target).view(B, L, H, -1)
        k = self.key_projection(source).view(S, H, -1)
        v = self.value_projection(value).view(S, H, -1)
        scale = 1.0 / sqrt(q.shape[-1])
        a = self.dropout(torch.softmax(scale * torch.einsum("blhe,she->bhls", q, k), dim=-1))
        out = torch.einsum("bhls,she->blhe", a, v).reshape(B, L, -1)
        return self.out_projection(out)


class FlattenHead(nn.Module):
    def __init__(self, nf: int, target_window: int, dropout: float):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.linear(self.flatten(x)))


class TimeLLM(nn.Module):
    def __init__(
        self,
        seq_len=60,
        pred_len=1,
        patch_len=12,
        stride=6,
        d_model=16,
        n_heads=8,
        d_ff=32,
        num_tokens=1000,
        dropout=0.1,
        llm="gpt2",
    ):
        super().__init__()
        self.seq_len, self.pred_len, self.d_ff = seq_len, pred_len, d_ff
        self.llm_nome = llm
        self.llm = AutoModel.from_pretrained(llm, dtype=dtype_backbone(llm))
        for p in self.llm.parameters():
            p.requires_grad = False
        # só para caber nos 8 GB: o gradiente atravessa o backbone congelado até a reprogramação
        self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.d_llm = self.llm.config.hidden_size
        emb = self.llm.get_input_embeddings().weight  # [V, d_llm], congelado
        idx = indices_proto(emb.shape[0])
        self.proto_idx = idx
        if idx is None:
            self.word_embeddings = emb
        else:  # cópia congelada das linhas sorteadas; fora do state_dict (recalculável pela semente)
            self.register_buffer("proto_fonte", emb.detach()[torch.as_tensor(idx)].clone(), persistent=False)
            self.word_embeddings = None
        self.vocab_total = emb.shape[0]
        self.vocab_size = emb.shape[0] if idx is None else len(idx)
        self.normalize_layers = Normalize()
        self.patch_embedding = PatchEmbedding(d_model, patch_len, stride, dropout)
        self.mapping_layer = nn.Linear(self.vocab_size, num_tokens)  # protótipos de texto
        self.reprogramming_layer = ReprogrammingLayer(d_model, n_heads, d_ff, self.d_llm)
        self.patch_nums = int((seq_len - patch_len) / stride + 2)
        self.output_projection = FlattenHead(d_ff * self.patch_nums, pred_len, dropout)

    def forward(self, x_enc, prompt_ids, prompt_mask):
        """x_enc: [B, T, 1] já em %, prompt_ids/mask: [B, Lp] (padding à esquerda)."""
        x_enc = self.normalize_layers.norm(x_enc)
        B, T, N = x_enc.shape
        x_enc = x_enc.permute(0, 2, 1).contiguous()  # [B, N, T]
        prompt_emb = self.llm.get_input_embeddings()(prompt_ids)  # [B, Lp, d_llm]
        we = self.word_embeddings if self.word_embeddings is not None else self.proto_fonte
        source = self.mapping_layer(we.permute(1, 0)).permute(1, 0)  # [K, d_llm]
        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out = self.reprogramming_layer(enc_out, source, source)  # [B*N, P, d_llm]
        h = torch.cat([prompt_emb, enc_out], dim=1)
        mask = torch.cat(
            [prompt_mask, torch.ones(B, enc_out.shape[1], dtype=prompt_mask.dtype, device=prompt_mask.device)], dim=1
        )
        pos = (mask.long().cumsum(-1) - 1).clamp(min=0)
        dec = self.llm(inputs_embeds=h, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
        dec = dec[:, :, : self.d_ff]
        dec = dec.reshape(-1, n_vars, dec.shape[-2], dec.shape[-1]).permute(0, 1, 3, 2).contiguous()
        dec = self.output_projection(dec[:, :, :, -self.patch_nums :])  # [B, N, pred_len]
        dec = dec.permute(0, 2, 1).contiguous()
        return self.normalize_layers.denorm(dec)  # [B, pred_len, N]

    def n_total(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def n_treinaveis(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
