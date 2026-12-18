"""Tabela 1 e Figura 2 do artigo: validação (2023–2024) e teste (2025 a out/2026) por ativo e estratégia.

Uso:
    uv run python -m cos838.analysis.main_table   →  resultados/tabela_principal.md e artigo/figuras/val_teste.{pdf,png}

Só lê os bancos de resultados; roda em segundos, sem GPU. T: média das 3 sementes, com a faixa (mín. a máx.)
do % do teto entre sementes no teste. ★ = variante escolhida na validação.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cos838.analysis import common as C
from cos838.config import RAIZ, RESULTADOS, carregar
from cos838.results import store

NOMES = {"gpt2": "GPT-2", "qwen3-1.7b": "Qwen3-1.7B"}


def estrategias(ativo: str) -> list[tuple[str, str, pd.DataFrame]]:
    """(rótulo da tabela, rótulo curto da figura, decisões) na ordem do artigo."""
    regra = store.escolha(C.con_exp(), f"{ativo}/B0/regra")["regra"]
    out = [(f"B0 regra ({regra})", "B0", C.b0(ativo, "regra"))]
    principal = ativo in C.PRINCIPAIS
    if principal:
        out.append(("B0 meta", None, C.b0(ativo, "meta")))
    for bb in ["gpt2", "qwen3-1.7b"] if principal else ["gpt2"]:
        var, k = C.escolha_t(ativo, bb)
        out.append(
            (
                f"T {NOMES[bb]} {var} (k={C.br(k, 2).rstrip('0').rstrip(',')}) ★",
                f"T {NOMES[bb].removesuffix('-1.7B')}★",
                C.t(ativo, bb),
            )
        )
    if principal:
        for var, rot in [("news", "T-news"), ("placebo", "T-placebo")]:
            k = C.escolha_t(ativo, "gpt2", var)[1]
            out.append((f"{rot} GPT-2 (k={C.br(k, 2).rstrip('0').rstrip(',')})", rot, C.t(ativo, "gpt2", var)))
    out.append(("L Qwen3-8B P anonimizado ★", "L★", C.llm(ativo)))
    return out


def tabela() -> tuple[pd.DataFrame, dict]:
    linhas, fig = [], {}
    for ativo in C.DO_ARTIGO:
        fig[ativo] = []
        for rotulo, curto, dec in estrategias(ativo):
            v, t = C.resumo(dec, "validacao"), C.resumo(dec, "teste")
            linhas.append(
                {
                    "ativo": ativo,
                    "estratégia": rotulo,
                    "val. cob.": f"{100 * v['cobertura']:.0f}",
                    "val. acerto": C.pct(v["acerto"]),
                    "val. % teto": C.pct(v["pct_teto"]),
                    "teste cob.": f"{100 * t['cobertura']:.0f}",
                    "teste acerto": C.pct(t["acerto"]),
                    "teste % teto": C.pct(t["pct_teto"]),
                    "faixa": f"{C.pct(t['faixa'][0])} a {C.pct(t['faixa'][1])}" if t["faixa"] else "",
                }
            )
            if curto:
                fig[ativo].append(
                    (
                        curto,
                        100 * v["pct_teto"],
                        100 * t["pct_teto"],
                        None if t["faixa"] is None else tuple(100 * np.array(t["faixa"])),
                    )
                )
    return pd.DataFrame(linhas), fig


def figura(dados: dict) -> None:
    titulos = {a: a if a in C.PRINCIPAIS else f"{carregar(a)['nome'].split()[0]} (replicação)" for a in C.DO_ARTIGO}
    cor_val, cor_teste, w = "#9aa7b8", "#1f4e79", 0.38
    fig, axes = plt.subplots(
        1, 4, figsize=(9, 3.4), sharey=True, gridspec_kw={"width_ratios": [len(v) for v in dados.values()]}
    )
    for ax, (ativo, linhas) in zip(axes, dados.items()):
        x = np.arange(len(linhas))
        ax.bar(x - w / 2, [l[1] for l in linhas], w, color=cor_val, label="validação 2023–24")
        ax.bar(x + w / 2, [l[2] for l in linhas], w, color=cor_teste, label="teste 2025–out/26")
        for i, l in enumerate(linhas):
            if l[3]:
                ax.vlines(i + w / 2, *l[3], color="black", lw=1)
        ax.axhline(0, color="black", lw=0.6)
        ax.axhline(linhas[0][2], color=cor_teste, lw=0.8, ls="--")  # B0 regra no teste
        ax.set_xticks(x, [l[0] for l in linhas], fontsize=8, rotation=35, ha="right")
        ax.set_title(titulos[ativo], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% do teto")
    h, lb = axes[0].get_legend_handles_labels()
    fig.legend(h, lb, frameon=False, fontsize=9, loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    for ext, kw in [
        ("pdf", {"metadata": {"CreationDate": None}}),
        ("png", {"dpi": 200}),
    ]:  # sem data: mesmo arquivo a cada execução
        fig.savefig(RAIZ / "artigo" / "figuras" / f"val_teste.{ext}", **kw)
    plt.close(fig)


def main() -> None:
    tab, dados = tabela()
    texto = (
        "# Tabela 1: validação e teste por ativo\n\nGerado por `python -m cos838.analysis.main_table`. "
        "Cobertura, acerto e resultado em % do teto. T: média de 3 sementes; faixa = mín. a máx. do % do teto "
        "entre sementes no teste. L: temperatura 0, uma execução. ★ = variante escolhida na validação.\n\n"
        + tab.to_markdown(index=False)
        + "\n"
    )
    (RESULTADOS / "tabela_principal.md").write_text(texto, encoding="utf-8")
    figura(dados)
    print(texto)


if __name__ == "__main__":
    main()
