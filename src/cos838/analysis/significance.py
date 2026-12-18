"""Significância e poder no teste (seção "Significância e poder" do artigo).

Uso:
    uv run python -m cos838.analysis.significance   →  resultados/significancia.md

- McNemar contra o B0 regra, nos pregões em que os dois operam (T: mediana do p entre as 3 sementes).
- Intervalo de 95% da diferença de % do teto (T − B0 e L − B0) por bootstrap em blocos móveis circulares de 10
  pregões, 10.000 reamostragens, com o mesmo calendário para os quatro ativos (permite a média dos ativos).
- Efeito mínimo detectável (poder de 80%, α = 5% bilateral) no acerto, contra 50%, e na diferença de % do teto.
- Sensibilidade do intervalo da média dos ativos a blocos de 1, 5, 10 e 20 pregões, e a autocorrelação das
  diferenças diárias de resultado (defasagens 1 a 10), que justifica o tamanho do bloco.
Estas análises foram feitas depois de avaliar o teste e só leem as decisões gravadas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm

from cos838.analysis import common as C
from cos838.config import RESULTADOS

REAMOSTRAGENS, BLOCO, SEMENTE = 10_000, 10, 20261217
Z = norm.ppf(0.975) + norm.ppf(0.80)


def mcnemar(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """p exato nos pregões em que as duas estratégias operam (a e b indexadas pela data)."""
    j = a[["lado", "delta"]].join(b[["lado"]].rename(columns={"lado": "lado_b"}), how="inner")
    j = j[(j["lado"] != 0) & (j["lado_b"] != 0)]
    certo_a, certo_b = np.sign(j["lado"]) == np.sign(j["delta"]), np.sign(j["lado_b"]) == np.sign(j["delta"])
    so_a, so_b = int((certo_a & ~certo_b).sum()), int((~certo_a & certo_b).sum())
    return binomtest(so_a, so_a + so_b, 0.5).pvalue if so_a + so_b else np.nan


def blocos(n: int, rng: np.random.Generator, bloco: int = BLOCO) -> np.ndarray:
    """Índices de REAMOSTRAGENS séries de n pregões, por blocos móveis circulares."""
    ini = rng.integers(0, n, size=(REAMOSTRAGENS, int(np.ceil(n / bloco))))
    return ((ini[:, :, None] + np.arange(bloco)) % n).reshape(REAMOSTRAGENS, -1)[:, :n]


def pnl_diario(dec: pd.DataFrame, calendario: pd.Index) -> np.ndarray:
    """Resultado diário no teste (média das sementes), no calendário comum (0 fora dos pregões do ativo)."""
    d = dec[dec["periodo"] == "teste"]
    pnl = d["lado"] * np.sign(d["delta"]) * d["teto"]
    return pnl.groupby(d["data"]).mean().reindex(calendario).fillna(0).to_numpy()


def main() -> None:
    dec = {a: {"B0": C.b0(a), "T": C.t(a, "gpt2"), "L": C.llm(a)} for a in C.DO_ARTIGO}
    cal = pd.Index(sorted(set().union(*(set(C.calendario(a).query("periodo == 'teste'").index) for a in C.DO_ARTIGO))))
    idx = blocos(len(cal), np.random.default_rng(SEMENTE))

    linhas, boots, testes, poder = [], {"T": [], "L": []}, [], []
    for a in C.DO_ARTIGO:
        teto = C.calendario(a)["teto"].reindex(cal).fillna(0).to_numpy()
        b0 = pnl_diario(dec[a]["B0"], cal)
        for braco in ["T", "L"]:
            dif = pnl_diario(dec[a][braco], cal) - b0
            bs = dif[idx].sum(1) / teto[idx].sum(1)
            boots[braco].append(bs)
            linhas.append(
                {
                    "ativo": a,
                    "comparação": f"{braco} − B0",
                    "Δ % teto": 100 * dif.sum() / teto.sum(),
                    "IC 95%": "{:+.1f} a {:+.1f}".format(*np.percentile(100 * bs, [2.5, 97.5])),
                    "EMD Δ (80%)": 100 * Z * bs.std(),
                }
            )
        teste = lambda d: d[d["periodo"] == "teste"]
        b0_te = teste(dec[a]["B0"]).set_index("data")
        p_t = np.median([mcnemar(g.set_index("data"), b0_te) for _, g in teste(dec[a]["T"]).groupby("seed")])
        testes.append(
            {
                "ativo": a,
                "McNemar T × B0 (mediana das sementes)": p_t,
                "McNemar L × B0": mcnemar(teste(dec[a]["L"]).set_index("data"), b0_te),
            }
        )
        n = int((b0_te["lado"] != 0).sum())
        poder.append({"ativo": a, "pregões operados (B0)": n, "EMD no acerto (pontos)": 100 * Z * 0.5 / np.sqrt(n)})

    for braco in ["T", "L"]:
        bs = np.mean(boots[braco], axis=0)
        linhas.append(
            {
                "ativo": "média dos 4",
                "comparação": f"{braco} − B0",
                "Δ % teto": np.mean([r["Δ % teto"] for r in linhas if r["comparação"] == f"{braco} − B0"]),
                "IC 95%": "{:+.1f} a {:+.1f}".format(*np.percentile(100 * bs, [2.5, 97.5])),
                "EMD Δ (80%)": 100 * Z * bs.std(),
            }
        )
    n = sum(p["pregões operados (B0)"] for p in poder)
    poder.append(
        {"ativo": "4 juntos", "pregões operados (B0)": n, "EMD no acerto (pontos)": 100 * Z * 0.5 / np.sqrt(n)}
    )

    # Sensibilidade do IC da média dos 4 ativos ao tamanho do bloco, e autocorrelação das diferenças diárias.
    difs = {
        braco: [pnl_diario(dec[a][braco], cal) - pnl_diario(dec[a]["B0"], cal) for a in C.DO_ARTIGO]
        for braco in ["T", "L"]
    }
    tetos = [C.calendario(a)["teto"].reindex(cal).fillna(0).to_numpy() for a in C.DO_ARTIGO]
    sens = []
    for bloco in (1, 5, 10, 20):
        ib = blocos(len(cal), np.random.default_rng(SEMENTE), bloco)
        linha = {"bloco (pregões)": bloco}
        for braco in ["T", "L"]:
            bs = np.mean([d[ib].sum(1) / tt[ib].sum(1) for d, tt in zip(difs[braco], tetos)], axis=0)
            linha[f"IC 95% {braco} − B0"] = "{:+.1f} a {:+.1f}".format(*np.percentile(100 * bs, [2.5, 97.5]))
        sens.append(linha)
    acf = []
    for braco in ["T", "L"]:
        for a, d in zip(C.DO_ARTIGO, difs[braco]):
            r = [pd.Series(d).autocorr(k) for k in range(1, 11)]
            acf.append(
                {
                    "comparação": f"{braco} − B0",
                    "ativo": a,
                    "maior autocorrelação em módulo (defasagens 1 a 10)": max(map(abs, r)),
                }
            )

    md = lambda df: df.to_markdown(index=False, floatfmt=".2f")
    texto = (
        "# Significância e poder no teste\n\nGerado por `python -m cos838.analysis.significance`. "
        f"T = GPT-2 na variante escolhida, resultado diário médio das 3 sementes; L = Qwen3-8B, P anonimizado. "
        f"Bootstrap em blocos de {BLOCO} pregões, {REAMOSTRAGENS} reamostragens, calendário comum de "
        f"{len(cal)} pregões. EMD = efeito mínimo detectável (poder 80%, α = 5%).\n\n"
        "## Diferença de % do teto contra o B0 regra\n\n" + md(pd.DataFrame(linhas)) + "\n\n"
        "## McNemar contra o B0 regra (p)\n\n" + md(pd.DataFrame(testes)) + "\n\n"
        "## Poder no acerto\n\n" + md(pd.DataFrame(poder)) + "\n\n"
        "## Sensibilidade do IC da média dos 4 ativos ao tamanho do bloco\n\n" + md(pd.DataFrame(sens)) + "\n\n"
        "## Autocorrelação das diferenças diárias de resultado\n\n" + md(pd.DataFrame(acf)) + "\n"
    )
    (RESULTADOS / "significancia.md").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
