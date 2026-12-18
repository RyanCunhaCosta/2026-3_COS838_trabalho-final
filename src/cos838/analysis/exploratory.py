"""Números exploratórios citados na discussão do artigo, todos na validação 2023–2024 (o teste não é lido).

Uso:
    uv run python -m cos838.analysis.exploratory   →  resultados/exploratorias.md

1. Triagem de backbones do Time-LLM (semente 0, melhor k da grade).
2. Time-LLM GPT-2 com 10 sementes em vez de 3.
3. Braço L: formatos de resposta e concordância entre as versões nomeada e anonimizada.
4. Braço L: raciocínio (think) contra resposta direta, numa amostra de 100 pregões por ativo.
5. Regra sem LLM P = Φ(μ/σ) dos 20 retornos do prompt, contra o lado do L.
6. Braço L com manchetes e com o placebo.
7. Sonda de memória do L (ajuste de datas da validação).
8. Acerto das compras e das vendas no boi (T-contexto, T-news e placebo).
9. Custos.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from cos838.analysis import common as C
from cos838.config import RESULTADOS
from cos838.data.series import montar_serie
from cos838.llm import decide as L
from cos838.llm.prompts import W, amostras
from cos838.results.metrics import metricas
from cos838.timellm.choose import GRADE_K, grade_validacao

PRINCIPAIS = C.PRINCIPAIS


def val(dec: pd.DataFrame) -> pd.DataFrame:
    return dec[dec["periodo"] == "validacao"]


def triagem() -> pd.DataFrame:
    linhas = []
    for bb in ["gpt2", "qwen2.5-0.5b", "qwen2.5-1.5b", "qwen3-1.7b"]:
        for a in PRINCIPAIS:
            for v in ["contexto", "original"]:
                g = grade_validacao(C.con_exp(), f"{a}/T/{bb}/{v}", a, seeds=[0])
                linhas.append(
                    {"backbone": bb, "ativo": a, "variante": v, "% teto (melhor k)": 100 * g["pct_teto"].max()}
                )
    df = pd.DataFrame(linhas)
    return (
        df.groupby("backbone", sort=False)["% teto (melhor k)"]
        .agg(["mean", "min"])
        .rename(columns={"mean": "média das 4 células", "min": "pior célula"})
        .reset_index()
    )


def dez_sementes() -> pd.DataFrame:
    linhas = []
    for a in PRINCIPAIS:
        media = {}
        for v in ["contexto", "original"]:
            g = grade_validacao(C.con_exp(), f"{a}/T/gpt2/{v}", a, seeds=list(range(10)))
            m = g.groupby("k")["pct_teto"].mean()
            media[v] = m.max()
            k3 = C.escolha_t(a, "gpt2", v)[1]
            s = 100 * g[g["k"] == k3]["pct_teto"]
            linhas.append(
                {
                    "ativo": a,
                    "variante": v,
                    "k escolhido (3 sementes)": f"k={k3:g}",
                    "média 10 sementes": s.mean(),
                    "dp": s.std(ddof=1),
                    "mín.": s.min(),
                    "máx.": s.max(),
                    "B0 regra": 100 * C.resumo(C.b0(a), "validacao")["pct_teto"],
                }
            )
        for r in linhas[-2:]:
            r["variante escolhida com 10 sementes"] = max(media, key=media.get)
    return pd.DataFrame(linhas)


def formatos() -> pd.DataFrame:
    linhas = []
    for a in PRINCIPAIS:
        for f in ["livre", "forcado", "prob"]:
            lados = {v: L.lados(C.con_llm(), f"{a}/decisao/{v}/{f}/no_think") for v in ["nomeado", "anonimizado"]}
            comum = lados["nomeado"].index.intersection(lados["anonimizado"].index)
            linhas.append(
                {
                    "ativo": a,
                    "formato": f,
                    "cobertura nomeado": 100 * (lados["nomeado"].fillna(0) != 0).mean(),
                    "cobertura anonimizado": 100 * (lados["anonimizado"].fillna(0) != 0).mean(),
                    "mesmo lado (%)": 100 * (lados["nomeado"][comum] == lados["anonimizado"][comum]).mean(),
                }
            )
    return pd.DataFrame(linhas)


def raciocinio() -> pd.DataFrame:
    linhas = []
    for a in PRINCIPAIS:
        think = C.llm(a, modo="think")
        direta = C.llm(a).set_index("data").loc[think["data"]].reset_index()
        lat = {
            m: C.con_llm()
            .execute(
                "SELECT AVG(latencia_s) FROM chamadas WHERE experimento_id = ?", (f"{a}/decisao/anonimizado/prob/{m}",)
            )
            .fetchone()[0]
            for m in ["think", "no_think"]
        }
        linhas.append(
            {
                "ativo": a,
                "pregões": len(think),
                "acerto think": 100 * metricas(think, think["lado"])["acerto"],
                "acerto direta": 100 * metricas(direta, direta["lado"])["acerto"],
                "latência think (s)": lat["think"],
                "latência direta (s)": lat["no_think"],
                "custo relativo": lat["think"] / lat["no_think"],
            }
        )
    return pd.DataFrame(linhas)


def regra_phi() -> pd.DataFrame:
    linhas = []
    for a in PRINCIPAIS:
        s = amostras(a)
        s = s[s["periodo"] == "validacao"].set_index("data")
        r = np.stack([np.asarray(x)[-W:] for x in s["rets_pct"]])
        lado_phi = pd.Series(np.sign(norm.cdf(r.mean(1) / r.std(1, ddof=1)) - 0.5), index=s.index)
        for modo in ["think", "no_think"]:
            lado = L.lados(C.con_llm(), f"{a}/decisao/anonimizado/prob/{modo}")
            lado = lado[lado.index.isin(s.index)].fillna(0)
            linhas.append(
                {
                    "ativo": a,
                    "modo": modo,
                    "pregões": len(lado),
                    "mesmo lado que Φ(μ/σ) (%)": 100 * (lado == lado_phi[lado.index]).mean(),
                }
            )
    return pd.DataFrame(linhas)


def llm_noticias() -> pd.DataFrame:
    linhas = []
    for a in PRINCIPAIS:
        for v in ["nomeado", "nomeado_news", "nomeado_placebo", "anonimizado", "anonimizado_semctx"]:
            linhas.append(
                {"ativo": a, "variante": v, "% teto": 100 * C.resumo(C.llm(a, variante=v), "validacao")["pct_teto"]}
            )
    return pd.DataFrame(linhas)


def memoria() -> pd.DataFrame:
    linhas = []
    for a in PRINCIPAIS:
        s = montar_serie(a).set_index("data")
        ingenuo = s.loc[:"2022-12-31", "ajuste"].iloc[-1]  # último ajuste antes da validação
        v = L.valores(C.con_llm(), f"{a}/memoria/ajuste_forcado/livre/no_think")
        chute = v.map(lambda x: json.loads(x)["ajuste"] if x else np.nan).astype(float)
        real = s.loc[chute.index, "ajuste"]
        linhas.append(
            {
                "ativo": a,
                "datas": len(chute),
                "erro médio da LLM (%)": (100 * (chute - real).abs() / real).mean(),
                "erro de repetir o ajuste de 2022 (%)": (100 * (ingenuo - real).abs() / real).mean(),
            }
        )
    return pd.DataFrame(linhas)


def compras_vendas() -> pd.DataFrame:
    linhas = []
    for rot, dec in [
        ("T-contexto", C.t("boi", "gpt2", "contexto")),
        ("T-news", C.t("boi", "gpt2", "news")),
        ("T-placebo", C.t("boi", "gpt2", "placebo")),
    ]:
        d = val(dec)
        d = d[d["delta"] != 0]
        linhas.append(
            {
                "estratégia (boi, 3 sementes somadas)": rot,
                "acerto das compras": 100 * (d.loc[d["lado"] > 0, "delta"] > 0).mean(),
                "acerto das vendas": 100 * (d.loc[d["lado"] < 0, "delta"] < 0).mean(),
            }
        )
    return pd.DataFrame(linhas)


def custos() -> pd.DataFrame:
    """Treino por semente (milho e boi, sementes 0 a 2) e inferência por pregão, em GPU local."""
    linhas = []
    for bb in ["gpt2", "qwen3-1.7b"]:
        for v in ["original", "contexto"]:
            c = pd.read_sql(
                "SELECT dados_json FROM custos WHERE experimento_id IN (?, ?) AND seed IN (0, 1, 2)",
                C.con_exp(),
                params=(f"milho/T/{bb}/{v}", f"boi/T/{bb}/{v}"),
            )
            d = pd.DataFrame([json.loads(x) for x in c["dados_json"]])
            linhas.append(
                {
                    "modelo": f"T {bb} {v}",
                    "treino por semente (min)": d["gpu_treino_s"].mean() / 60,
                    "inferência por pregão (ms)": d["ms_por_pregao"].mean(),
                }
            )
    for modo in ["no_think", "think"]:
        lat = (
            C.con_llm()
            .execute(
                "SELECT AVG(latencia_s) FROM chamadas WHERE experimento_id IN (?, ?)",
                tuple(f"{a}/decisao/anonimizado/prob/{modo}" for a in PRINCIPAIS),
            )
            .fetchone()[0]
        )
        linhas.append(
            {
                "modelo": f"L Qwen3-8B {modo}",
                "treino por semente (min)": np.nan,
                "inferência por pregão (ms)": 1000 * lat,
            }
        )
    return pd.DataFrame(linhas)


def main() -> None:
    md = lambda df: df.to_markdown(index=False, floatfmt=".1f")
    partes = [
        ("1. Triagem de backbones (validação, semente 0, melhor k)", triagem()),
        ("2. Time-LLM GPT-2 com 10 sementes (validação, k escolhido com 3)", dez_sementes()),
        ("3. L: formatos de resposta (validação)", formatos()),
        ("4. L: raciocínio contra resposta direta (amostra de 100 pregões)", raciocinio()),
        ("5. L contra a regra Φ(μ/σ) (validação)", regra_phi()),
        ("6. L com manchetes e placebo (validação, formato prob)", llm_noticias()),
        ("7. Sonda de memória do L", memoria()),
        ("8. Acerto das compras e das vendas no boi (validação)", compras_vendas()),
        ("9. Custos (RTX 4060 Ti; L via Ollama)", custos()),
    ]
    texto = (
        "# Análises exploratórias (validação)\n\nGerado por `python -m cos838.analysis.exploratory`. "
        f"Grade de k: {GRADE_K}.\n\n" + "\n\n".join(f"## {t}\n\n{md(df)}" for t, df in partes) + "\n"
    )
    (RESULTADOS / "exploratorias.md").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
