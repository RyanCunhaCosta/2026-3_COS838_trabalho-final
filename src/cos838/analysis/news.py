"""Análises das notícias sem modelo (seção QP3): tom das manchetes e estudo de evento.

Uso (precisa de dados/noticias/noticias.sqlite, gerado por cos838.news.collect e .selecionar):
    uv run python -m cos838.analysis.news   →  resultados/noticias.md

- Tom do dia: maioria dos verbos de preço (sobe, avança × cai, recua...) nas manchetes relevantes disponíveis
  na decisão de t, comparada à direção de F_{t+1} − F_t; dias sem tom ou com ΔF = 0 ficam fora.
- Estudo de evento: os testes da etapa `efeitos` de cos838.news.pipeline (q de Benjamini-Hochberg).
- Sobreposição entre o placebo e o T-news: o placebo sorteia 5 entre as mesmas notícias relevantes do pregão.
"""

from __future__ import annotations

import re
import sqlite3

import numpy as np
import pandas as pd

from cos838.analysis import common as C
from cos838.config import NOTICIAS, RESULTADOS
from cos838.data.series import montar_serie

SOBE = re.compile(r"\b(sob(e|em|iu|ram)|alta|altas|avan[cç]\w*|valoriz\w*|firme\w*|dispara\w*)\b", re.IGNORECASE)
CAI = re.compile(
    r"\b(recu\w*|cai|caem|caiu|ca[ií]ram|queda\w*|desvaloriz\w*|baixa|baixas|despenc\w*|perde\w*)\b", re.IGNORECASE
)


def tom(titulo: str) -> int:
    """+1, −1 ou 0 pelo saldo de verbos de alta e de queda ("desvaloriza" não conta como alta)."""
    t = titulo or ""
    return int(np.sign(len(SOBE.findall(re.sub(r"desvaloriz\w*", " ", t, flags=re.IGNORECASE))) - len(CAI.findall(t))))


def acerto_do_tom(con, ativo: str) -> dict:
    s = montar_serie(ativo)[["data", "delta", "periodo"]].sort_values("data").reset_index(drop=True)
    n = pd.read_sql(
        "SELECT n.titulo, n.data_sp FROM relevancia r JOIN noticias_limpas n USING(url) "
        "WHERE r.ativo = ? AND r.relevante = 1",
        con,
        params=(ativo,),
    )
    i = np.searchsorted(s["data"].values, pd.to_datetime(n["data_sp"]).values, side="right")  # 1º pregão t > D
    n = n[i < len(s)].assign(data=s["data"].values[i[i < len(s)]], tom=lambda d: d["titulo"].map(tom))
    s["tom"] = np.sign(s["data"].map(n.groupby("data")["tom"].sum()).fillna(0))
    out = {"ativo": ativo}
    for rotulo, pers in [("treino (2018–2022)", ["aquecimento", "treino"]), ("validação", ["validacao"])]:
        d = s[s["periodo"].isin(pers) & (s["tom"] != 0) & (s["delta"] != 0)]
        out[f"acerto {rotulo}"] = 100 * (d["tom"] == np.sign(d["delta"])).mean()
        out[f"dias com tom, {rotulo}"] = len(d)
    return out


def sobreposicao_placebo(con) -> pd.DataFrame:
    """Quanto o placebo coincide com o T-news: as 5 sorteadas saem das mesmas notícias relevantes do pregão.

    Com n relevantes, o T-news usa as 5 de maior escore e o placebo 5 sorteadas sem reposição; a fração esperada
    de manchetes do placebo que também estão no T-news é 1 se n ≤ 5 e 5/n caso contrário.
    """
    n = pd.read_sql("SELECT ativo, data_pregao, n_disponiveis AS n FROM contexto_noticias WHERE variante = 'news'", con)
    n["data"] = pd.to_datetime(n["data_pregao"])
    linhas = []
    for a in C.PRINCIPAIS:
        cal = C.calendario(a)
        d = n[n["ativo"] == a].set_index("data").join(cal[["periodo"]], how="inner")
        for p in ["validacao", "teste"]:
            x = d[d["periodo"] == p]["n"]
            linhas.append(
                {
                    "ativo": a,
                    "período": p,
                    "mediana de relevantes": x.median(),
                    "% pregões com ≤ 5 (placebo = T-news)": 100 * (x <= 5).mean(),
                    "% esperado de manchetes em comum": 100 * np.where(x <= 5, 1.0, 5 / x.clip(lower=1)).mean(),
                }
            )
    return pd.DataFrame(linhas)


def main() -> None:
    con = sqlite3.connect(f"file:{NOTICIAS / 'noticias.sqlite'}?mode=ro", uri=True)
    tons = pd.DataFrame([acerto_do_tom(con, a) for a in C.PRINCIPAIS])
    placebo = sobreposicao_placebo(con)
    ef = pd.read_sql(
        "SELECT ativo, tipo, CASE WHEN tema LIKE 'controle%' THEN 'controle' ELSE 'tema' END AS grupo, q FROM efeitos",
        con,
    )
    contar = dict(testes=("q", "size"), menor_q=("q", "min"), q_abaixo_de_0_10=("q", lambda q: int((q < 0.10).sum())))
    resumo = pd.concat(
        [
            ef.groupby(["ativo", "tipo", "grupo"]).agg(**contar).reset_index(),
            ef.assign(ativo="total").groupby("ativo").agg(**contar).reset_index(),
        ]
    ).fillna("")
    md = lambda df: df.to_markdown(index=False, floatfmt=".3f")
    texto = (
        "# Notícias sem modelo\n\nGerado por `python -m cos838.analysis.news`.\n\n"
        "## Tom das manchetes contra a direção do pregão seguinte\n\n" + md(tons) + "\n\n"
        "## Estudo de evento (treino; temas e controles WASDE/CONAB; q de Benjamini-Hochberg)\n\n" + md(resumo) + "\n\n"
        "## Sobreposição entre o placebo e o T-news (as sorteadas saem das mesmas notícias relevantes)\n\n"
        + placebo.to_markdown(index=False, floatfmt=".1f")
        + "\n"
    )
    (RESULTADOS / "noticias.md").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
