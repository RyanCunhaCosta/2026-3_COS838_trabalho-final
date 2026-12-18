"""Notícias → relevância por ativo → temas → estudo de evento → texto de notícias para o Time-LLM.

Uso (CPU; lê dados/noticias/noticias.sqlite, gerado por cos838.news.collect):
    uv run python -m cos838.news.pipeline [etapa ...]
Etapas (padrão: todas, em ordem): limpar relevancia temas efeitos contexto

  limpar      deduplica por URL e por título no mesmo dia; data civil em São Paulo;
  relevancia  léxico (termos fortes e amplos) e similaridade de embeddings (e5-small) com um protótipo do ativo;
  temas       20 temas por ativo (k-means nos embeddings do treino);
  efeitos     estudo de evento por tema (retorno anormal acumulado em 1, 5 e 20 pregões, erros de Newey-West,
              correção de Benjamini-Hochberg sobre todos os testes);
  contexto    texto de cada pregão: as 5 manchetes de maior escore (news) e 5 sorteadas entre todas as
              relevantes do pregão (placebo, "aleatorio"; sorteio fixo por data).

Tudo o que é ajustado (protótipos, limiares, temas, retorno anormal, efeitos) usa só o treino 2018–2022.
Regra contra vazamento: notícia publicada no dia civil D (America/Sao_Paulo) só entra na decisão do primeiro
pregão t > D.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import unicodedata
from datetime import date

import numpy as np
import pandas as pd

from cos838.config import NOTICIAS
from cos838.data.raw import ler_externo
from cos838.data.series import montar_serie

ART = NOTICIAS / "analise"  # embeddings, protótipos e séries intermediárias
DB = NOTICIAS / "noticias.sqlite"
EMB_NPY = ART / "embeddings_e5small.npy"
EMB_IDS = ART / "embeddings_urls.json"

TREINO = (date(2018, 1, 1), date(2022, 12, 31))
VALID = (date(2023, 1, 1), date(2024, 12, 31))
TESTE = (date(2025, 1, 1), date(2026, 10, 31))
ATIVOS = ["milho", "boi"]
DEVICE = "cpu"
MODELO = "intfloat/multilingual-e5-small"
K_TEMAS = 20
HS = [1, 5, 20]
SEMENTE = 0


def periodo(d: date) -> str:
    for nome, (a, b) in (("treino", TREINO), ("validacao", VALID), ("teste", TESTE)):
        if a <= d <= b:
            return nome
    return "fora"


def con():
    c = sqlite3.connect(DB, timeout=120)
    c.execute("PRAGMA busy_timeout=120000")
    return c


def sem_acento(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch))


# --------------------------------------------------------------------------- 1. limpeza
def norm_url(u: str) -> str:
    u = re.sub(r"^https?://(www\.)?", "", u.strip().lower())
    return u.split("?")[0].split("#")[0].rstrip("/")


def norm_titulo(t: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", sem_acento((t or "").lower())).strip()


def limpar():
    c = con()
    df = pd.read_sql("SELECT url, fonte, secao, titulo, lead, publicado_em_utc FROM noticias", c)
    n0 = len(df)
    por_fonte0 = df.groupby("fonte").size().to_dict()
    df = df.dropna(subset=["publicado_em_utc", "titulo"])
    sp = pd.to_datetime(df["publicado_em_utc"], utc=True).dt.tz_convert("America/Sao_Paulo")
    df["publicado_em_sp"] = sp.dt.strftime("%Y-%m-%dT%H:%M:%S%z")
    df["data_sp"] = sp.dt.strftime("%Y-%m-%d")
    df = df.sort_values("publicado_em_utc")
    df["url_norm"] = df["url"].map(norm_url)
    n_sem_data = n0 - len(df)
    df = df.drop_duplicates("url_norm", keep="first")
    n1 = len(df)
    df["titulo_norm"] = df["titulo"].map(norm_titulo)
    df = df.drop_duplicates(["titulo_norm", "data_sp"], keep="first")  # mesmo título no mesmo dia: o mais cedo
    n2 = len(df)
    df["periodo"] = pd.to_datetime(df["data_sp"]).dt.date.map(periodo)
    df = df[df["periodo"] != "fora"]
    n3 = len(df)
    df = df.drop(columns=["url_norm"]).reset_index(drop=True)
    df.to_sql("noticias_limpas", c, if_exists="replace", index=False)
    stats = {
        "bruto": n0,
        "sem_data_ou_titulo": n_sem_data,
        "dup_url": n0 - n_sem_data - n1,
        "dup_titulo_dia": n1 - n2,
        "fora_periodo_sp": n2 - n3,
        "limpo": n3,
        "bruto_por_fonte": por_fonte0,
        "limpo_por_fonte": df.groupby("fonte").size().to_dict(),
    }
    c.execute("CREATE TABLE IF NOT EXISTS meta_analise(chave TEXT PRIMARY KEY, valor TEXT)")
    c.execute("INSERT OR REPLACE INTO meta_analise VALUES ('limpeza', ?)", (json.dumps(stats, ensure_ascii=False),))
    c.commit()
    print("limpeza:", stats)


# --------------------------------------------------------------------------- 2. relevância
FORTE = {
    "milho": re.compile(r"\b(milho|safrinha|etanol de milho)\b", re.IGNORECASE),
    "boi": re.compile(
        r"\b(boi gordo|boi|bois|arrobas?|bovinos?|bovina|carne bovina|frigor[ií]fic\w*|pecu[aá]ria de corte)\b",
        re.IGNORECASE,
    ),
}
AMPLO = {
    "milho": re.compile(
        r"\b(cereal|cereais|gr[aã]os?|ra[cç][aã]o|etanol|ddgs?|cbot|chicago|segunda safra|2ª safra|usda|wasde|conab)\b",
        re.IGNORECASE,
    ),
    "boi": re.compile(
        r"\b(pecu[aá]ri\w*|gado|bezerr\w*|novilh\w*|vacas?|carnes?|abates?|abatid\w*|confinament\w*|pastage\w*|reposi[cç][aã]o)\b",
        re.IGNORECASE,
    ),
}
SECAO_FORTE = {"milho": re.compile(r"milho"), "boi": re.compile(r"(^|/)(noticias/boi|analises/boi|pecuaria/boi)")}
EXCLUIR = [  # trechos removidos antes de casar os termos
    re.compile(
        r"\babat\w*\s+(?:\w+\s+){0,3}(?:d[íi]vidas?|impostos?|tributos?|juros|cr[ée]ditos?|d[ée]bitos?|ir)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bbumba[- ]meu[- ]boi\b|\bboi[- ]bumb[aá]\b|\bboi de piranha\b|\bolho de boi\b", re.IGNORECASE),
    re.compile(r"\bmilh(?:õ|o)es\b|\bmilh[aã]o\b|\bmilhares\b", re.IGNORECASE),
]


def _limpa_excl(s: str) -> str:
    for rx in EXCLUIR:
        s = rx.sub(" ", s)
    return s


def score_lexico(ativo: str, titulo: str, lead: str, secao: str) -> tuple[float, bool, bool]:
    t, l = _limpa_excl(titulo or ""), _limpa_excl(lead or "")
    ft, fl = len(FORTE[ativo].findall(t)), len(FORTE[ativo].findall(l))
    at, al = len(AMPLO[ativo].findall(t)), len(AMPLO[ativo].findall(l))
    sec = bool(SECAO_FORTE[ativo].search(secao or ""))
    if (
        ativo == "milho"
        and re.search(r"\b(cbot|chicago)\b", t, re.IGNORECASE)
        and re.search(r"\bmilho\b", t + " " + l, re.IGNORECASE)
    ):
        ft += 1  # CBOT/Chicago + milho
    score = 2.0 * ft + 1.0 * fl + 0.5 * at + 0.25 * al + (1.5 if sec else 0.0)
    forte = ft > 0 or sec
    amplo = (not forte) and (fl > 0 or at > 0 or al > 0)
    return score, forte, amplo


def embeddings(df: pd.DataFrame) -> np.ndarray:
    """e5-small em CPU, cache em .npy (só calcula URLs novas)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    cache_ids = json.loads(EMB_IDS.read_text()) if EMB_IDS.exists() else []
    cache = np.load(EMB_NPY) if EMB_NPY.exists() and cache_ids else np.zeros((0, 384), np.float32)
    pos = {u: i for i, u in enumerate(cache_ids)}
    falta = [i for i, u in enumerate(df["url"]) if u not in pos]
    if falta:
        tok = AutoTokenizer.from_pretrained(MODELO)
        mod = AutoModel.from_pretrained(MODELO).to(DEVICE).eval()
        textos = ["query: " + (r.titulo or "") + ". " + (r.lead or "") for r in df.iloc[falta].itertuples()]
        novos = []
        with torch.inference_mode():
            for k in range(0, len(textos), 128):
                b = tok(textos[k : k + 128], padding=True, truncation=True, max_length=128, return_tensors="pt").to(
                    DEVICE
                )
                h = mod(**b).last_hidden_state
                m = b["attention_mask"].unsqueeze(-1).float()
                e = (h * m).sum(1) / m.sum(1)
                novos.append(torch.nn.functional.normalize(e, dim=-1).numpy().astype(np.float32))
                if (k // 128) % 20 == 0:
                    print(f"  embeddings {k + len(b['input_ids'])}/{len(textos)}", flush=True)
        novos = np.vstack(novos)
        cache = np.vstack([cache, novos])
        cache_ids = cache_ids + [df["url"].iloc[i] for i in falta]
        np.save(EMB_NPY, cache)
        EMB_IDS.write_text(json.dumps(cache_ids))
        pos = {u: i for i, u in enumerate(cache_ids)}
    return cache[[pos[u] for u in df["url"]]]


def relevancia():
    c = con()
    df = pd.read_sql("SELECT url, fonte, secao, titulo, lead, data_sp, periodo FROM noticias_limpas", c)
    df[["titulo", "lead", "secao"]] = df[["titulo", "lead", "secao"]].fillna("")
    E = embeddings(df)
    treino = (df["periodo"] == "treino").values
    linhas, meta, lexs, cos = [], {}, {}, {}
    for a in ATIVOS:
        lex = [score_lexico(a, r.titulo, r.lead, r.secao) for r in df.itertuples()]
        lexs[a] = (np.array([x[0] for x in lex]), np.array([x[1] for x in lex]), np.array([x[2] for x in lex]))
        proto = E[treino & lexs[a][1]].mean(0)
        proto /= np.linalg.norm(proto)
        np.save(ART / f"prototipo_{a}.npy", proto)
        cos[a] = E @ proto
    for a in ATIVOS:
        s_lex, forte, amplo = lexs[a]
        outro = [b for b in ATIVOS if b != a][0]
        margem = cos[a] - cos[outro]  # e5 comprime os cossenos (~0,93): a margem separa milho de boi
        p25 = float(np.percentile(cos[a][treino & forte], 25))
        p25m = float(np.percentile(margem[treino & forte], 25))
        rel_brief = forte | (amplo & (cos[a] > p25))  # regra do enunciado (referência)
        rel = forte | (amplo & (cos[a] > p25) & (margem > p25m))  # regra adotada (+ margem, também do treino)
        meta[a] = {
            "p25_cos_fortes_treino": p25,
            "p25_margem_fortes_treino": p25m,
            "n_fortes_treino": int((treino & forte).sum()),
            "relevantes_regra_enunciado": int(rel_brief.sum()),
        }
        linhas.append(
            pd.DataFrame(
                {
                    "url": df["url"],
                    "ativo": a,
                    "score_lex": s_lex,
                    "score_emb": cos[a],
                    "margem": margem,
                    "forte": forte.astype(int),
                    "amplo": amplo.astype(int),
                    "relevante_enunciado": rel_brief.astype(int),
                    "relevante": rel.astype(int),
                }
            )
        )
        print(a, meta[a], "relevantes:", int(rel.sum()), "(fortes", int(forte.sum()), ")")
    out = pd.concat(linhas)
    out[out["forte"].astype(bool) | out["amplo"].astype(bool)].to_sql("relevancia", c, if_exists="replace", index=False)
    c.execute("INSERT OR REPLACE INTO meta_analise VALUES ('relevancia', ?)", (json.dumps(meta),))
    c.commit()


# --------------------------------------------------------------------------- 3. série e alinhamento
def serie_ativo(ativo: str) -> pd.DataFrame:
    """Série do B0 + retorno anormal por linha (modelo ajustado no treino)."""
    s = montar_serie(ativo)[["data", "ticker", "ajuste", "ajuste_t1", "data_t1"]].copy()
    s["data"] = pd.to_datetime(s["data"])
    s["data_t1"] = pd.to_datetime(s["data_t1"])
    s = s.sort_values("data").reset_index(drop=True)
    s["y"] = np.log(s["ajuste_t1"] / s["ajuste"])  # r_{t+1}: retorno da decisão de t
    tr = (s["data_t1"].dt.date <= TREINO[1]) & (s["data"].dt.date >= TREINO[0])
    if ativo == "milho":
        zc, ptax = ler_externo("yahoo", "ZC=F"), ler_externo("bcb", "ptax_venda")
        ptax_zc = ptax.reindex(ptax.index.union(zc.index)).ffill().reindex(zc.index)  # PTAX do mesmo dia ou anterior
        brl = np.log(zc * ptax_zc).dropna()

        def ate(d):  # valor do último dia ≤ d
            i = np.searchsorted(brl.index.values, d.values, side="right") - 1
            return np.where(i >= 0, brl.values[np.clip(i, 0, None)], np.nan)

        s["chi"] = ate(s["data_t1"]) - ate(s["data"])  # Chicago em R$ na mesma janela t→t+1
        ok = tr & s["chi"].notna() & s["y"].notna()
        X = np.c_[np.ones(ok.sum()), s.loc[ok, "chi"]]
        beta = np.linalg.lstsq(X, s.loc[ok, "y"], rcond=None)[0]
        s["ar"] = s["y"] - (beta[0] + beta[1] * s["chi"].fillna(0))
        modelo = {"tipo": "residuo_chicago_brl", "a": float(beta[0]), "b": float(beta[1]), "n": int(ok.sum())}
    else:
        mu = float(s.loc[tr, "y"].mean())
        s["ar"] = s["y"] - mu
        modelo = {"tipo": "menos_media_treino", "media": mu, "n": int(tr.sum())}
    modelo["sd_ar_treino"] = float(s.loc[tr, "ar"].std())
    s.attrs["modelo"] = modelo
    return s


def decisao_de(datas_noticia: pd.Series, pregoes: pd.Series) -> pd.Series:
    """Primeiro pregão t > D (D = dia civil da notícia em São Paulo)."""
    p = pregoes.sort_values().values
    d = pd.to_datetime(datas_noticia).values
    i = np.searchsorted(p, d, side="right")
    return pd.Series(
        np.where(i < len(p), p[np.clip(i, 0, len(p) - 1)], np.datetime64("NaT", "ns")), index=datas_noticia.index
    )


def noticias_relevantes(c, ativo: str) -> pd.DataFrame:
    return pd.read_sql(
        """SELECT n.url, n.fonte, n.secao, n.titulo, n.lead, n.data_sp, n.publicado_em_sp, n.periodo,
                                 r.score_lex, r.score_emb, r.forte
                          FROM relevancia r JOIN noticias_limpas n USING(url)
                          WHERE r.ativo=? AND r.relevante=1 ORDER BY n.publicado_em_sp""",
        c,
        params=(ativo,),
    )


# --------------------------------------------------------------------------- 4. temas e efeitos
STOP = set(
    [
        "a",
        "o",
        "e",
        "é",
        "de",
        "da",
        "do",
        "das",
        "dos",
        "em",
        "no",
        "na",
        "nos",
        "nas",
        "um",
        "uma",
        "uns",
        "umas",
        "para",
        "por",
        "com",
        "sem",
        "sob",
        "sobre",
        "que",
        "se",
        "ao",
        "aos",
        "à",
        "às",
        "como",
        "mais",
        "menos",
        "mas",
        "ou",
        "já",
        "até",
        "entre",
        "após",
        "antes",
        "pelo",
        "pela",
        "pelos",
        "pelas",
        "seu",
        "sua",
        "seus",
        "suas",
        "este",
        "esta",
        "isso",
        "essa",
        "esse",
        "ser",
        "foi",
        "são",
        "está",
        "estão",
        "tem",
        "têm",
        "ter",
        "há",
        "nesta",
        "neste",
        "nessa",
        "nesse",
        "diz",
        "afirma",
        "segundo",
        "deve",
        "podem",
        "pode",
        "veja",
        "confira",
        "saiba",
        "2018",
        "2019",
        "2020",
        "2021",
        "2022",
        "2023",
        "2024",
        "2025",
        "2026",
        "r",
        "rs",
        "us",
        "mil",
        "vs",
        "the",
        "of",
        "and",
        "to",
        "in",
    ]
)


def _tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-záàâãéêíóôõúç]+", (s or "").lower()) if len(w) > 2 and w not in STOP]


def temas():
    from sklearn.cluster import KMeans

    c = con()
    ids = json.loads(EMB_IDS.read_text())
    E_all = np.load(EMB_NPY)
    pos = {u: i for i, u in enumerate(ids)}
    linhas_t, atrib = [], []
    for a in ATIVOS:
        df = noticias_relevantes(c, a)
        E = E_all[[pos[u] for u in df["url"]]]
        tr = (df["periodo"] == "treino").values
        km = KMeans(n_clusters=K_TEMAS, n_init=10, random_state=SEMENTE).fit(E[tr])
        C = km.cluster_centers_ / np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True)
        np.save(ART / f"centroides_{a}.npy", C)
        sim = E @ C.T
        df["tema"] = sim.argmax(1)
        df["sim_tema"] = sim.max(1)
        atrib.append(df[["url"]].assign(ativo=a, tema=df["tema"], sim_tema=df["sim_tema"]))
        # c-TF-IDF dos títulos de treino por tema
        dtr = df[tr]
        cont = {k: {} for k in range(K_TEMAS)}
        for t, k in zip(dtr["titulo"], dtr["tema"]):
            for w in set(_tokens(t)):
                cont[k][w] = cont[k].get(w, 0) + 1
        df_w = {}
        for k in cont:
            for w in cont[k]:
                df_w[w] = df_w.get(w, 0) + 1
        for k in range(K_TEMAS):
            n_k = int((dtr["tema"] == k).sum())
            sc = {w: (n / max(n_k, 1)) * np.log(1 + K_TEMAS / df_w[w]) for w, n in cont[k].items() if n >= 3}
            top = [w for w, _ in sorted(sc.items(), key=lambda x: -x[1])[:8]]
            ex = dtr[dtr["tema"] == k].sort_values("sim_tema", ascending=False)["titulo"].head(3).tolist()
            linhas_t.append(
                {
                    "ativo": a,
                    "tema": k,
                    "top_termos": ", ".join(top),
                    "n_treino": n_k,
                    "exemplos": json.dumps(ex, ensure_ascii=False),
                }
            )
        print(a, "temas ok")
    pd.DataFrame(linhas_t).to_sql("temas", c, if_exists="replace", index=False)
    pd.concat(atrib).to_sql("tema_noticia", c, if_exists="replace", index=False)
    c.commit()


def _nw(x: np.ndarray, lags: int) -> tuple[float, float]:
    import statsmodels.api as sm

    r = sm.OLS(x, np.ones_like(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(r.tvalues[0]), float(r.pvalues[0])


RX_CONTROLE = {
    "milho": re.compile(
        r"\b(wasde|usda)\b.*\b(oferta|demanda|relat[óo]rio|estimativ\w*|estoques?|safra)\b|"
        r"\bconab\b.*\b(levantamento|safra|estimativ\w*|produ[cç][aã]o)\b|"
        r"\b(oferta|demanda|relat[óo]rio|estimativ\w*|estoques?|safra|levantamento)\b.*\b(wasde|usda|conab)\b",
        re.IGNORECASE,
    ),
}
RX_CONTROLE["boi"] = RX_CONTROLE["milho"]
_NAO_MENSAL = r"(?!.*\b(semana\w*|semanais|condi[cç]\w+|lavouras|vendas|inspe[cç]\w+|exporta[cç]\w+|progresso|plantio|colheita|leil[aã]o|pepro)\b)"  # noqa: E501
RX_WASDE = re.compile(
    r"^"
    + _NAO_MENSAL
    + r"(?=.*\b(usda|wasde)\b)(?=.*\b(wasde|estimativ\w*|estoques?|produ[cç][aã]o|oferta|relat[óo]rio|proje\w*|eleva|corta|reduz|revis\w*)\b)",  # noqa: E501
    re.IGNORECASE,
)
RX_CONAB = re.compile(
    r"^"
    + _NAO_MENSAL
    + r"(?=.*\bconab\b)(?=.*\b(levantamento|estimativ\w*|safra|produ[cç][aã]o|proje\w*|eleva|corta|reduz|revis\w*)\b)",
    re.IGNORECASE,
)


def efeitos():
    from statsmodels.stats.multitest import multipletests

    c = con()
    tn = pd.read_sql("SELECT * FROM tema_noticia", c)
    out, modelos = [], {}
    for a in ATIVOS:
        s = serie_ativo(a)
        modelos[a] = s.attrs["modelo"]
        s.to_pickle(ART / f"serie_{a}.pkl")  # cache para o contexto
        df = noticias_relevantes(c, a).merge(tn[tn["ativo"] == a][["url", "tema"]], on="url")
        df["t_dec"] = decisao_de(df["data_sp"], s["data"])
        ar = s["ar"].values
        idx = {d: i for i, d in enumerate(s["data"])}
        fim_tr = pd.Timestamp(TREINO[1])
        dt1 = s["data_t1"].values
        # contemporâneo: linha cuja janela termina em D (r de D)
        idx_t1 = {d: i for i, d in enumerate(s["data_t1"])}

        def car(i, h):
            if i + h > len(s) or pd.Timestamp(dt1[i + h - 1]) > fim_tr:
                return np.nan
            return ar[i : i + h].sum()

        grupos = {f"tema_{k}": g for k, g in df.groupby("tema")}
        # controle positivo: notícias (de qualquer ativo) com WASDE/USDA/CONAB no título — proxy de calendário
        todas = pd.read_sql("SELECT url, titulo, data_sp, periodo FROM noticias_limpas", c)
        ctrl = todas[todas["titulo"].fillna("").str.contains(RX_CONTROLE[a])].copy()
        ctrl["t_dec"] = decisao_de(ctrl["data_sp"], s["data"])
        grupos["controle_wasde_conab"] = ctrl
        # calendário estimado: por mês, o dia com mais manchetes do relatório (≥2), WASDE e CONAB em separado
        for nome_c, rx in (("controle_wasde_mensal", RX_WASDE), ("controle_conab_mensal", RX_CONAB)):
            m = todas[todas["titulo"].fillna("").str.contains(rx)].copy()
            m["mes"] = m["data_sp"].str[:7]
            m = m[m["data_sp"].str[8:10].astype(int).between(7, 15)]  # janela usual de divulgação mensal
            cnt = m.groupby(["mes", "data_sp"]).size().reset_index(name="n")
            cnt = cnt.sort_values(["mes", "n", "data_sp"], ascending=[True, False, True]).drop_duplicates("mes")
            ev = cnt[["data_sp"]].copy()
            ev["periodo"] = pd.to_datetime(ev["data_sp"]).dt.date.map(periodo)
            ev["t_dec"] = decisao_de(ev["data_sp"], s["data"])
            grupos[nome_c] = ev
        for nome, g in grupos.items():
            g = g[g["periodo"] == "treino"]
            dias = sorted(
                {idx[t] for t in g["t_dec"].dropna() if t in idx and pd.Timestamp(t) >= pd.Timestamp(TREINO[0])}
            )
            for h in HS:
                x = np.array([car(i, h) for i in dias])
                x = x[~np.isnan(x)]
                if len(x) >= 10:
                    tt, p = _nw(x, max(1, h))
                    out.append(
                        {
                            "ativo": a,
                            "tema": nome,
                            "h": h,
                            "car_medio": float(x.mean()),
                            "t": tt,
                            "p": p,
                            "n_dias": len(x),
                            "tipo": "preditivo",
                        }
                    )
            # contemporâneo (descritivo): AR do próprio dia D quando D é pregão
            dD = sorted(
                {
                    idx_t1[pd.Timestamp(d)]
                    for d in g["data_sp"]
                    if pd.Timestamp(d) in idx_t1 and pd.Timestamp(d) <= fim_tr
                }
            )
            x = ar[dD] if dD else np.array([])
            if len(x) >= 10:
                tt, p = _nw(x, 1)
                out.append(
                    {
                        "ativo": a,
                        "tema": nome,
                        "h": 0,
                        "car_medio": float(x.mean()),
                        "t": tt,
                        "p": p,
                        "n_dias": len(x),
                        "tipo": "contemporaneo",
                    }
                )
                if nome.startswith("controle"):  # volatilidade: |AR| nos dias de evento vs demais
                    from scipy.stats import mannwhitneyu

                    resto = np.setdiff1d(np.where(pd.to_datetime(dt1) <= fim_tr)[0], dD)
                    modelos[a].setdefault("controle_abs_ar", {})[nome] = {
                        "eventos": float(np.abs(x).mean()),
                        "demais": float(np.abs(ar[resto]).mean()),
                        "n_eventos": len(x),
                        "p_mannwhitney": float(
                            mannwhitneyu(np.abs(x), np.abs(ar[resto]), alternative="greater").pvalue
                        ),
                    }
    ef = pd.DataFrame(out)
    ef["q"] = multipletests(ef["p"], method="fdr_bh")[1]  # BH-FDR sobre todos os testes
    ef = ef[["ativo", "tema", "h", "car_medio", "t", "p", "q", "n_dias", "tipo"]]
    ef.to_sql("efeitos", c, if_exists="replace", index=False)
    # rótulos por tema (viés e horizonte), congelados
    tm = pd.read_sql("SELECT * FROM temas", c)
    rot = []
    for r in tm.itertuples():
        e = ef[(ef["ativo"] == r.ativo) & (ef["tema"] == f"tema_{r.tema}") & (ef["tipo"] == "preditivo")]
        sig = e[e["q"] < 0.10]
        e1 = e[e["h"] == 1]
        vies = "alta" if (len(e1) and e1["car_medio"].iloc[0] > 0) else "queda"
        if len(sig) == 0:
            hz = "nenhum"
        elif (sig["h"] == 1).any():
            hz = "curto"
        elif set(sig["h"]) == {20}:
            hz = "longo"
        else:
            hz = "medio"
        if len(sig):
            vies = "alta" if sig.sort_values("h")["car_medio"].iloc[0] > 0 else "queda"
        rot.append((vies, hz))
    tm["vies"] = [x[0] for x in rot]
    tm["horizonte"] = [x[1] for x in rot]
    tm.to_sql("temas", c, if_exists="replace", index=False)
    c.execute("INSERT OR REPLACE INTO meta_analise VALUES ('modelos_ar', ?)", (json.dumps(modelos),))
    c.commit()
    print(ef.sort_values("q").head(15).to_string())


# --------------------------------------------------------------------------- 5. contexto para o Time-LLM
def contexto():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2")
    ntok = lambda s: len(tok.encode(s))
    c = con()
    tn = pd.read_sql("SELECT * FROM tema_noticia", c)
    tm = pd.read_sql("SELECT * FROM temas", c)
    ef = pd.read_sql("SELECT * FROM efeitos WHERE tipo='preditivo'", c)
    modelos = json.loads(c.execute("SELECT valor FROM meta_analise WHERE chave='modelos_ar'").fetchone()[0])
    linhas = []
    for a in ATIVOS:
        s = pd.read_pickle(ART / f"serie_{a}.pkl")
        sd = modelos[a]["sd_ar_treino"]
        e1 = ef[(ef["ativo"] == a) & (ef["h"] == 1)].set_index("tema")["car_medio"]
        peso = {k: 1 + abs(e1.get(f"tema_{k}", 0.0)) / sd for k in range(K_TEMAS)}
        tma = tm[tm["ativo"] == a].set_index("tema")
        nome_tema = {k: "/".join(r.top_termos.split(", ")[:3]) for k, r in tma.iterrows()}
        sig = {k: f"{nome_tema[k]} ({r.vies}, {r.horizonte})" for k, r in tma.iterrows() if r.horizonte != "nenhum"}
        df = noticias_relevantes(c, a).merge(tn[tn["ativo"] == a][["url", "tema"]], on="url")
        df["t_dec"] = decisao_de(df["data_sp"], s["data"])
        df["score"] = df["score_emb"] * df["tema"].map(peso)
        grupos = {t: g for t, g in df.groupby("t_dec")}
        pregoes = s[(s["data"].dt.date >= TREINO[0]) & (s["data"].dt.date <= TESTE[1])]["data"]
        for t in pregoes:
            g = grupos.get(t)
            n = 0 if g is None else len(g)
            for variante in ("news", "aleatorio"):
                if n == 0:
                    texto = "Sem notícias relevantes desde o último pregão."
                else:
                    if variante == "news":
                        sel = g.sort_values(["score", "publicado_em_sp"], ascending=[False, True]).head(5)
                    else:
                        sel = g.sample(n=min(5, n), random_state=int(t.strftime("%Y%m%d")))
                    ts = [sig[k] for k in dict.fromkeys(sel["tema"]) if k in sig]
                    cab = (
                        f"Notícias desde o último pregão ({n} relevantes; temas com viés histórico: "
                        f"{'; '.join(ts) if ts else 'nenhum'}):"
                    )
                    texto = _montar(cab, sel["titulo"].tolist(), ntok, limite=150)
                linhas.append(
                    {
                        "ativo": a,
                        "data_pregao": t.strftime("%Y-%m-%d"),
                        "variante": variante,
                        "texto": texto,
                        "n_disponiveis": n,
                        "n_tokens_gpt2": ntok(texto),
                    }
                )
        print(a, "contexto:", len(pregoes), "pregões")
    pd.DataFrame(linhas).to_sql("contexto_noticias", c, if_exists="replace", index=False)
    c.commit()


def _montar(cab: str, manchetes: list[str], ntok, limite: int) -> str:
    """Cabeçalho + '- manchete' por linha, até ~limite tokens GPT-2 (trunca manchetes por palavras)."""
    if ntok(cab) > limite * 0.6:  # cabeçalho longo demais (muitos temas): corta a lista de temas
        while ntok(cab) > limite * 0.6 and ";" in cab:
            cab = cab.rsplit(";", 1)[0] + "):"
    linhas = [cab]
    for i, m in enumerate(manchetes):
        resto = limite - ntok("\n".join(linhas))
        cota = resto // (len(manchetes) - i)
        palavras = m.split()
        lin = "- " + m
        while ntok("\n" + lin) > cota and len(palavras) > 3:
            palavras = palavras[:-1]
            lin = "- " + " ".join(palavras) + "…"
        if ntok("\n" + lin) > cota:
            break
        linhas.append(lin)
    return "\n".join(linhas)


ETAPAS = {"limpar": limpar, "relevancia": relevancia, "temas": temas, "efeitos": efeitos, "contexto": contexto}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etapas", nargs="*", metavar="etapa", help=f"{' '.join(ETAPAS)} (padrão: todas, em ordem)")
    etapas = ap.parse_args().etapas or list(ETAPAS)
    if fora := set(etapas) - set(ETAPAS):
        ap.error(f"etapa desconhecida: {', '.join(sorted(fora))}")
    ART.mkdir(parents=True, exist_ok=True)
    for e in etapas:
        print(f"== {e}", flush=True)
        ETAPAS[e]()
