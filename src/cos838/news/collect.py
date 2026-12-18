"""Coleta títulos e leads de notícias de milho e boi (Notícias Agrícolas, Agrolink e Canal Rural).

Uso (um processo por fonte; podem rodar em paralelo):
    uv run python -m cos838.news.collect --fonte na
    uv run python -m cos838.news.collect --fonte agrolink
    uv run python -m cos838.news.collect --fonte canalrural
Opções: --ini 2018-01-01 --fim 2026-10-31 --limite N (teste)

Guarda só título, lead e datas, nunca o texto completo, em dados/noticias/noticias.sqlite (fora do git:
são textos de terceiros). Faz no máximo 1 requisição por segundo por processo e respeita o robots.txt.
As páginas ficam em cache (gzip) em dados/noticias/cache/<fonte>/, e a tabela `vistos` registra cada URL
processada, então a coleta pode ser retomada.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import html as htmllib
import json
import logging
import re
import sqlite3
import sys
import time
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from urllib import robotparser
from urllib.parse import quote, urlsplit

import requests

from cos838.config import NOTICIAS

AQUI = NOTICIAS
UA = "Mozilla/5.0 (pesquisa academica COPPE/UFRJ)"
INTERVALO = 1.1  # s entre requisições (rede) no mesmo processo
CACHE_RAIZ = AQUI / "cache"

# termos: slug (sem acento) e título (com acento)
RX_SLUG = re.compile(
    r"(^|[-_/])(milho|safrinha|boi|bois|boiada\w*|arroba\w*|bovin\w*|frigorif\w*|abate\w*|pecuari\w*)(?=[-_./]|$)"
)
RX_TITULO = re.compile(
    r"\b(milho|safrinha|boi|bois|boiadas?|arrobas?|bovin\w*|frigor[ií]f\w*|abate\w*|pecu[aá]ri\w*)\b", re.IGNORECASE
)
RX_MILHO = re.compile(r"milho|safrinha", re.IGNORECASE)

log = logging.getLogger("coletor")


# --------------------------------------------------------------------------- infraestrutura
class Http:
    def __init__(self, fonte: str):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.ult = 0.0
        self.cache = CACHE_RAIZ / fonte
        self.cache.mkdir(parents=True, exist_ok=True)
        self.robots: dict[str, robotparser.RobotFileParser] = {}
        self.n_rede = 0

    def _espera(self):
        dt = time.monotonic() - self.ult
        if dt < INTERVALO:
            time.sleep(INTERVALO - dt)
        self.ult = time.monotonic()

    def permitido(self, url: str) -> bool:
        p = urlsplit(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self.robots:
            rp = robotparser.RobotFileParser()
            self._espera()
            try:
                r = self.s.get(base + "/robots.txt", timeout=30)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])
            self.robots[base] = rp
        return self.robots[base].can_fetch(UA, url)

    def _arq(self, url: str) -> Path:
        h = hashlib.sha1(url.encode()).hexdigest()
        return self.cache / h[:2] / f"{h}.gz"

    def get(self, url: str, usar_cache: bool = True) -> tuple[int, bytes, dict]:
        """Retorna (status, corpo, headers). Status 200 vem do cache quando existir."""
        arq = self._arq(url)
        if usar_cache and arq.exists():
            dados = json.loads(gzip.decompress(arq.read_bytes()))
            return 200, dados["corpo"].encode("utf-8"), dados.get("headers", {})
        if not self.permitido(url):
            log.warning("robots.txt proíbe %s", url)
            return -1, b"", {}
        espera = 30
        for tentativa in range(6):
            self._espera()
            self.n_rede += 1
            try:
                r = self.s.get(url, timeout=60)
            except requests.RequestException as e:
                log.warning("erro de rede (%s) em %s; tentativa %d", type(e).__name__, url, tentativa + 1)
                time.sleep(espera)
                espera *= 2
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                log.warning("HTTP %d em %s; aguardando %ds", r.status_code, url, espera)
                time.sleep(espera)
                espera *= 2
                continue
            hdr = {k: v for k, v in r.headers.items() if k.lower().startswith("x-wp-")}
            if r.status_code == 200 and usar_cache:
                arq.parent.mkdir(exist_ok=True)
                corpo = (
                    r.content.decode(r.encoding or "utf-8", "replace")
                    if r.encoding
                    else r.content.decode("utf-8", "replace")
                )
                arq.write_bytes(gzip.compress(json.dumps({"url": url, "corpo": corpo, "headers": hdr}).encode("utf-8")))
            return r.status_code, r.content, hdr
        return -2, b"", {}


def abrir_db(caminho: Path) -> sqlite3.Connection:
    con = sqlite3.connect(caminho, timeout=120)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA busy_timeout=120000")
    con.executescript("""
    CREATE TABLE IF NOT EXISTS noticias(
        url TEXT PRIMARY KEY, fonte TEXT, secao TEXT, titulo TEXT, lead TEXT,
        publicado_em_utc TEXT, publicado_em_raw TEXT, lastmod_sitemap TEXT, coletado_em TEXT,
        data_exibida TEXT);
    CREATE INDEX IF NOT EXISTS ix_noticias_fonte_pub ON noticias(fonte, publicado_em_utc);
    CREATE TABLE IF NOT EXISTS vistos(url TEXT PRIMARY KEY, fonte TEXT, status TEXT, em TEXT);
    """)
    return con


def agora() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def para_utc(s: str | None, tz_padrao: timezone | None = None) -> str | None:
    """ISO 8601 em vários formatos (-0300, -03:00, Z, .873Z) -> 'YYYY-MM-DDTHH:MM:SSZ'."""
    if not s:
        return None
    t = s.strip().replace("Z", "+00:00")
    t = re.sub(r"(\.\d{1,6})\d*", r"\1", t)
    t = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", t)
    try:
        d = datetime.fromisoformat(t)
    except ValueError:
        return None
    if d.tzinfo is None:
        if tz_padrao is None:
            return None
        d = d.replace(tzinfo=tz_padrao)
    return d.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def jsonld_artigo(txt: str) -> dict:
    for bloco in re.findall(r"<script[^>]*application/ld\+json[^>]*>(.*?)</script>", txt, re.DOTALL | re.IGNORECASE):
        try:
            j = json.loads(bloco.strip(), strict=False)
        except ValueError:
            continue
        pilha = [j]
        while pilha:
            x = pilha.pop()
            if isinstance(x, list):
                pilha.extend(x)
            elif isinstance(x, dict):
                tp = x.get("@type")
                tps = tp if isinstance(tp, list) else [tp]
                if any(t in ("NewsArticle", "Article", "BlogPosting", "ReportageNewsArticle") for t in tps):
                    return x
                if "@graph" in x:
                    pilha.append(x["@graph"])
    return {}


def meta(txt: str, nome: str) -> str | None:
    m = re.search(
        r'<meta[^>]+(?:name|property)=["\']' + re.escape(nome) + r'["\'][^>]*content=["\']([^"\']*)', txt, re.IGNORECASE
    ) or re.search(
        r'<meta[^>]+content=["\']([^"\']*)["\'][^>]*(?:name|property)=["\']' + re.escape(nome) + r'["\']',
        txt,
        re.IGNORECASE,
    )
    return htmllib.unescape(m.group(1)).strip() if m else None


def limpa(s: str | None) -> str | None:
    if s is None:
        return None
    s = htmllib.unescape(re.sub(r"<[^>]+>", " ", s))
    return re.sub(r"\s+", " ", s).strip() or None


def sitemap_locs(http: Http, url: str) -> list[tuple[str, str | None]]:
    st, corpo, _ = http.get(url, usar_cache=False)
    if st != 200:
        log.error("sitemap %s -> %s", url, st)
        return []
    if corpo[:2] == b"\x1f\x8b":
        corpo = gzip.decompress(corpo)
    t = corpo.decode("utf-8", "replace")
    out = []
    for bloco in re.findall(r"<(?:url|sitemap)>(.*?)</(?:url|sitemap)>", t, re.DOTALL):
        loc = re.search(r"<loc>(.*?)</loc>", bloco, re.DOTALL)
        lm = re.search(r"<lastmod>(.*?)</lastmod>", bloco, re.DOTALL)
        if loc:
            out.append((htmllib.unescape(loc.group(1).strip()), lm.group(1).strip() if lm else None))
    return out


class Coletor:
    fonte = ""
    ROTULO = ""

    def __init__(self, args):
        self.args = args
        self.ini, self.fim = args.ini, args.fim
        self.http = Http(self.fonte)
        self.con = abrir_db(args.db)
        self.vistos = {r[0] for r in self.con.execute("SELECT url FROM vistos WHERE fonte=?", (self.fonte,))}
        self.n_ok = self.n_fora = self.n_erro = 0
        self.t0 = time.time()

    def no_periodo(self, utc: str | None) -> bool:
        if not utc:
            return False
        d = date.fromisoformat(utc[:10])
        return self.ini <= d <= self.fim

    def salvar(self, url, secao, titulo, lead, pub_utc, pub_raw, lastmod, data_exibida=None):
        self.con.execute(
            "INSERT OR REPLACE INTO noticias VALUES (?,?,?,?,?,?,?,?,?,?)",
            (url, self.fonte, secao, titulo, lead, pub_utc, pub_raw, lastmod, agora(), data_exibida),
        )
        self.marcar(url, "ok")
        self.n_ok += 1

    def marcar(self, url, status):
        self.con.execute("INSERT OR REPLACE INTO vistos VALUES (?,?,?,?)", (url, self.fonte, status, agora()))
        self.con.commit()
        self.vistos.add(url)
        if status == "fora_periodo":
            self.n_fora += 1
        elif status not in ("ok", "tarefa_ok"):
            self.n_erro += 1

    def progresso(self, i, total, data_atual: str | None = None, unidade: str = "URLs", forcar: bool = False):
        """Linha de progresso a cada ~25 itens ou 1 min:
        2026-11-27 00:45:10 | NA | 1234/22000 URLs | 980 gravadas | data atual 2019-04 | ETA 05:30"""
        if data_atual:
            self.data_atual = data_atual[:7]
        agora_m = time.monotonic()
        if not (
            forcar or i == total or i - getattr(self, "_ult_i", 0) >= 25 or agora_m - getattr(self, "_ult_t", 0) >= 60
        ):
            return
        self._ult_i, self._ult_t = i, agora_m
        dt = time.time() - self.t0
        eta = "--:--"
        feito = i - getattr(self, "n_pulados", 0)  # itens pulados na retomada não contam no ritmo
        if feito > 0 and dt > 0:
            fim = datetime.now() + timedelta(seconds=(total - i) * dt / feito)
            eta = fim.strftime("%H:%M") if fim.date() == datetime.now().date() else fim.strftime("%d/%m %H:%M")
        log.info(
            "%s | %d/%d %s | %d gravadas | data atual %s | ETA %s | fora=%d erro=%d",
            self.ROTULO,
            i,
            total,
            unidade,
            self.n_ok,
            getattr(self, "data_atual", "-"),
            eta,
            self.n_fora,
            self.n_erro,
        )


# --------------------------------------------------------------------------- Notícias Agrícolas
class NA(Coletor):
    fonte = "noticias_agricolas"
    ROTULO = "NA"
    # âncoras ID -> data (datePublished), medidas na sondagem de 26/11/2026
    ANCORAS = [
        (199999, date(2017, 10, 3)),
        (220002, date(2018, 8, 24)),
        (260009, date(2020, 5, 25)),
        (300009, date(2021, 10, 14)),
        (350013, date(2023, 5, 23)),
        (399996, date(2025, 5, 8)),
        (432046, date(2026, 11, 26)),
    ]
    RX = re.compile(r"\.com\.br/(noticias|analises|artigos)/([a-z0-9\-]+)/(\d+)-([^/]+)\.html$")

    def id_para_data(self, i: int) -> date | None:
        a = self.ANCORAS
        if i <= a[0][0]:
            return a[0][1]
        for (x0, d0), (x1, d1) in zip(a, a[1:]):
            if x0 <= i <= x1:
                return date.fromordinal(int(d0.toordinal() + (i - x0) / (x1 - x0) * (d1.toordinal() - d0.toordinal())))
        return a[-1][1]

    def candidatos(self):
        idx = sitemap_locs(self.http, "https://www.noticiasagricolas.com.br/sitemap.xml")
        out = []
        for sm, _ in idx:
            for url, lm in sitemap_locs(self.http, sm):
                m = self.RX.search(url)
                if not m:
                    continue
                tipo, secao, i, slug = m.group(1), m.group(2), int(m.group(3)), m.group(4)
                d = self.id_para_data(i)
                # margem de 20 dias nas pontas (a data exata vem do JSON-LD)
                if not (self.ini - timedelta(days=20) <= d <= self.fim + timedelta(days=20)):
                    continue
                editoria = bool(re.search(r"milho|boi|pecuaria|bovin", secao))
                if editoria or RX_SLUG.search(slug):
                    out.append((i, url, f"{tipo}/{secao}", lm))
        out.sort()
        log.info("NA: %d candidatos no sitemap", len(out))
        return out

    def rodar(self):
        cand = [c for c in self.candidatos() if c[1] not in self.vistos]
        if self.args.limite:
            cand = cand[: self.args.limite]
        log.info("NA: %d a processar (após retomada)", len(cand))
        for k, (_, url, secao, lm) in enumerate(cand, 1):
            st, corpo, _ = self.http.get(url)
            if st != 200:
                self.marcar(url, f"http{st}")
            else:
                t = corpo.decode("utf-8", "replace")
                j = jsonld_artigo(t)
                raw = j.get("datePublished")
                utc = para_utc(raw)
                titulo = limpa(j.get("headline")) or meta(t, "og:title")
                lead = meta(t, "description") or meta(t, "og:description") or limpa(j.get("description"))
                if not utc:
                    self.marcar(url, "sem_data")
                elif not self.no_periodo(utc):
                    self.marcar(url, "fora_periodo")
                else:
                    self.salvar(url, secao, titulo, lead, utc, raw, lm)
                if utc:
                    self.data_atual = utc[:7]
            self.progresso(k, len(cand))


# --------------------------------------------------------------------------- Agrolink
class Agrolink(Coletor):
    fonte = "agrolink"
    ROTULO = "AGROLINK"
    RX = re.compile(r"agrolink\.com\.br/noticias/([^/]+)_(\d+)\.html$")
    RX_EXIB = re.compile(r"(\d{2}/\d{2}/\d{4})\s+(\d{2})h(\d{2})")

    def candidatos(self):
        idx = sitemap_locs(self.http, "https://www.agrolink.com.br/sitemap/noticias-indice.xml")
        out = []
        for sm, lm_sm in idx:
            # arquivos cujo lastmod (= último item) é anterior ao período não interessam
            if lm_sm and lm_sm[:10] < str(self.ini) and not sm.endswith("geral.xml"):
                continue
            for url, lm in sitemap_locs(self.http, sm):
                m = self.RX.search(url)
                if not m or not lm:
                    continue
                d = lm[:10]
                if not (str(self.ini - timedelta(days=2)) <= d <= str(self.fim + timedelta(days=2))):
                    continue
                if RX_SLUG.search(m.group(1)):
                    out.append((int(m.group(2)), url, lm))
        out = sorted(set(out))
        log.info("Agrolink: %d candidatos no sitemap", len(out))
        return out

    def extrair(self, url, lm, corpo):
        t = corpo.decode("utf-8", "replace")
        j = jsonld_artigo(t)
        raw = j.get("datePublished")
        m = self.RX_EXIB.search(t)
        exib = f"{m.group(1)} {m.group(2)}:{m.group(3)}" if m else None
        utc = para_utc(raw)
        if not utc and exib:  # horário exibido é de Brasília
            d = datetime.strptime(exib, "%d/%m/%Y %H:%M").replace(tzinfo=timezone(timedelta(hours=-3)))
            utc, raw = d.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), exib
        titulo = limpa(j.get("headline")) or meta(t, "og:title")
        lead = meta(t, "description") or meta(t, "og:description")
        return titulo, lead, utc, raw, exib

    def rodar(self):
        cand = [c for c in self.candidatos() if c[1] not in self.vistos]
        if self.args.checar_lastmod:
            passo = max(1, len(cand) // self.args.checar_lastmod)
            cand = cand[::passo][: self.args.checar_lastmod]
        elif self.args.limite:
            cand = cand[: self.args.limite]
        log.info("Agrolink: %d a processar (após retomada)", len(cand))
        for k, (_, url, lm) in enumerate(cand, 1):
            st, corpo, _ = self.http.get(url)
            if st != 200:
                self.marcar(url, f"http{st}")
            else:
                titulo, lead, utc, raw, exib = self.extrair(url, lm, corpo)
                if self.args.checar_lastmod:
                    print(f"{lm}\t{raw}\t{exib}\t{url}", flush=True)
                if not utc:
                    self.marcar(url, "sem_data")
                elif not self.no_periodo(utc):
                    self.marcar(url, "fora_periodo")
                else:
                    self.salvar(url, "noticias", titulo, lead, utc, raw, lm, exib)
            self.progresso(k, len(cand), lm)


# --------------------------------------------------------------------------- Canal Rural (wp-json)
class CanalRural(Coletor):
    fonte = "canal_rural"
    ROTULO = "CANALRURAL"
    TERMOS = ["milho", "safrinha", "boi", "arroba", "bovino", "frigorífico", "abate", "pecuária"]
    API = "https://www.canalrural.com.br/wp-json/wp/v2/posts"

    def meses(self):
        d = self.ini.replace(day=1)
        while d <= self.fim:
            prox = (d + timedelta(days=32)).replace(day=1)
            yield max(d, self.ini), min(prox - timedelta(days=1), self.fim)
            d = prox

    def rodar(self):
        meses = list(self.meses())
        if self.args.limite:
            meses = meses[: self.args.limite]
        tarefas = [(a, b, t) for a, b in meses for t in self.TERMOS]
        feitas = {
            r[0]
            for r in self.con.execute("SELECT url FROM vistos WHERE fonte=? AND url LIKE 'tarefa:%'", (self.fonte,))
        }
        log.info("Canal Rural: %d tarefas (mês × termo), %d já feitas", len(tarefas), len(feitas))
        for k, (a, b, termo) in enumerate(tarefas, 1):
            chave = f"tarefa:{a}:{termo}"
            if chave in feitas:
                self.n_pulados = getattr(self, "n_pulados", 0) + 1
                continue
            pag, total_pag, ok = 1, 1, True
            while pag <= total_pag:
                url = (
                    f"{self.API}?search={quote(termo)}&per_page=100&page={pag}&orderby=date&order=asc"
                    f"&after={a}T00:00:00&before={b + timedelta(days=1)}T00:00:00"
                    f"&_fields=id,date,date_gmt,link,title,excerpt"
                )
                st, corpo, hdr = self.http.get(url)
                if st != 200:
                    log.warning("Canal Rural %s -> %s", url, st)
                    ok = st == 400 and pag > 1  # página além do fim
                    break
                total_pag = int(hdr.get("X-WP-TotalPages") or hdr.get("x-wp-totalpages") or 1)
                for p in json.loads(corpo):
                    link = p.get("link")
                    titulo = limpa((p.get("title") or {}).get("rendered"))
                    if not link or link in self.vistos:
                        continue
                    if not titulo or not RX_TITULO.search(titulo):
                        continue  # a busca casa "milhões" etc.
                    utc = para_utc(p.get("date_gmt"), UTC)
                    path = urlsplit(link).path.strip("/").split("/")
                    secao = "/".join(path[:2]) if len(path) > 2 else path[0]
                    lead = limpa((p.get("excerpt") or {}).get("rendered"))
                    if self.no_periodo(utc):
                        self.salvar(link, secao, titulo, lead, utc, p.get("date"), None)
                pag += 1
            if ok:
                self.marcar(chave, "tarefa_ok")
            self.progresso(k, len(tarefas), str(a), unidade="tarefas (mês×termo)")


FONTES = {"na": NA, "agrolink": Agrolink, "canalrural": CanalRural}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonte", required=True, choices=FONTES)
    ap.add_argument("--ini", type=date.fromisoformat, default=date(2018, 1, 1))
    ap.add_argument("--fim", type=date.fromisoformat, default=date(2026, 10, 31))
    ap.add_argument("--db", type=Path, default=AQUI / "noticias.sqlite")
    ap.add_argument("--limite", type=int, default=0, help="teste: processa só N itens (meses no Canal Rural)")
    ap.add_argument(
        "--checar-lastmod", type=int, default=0, help="Agrolink: amostra N páginas e imprime lastmod × página"
    )
    ap.add_argument(
        "--logdir", type=Path, default=AQUI / "logs", help="diretório de log (testes: use outro, ex. logs-teste)"
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args.logdir.mkdir(parents=True, exist_ok=True)
    arq_log = args.logdir / f"{args.fonte}.log"
    # UTF-8 com BOM (para o Get-Content do Windows PowerShell 5.1 mostrar acentos).
    # Log só recebe append: o BOM é escrito apenas quando o arquivo é novo/vazio; nunca reescrevemos.
    if not arq_log.exists() or arq_log.stat().st_size == 0:
        with open(arq_log, "ab") as fh:
            fh.write(b"\xef\xbb\xbf")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.FileHandler(arq_log, mode="a", encoding="utf-8"), logging.StreamHandler(sys.stdout)],
    )
    abrir_db(args.db).close()  # cria noticias.sqlite com o schema logo no início
    log.info("início: fonte=%s período=%s..%s db=%s cache=%s", args.fonte, args.ini, args.fim, args.db, CACHE_RAIZ)
    c = FONTES[args.fonte](args)
    c.rodar()
    log.info(
        "fim: ok=%d fora=%d erro=%d req_rede=%d em %.0f min",
        c.n_ok,
        c.n_fora,
        c.n_erro,
        c.http.n_rede,
        (time.time() - c.t0) / 60,
    )


if __name__ == "__main__":
    main()
