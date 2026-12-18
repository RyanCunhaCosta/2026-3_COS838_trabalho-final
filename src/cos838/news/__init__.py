"""Manchetes agrícolas: coleta e texto de notícias de cada pregão (só milho e boi).

Constrói o texto que entra no prompt do T-news e do L com manchetes, e as análises de notícias sem modelo
(QP3 do artigo).

Módulos
    collect    coleta título, lead e datas de Notícias Agrícolas, Agrolink e Canal Rural
    pipeline   limpa, mede relevância, agrupa em temas, faz o estudo de evento e monta o texto por pregão

Fluxo (tudo em dados/noticias/noticias.sqlite)
    collect    noticias, vistos (retomável)
    pipeline   limpar      noticias_limpas        deduplicação; data civil em São Paulo
               relevancia  relevancia             léxico + similaridade de embeddings (e5-small)
               temas       temas, tema_noticia    20 temas por ativo (k-means no treino)
               efeitos     efeitos                estudo de evento, Newey-West, Benjamini-Hochberg
               contexto    contexto_noticias      5 manchetes relevantes (news) e 5 sorteadas (placebo)

Uso
    uv run python -m cos838.news.collect --fonte na     # também agrolink e canalrural; ~1 requisição/s
    uv run python -m cos838.news.pipeline [etapa ...]   # padrão: todas, em ordem
    COS838_NOTICIAS aponta para outra pasta, se o banco não estiver em dados/noticias/.

Pontos de atenção
    - Textos de terceiros: o banco de notícias não vai para o git. O coletor guarda só título, lead e datas
      e respeita o robots.txt.
    - Sem vazamento: notícia publicada no dia civil D só entra no primeiro pregão depois de D. Tudo o que é
      ajustado (protótipos, limiares, temas, efeitos) usa só o treino de 2018 a 2022.
    - Os sites mudam com o tempo: uma coleta nova não reproduz necessariamente o conjunto do artigo.
"""
