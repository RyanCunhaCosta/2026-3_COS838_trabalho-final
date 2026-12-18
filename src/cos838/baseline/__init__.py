"""Braço B0: uma regra simples escolhida só no treino, mais um filtro de meta-labeling.

É o baseline tradicional e barato contra o qual os braços com LLM são medidos.

Módulos
    rules   as regras candidatas e a escolha da regra no treino
    meta    o filtro de meta-labeling (regressão logística em walk-forward)
    run     junta tudo e grava no banco (linha de comando)

Como funciona
    1. Candidatas (rules.candidatas): momento de 1 e de 5 pregões, sazonalidade mensal e o sinal das
       variáveis listadas em [b0].regras_contexto no .toml do ativo (ex.: Chicago em R$).
    2. Escolha (rules.escolher): a de maior acerto médio por ano no treino (2018 a 2022). A sazonalidade, a
       única com parâmetros, é avaliada em cada ano com médias dos outros anos (leave-one-year-out).
    3. Meta-labeling (meta.meta_walk_forward): a cada mês, uma regressão logística re-treinada só com pares já
       realizados estima a probabilidade de a regra acertar; o B0 meta opera quando ela passa de 0,5. As
       variáveis são as de [b0].feats no .toml.

Uso
    uv run python -m cos838.baseline.run [--ativos milho boi cafe soja]

    Roda em segundos, em CPU, e regrava <ativo>/B0/regra e <ativo>/B0/meta com a regra escolhida e o acerto
    de cada candidata. É determinístico: uma nova rodada reproduz as mesmas decisões.
"""
