"""Os números do artigo, lidos dos bancos de resultados.

Não treina e não chama modelos: roda em segundos, em CPU, e o mesmo banco sempre dá os mesmos números.

Módulos (saída; seção do artigo)
    common         decisões de cada estratégia num formato único (base dos demais)
    main_table     resultados/tabela_principal.md e artigo/figuras/val_teste.pdf; Tabela 1 e Figura 2
    significance   resultados/significancia.md: McNemar, bootstrap em blocos e poder; Significância e poder
    exploratory    resultados/exploratorias.md: triagem, 10 sementes, formatos, think, custos; QP1 a QP3
    horizons       resultados/horizontes.md: decisões a 1, 5 e 21 pregões; exploratório
    news           resultados/noticias.md: tom das manchetes e estudo de evento; QP3

Uso
    uv run python -m cos838.analysis.main_table
    uv run python -m cos838.analysis.significance
    uv run python -m cos838.analysis.exploratory
    uv run python -m cos838.analysis.horizons     # --llm completa no Ollama as datas que faltarem
    uv run python -m cos838.analysis.news         # precisa do banco de notícias

common
    Toda estratégia vira uma tabela com uma linha por (semente, pregão) e as colunas periodo, delta, teto e
    lado (+1, −1 ou 0):
        b0(ativo, variante)                        o B0 regra ou meta
        t(ativo, backbone, variante=None, k=None)  o Time-LLM nas sementes 0 a 2; por padrão, a variante e
                                                   o k escolhidos na validação
        llm(ativo, tarefa, variante, formato, modo) o L; por padrão, a configuração escolhida
        resumo(dec, periodo)                       métricas na média das sementes e a faixa do % do teto
    DO_ARTIGO e PRINCIPAIS fixam os ativos e a ordem das tabelas do artigo.

Só main_table e significance avaliam o teste. As outras análises usam treino e validação, ou dizem
explicitamente que leem o teste depois de ele ter sido avaliado.
"""
