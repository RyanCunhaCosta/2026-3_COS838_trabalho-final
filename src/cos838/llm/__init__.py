"""Braço L: uma LLM instruída, rodando localmente, lê os dados do pregão em texto e decide.

Usa o Qwen3-8B (Q4_K_M) pelo Ollama, com temperatura 0. Não há treino: o que se escolhe na validação é como
perguntar.

Módulos
    client    cliente mínimo do Ollama: modelo, opções fixas e respostas em JSON por schema
    prompts   as amostras (20 últimos retornos, contexto de t−1) e as mensagens de cada variante e formato
    decide    roda as chamadas, grava em resultados/llm_texto.sqlite e transforma respostas em lado

O que se compara na validação
    - Formatos (prompts.FORMATOS): livre (COMPRA, VENDA ou FORA), forcado (COMPRA ou VENDA) e prob
      (probabilidade de alta; lado = sinal de P − 0,5).
    - Variantes (prompts.VARIANTES): nomeado (ativo, ticker, datas e preços); anonimizado (sem identidade,
      para limitar o uso de memória do pré-treino); anonimizado_semctx (sem contexto); nomeado_news e
      nomeado_placebo (nomeado com manchetes).
    - Modo: no_think (resposta direta) ou think (com raciocínio, numa amostra de 100 pregões).
    A configuração levada ao teste é decide.ESCOLHIDA (anonimizado, prob, no_think). Com --periodo teste, o
    decide só aceita essa configuração.

Uso
    ollama pull qwen3:8b
    uv run python -m cos838.llm.decide decisao --ativo milho --variante anonimizado --formato prob
    uv run python -m cos838.llm.decide decisao --ativo milho --modo think --amostra 100   # padrão: anonimizado, prob
    uv run python -m cos838.llm.decide decisao --ativo milho --periodo teste
    uv run python -m cos838.llm.decide memoria --ativo milho    # sonda: a LLM lembra os preços de 2023–2024?

    Retomável: datas já respondidas são puladas. Sem raciocínio, menos de 1 segundo por pregão numa RTX
    4060 Ti; com raciocínio, cerca de 2 minutos.

Banco llm_texto.sqlite
    experimentos   id <ativo>/<tarefa>/<variante>/<formato>/<modo> e a configuração (modelo, digest,
                   versão do Ollama, opções)
    chamadas       uma linha por pregão: mensagens enviadas, resposta, raciocínio, valor lido, latência, tokens
    As mensagens e os raciocínios das variantes com manchetes foram apagados do banco publicado, porque contêm
    textos de terceiros; ficaram só as respostas.
"""
