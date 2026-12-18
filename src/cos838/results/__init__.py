"""Banco de resultados e métricas: toda rodada grava fatos aqui, e todo número do artigo sai daqui.

Os braços não calculam métricas para reportar: gravam as previsões por pregão, e as análises recalculam tudo
com as mesmas funções.

Módulos
    store     banco SQLite do B0 e do Time-LLM (resultados/experimentos.sqlite)
    metrics   acerto, cobertura e % do teto de uma sequência de decisões; faixa morta do Time-LLM

Tabelas de experimentos.sqlite
    experimentos   id, configuração e a escolha feita antes do teste (regra do B0; k e variante do T)
    inferencias    uma linha por (experimento, semente, pregão): previsão, ΔF, volatilidade, lado
    perdas         MSE de treino e de validação por época do Time-LLM
    custos         tempo de GPU, memória e parâmetros por semente do Time-LLM

    Ids hierárquicos: <ativo>/B0/regra, <ativo>/B0/meta e <ativo>/T/<backbone>/<variante>. O braço L tem um
    banco próprio (resultados/llm_texto.sqlite, em cos838.llm.decide), porque guarda as mensagens e as
    respostas de cada chamada.

Garantias de protocolo
    - store.gravar_escolha não sobrescreve: uma escolha gravada é definitiva.
    - store.escolha falha se não houver escolha, e o teste do Time-LLM não abre sem ela.
    - store.apagar(con, eid, seed) é o único jeito de refazer uma rodada: os módulos pulam o que já existe.

Métricas
    resultado do pregão = lado × ΔF × tamanho do contrato;  teto = |ΔF| × tamanho do contrato
    % do teto           = Σ resultados / Σ tetos (métrica principal, comparável entre ativos)
    acerto              = fração dos pregões operados com lado igual ao sinal de ΔF (ΔF = 0 conta como erro)
    faixa_morta         o Time-LLM opera só quando |previsão| > k × volatilidade de 20 pregões

COS838_RESULTADOS aponta os bancos (e os checkpoints) para outra pasta; ver CONTRIBUTING.md.
"""
