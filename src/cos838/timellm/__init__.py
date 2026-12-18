"""Braço T (Time-LLM): uma LLM congelada reprogramada para prever o retorno do próximo pregão.

Lê os 60 últimos retornos e um prompt de texto (Jin et al., ICLR 2024). O backbone (GPT-2 ou Qwen) fica
congelado; só as camadas de entrada e saída são treinadas.

Módulos
    model      o Time-LLM, adaptado do código original (Apache-2.0; as mudanças estão no cabeçalho)
    samples    janelas de retornos, alvo, o prompt de cada variante e a tokenização
    train      treina uma (ativo, backbone, variante, semente); grava previsões de treino e validação
    choose     escolhe, só na validação, o limiar k e a variante, e grava a escolha
    evaluate   avalia o teste uma única vez, com a escolha gravada

Fluxo (a ordem é o protocolo)
    train      treino 2018–2022, parada antecipada pela validação; o teste sai antes dos prompts. Grava
               inferencias, perdas, custos e resultados/checkpoints/<ativo>_<backbone>_<variante>_seed<s>.pt
    choose     por variante, o k da grade com maior % do teto médio nas sementes 0, 1 e 2; entre as
               variantes do grupo, a de maior % do teto. A escolha gravada é definitiva
    evaluate   carrega os checkpoints e prevê o teste pregão a pregão; recusa rodar duas vezes

Uso
    uv run python -m cos838.timellm.train    --ativos milho boi --backbones gpt2 --variantes original contexto
    uv run python -m cos838.timellm.choose   --ativos milho boi --backbones gpt2
    uv run python -m cos838.timellm.evaluate --ativos milho boi --backbones gpt2
    Com manchetes: --variantes news placebo no train e --grupo noticias no choose e no evaluate.

Variantes, grupos e backbones
    - samples.VARIANTES: original (o prompt do Time-LLM), contexto (mais contexto externo, dias até o
      vencimento e mês), news (mais manchetes relevantes) e placebo (mais manchetes sorteadas).
    - choose.GRUPOS: a escolha compara só as variantes do mesmo grupo.
    - train.BACKBONES: GPT-2, Qwen2.5-0.5B, Qwen2.5-1.5B e Qwen3-1.7B. Qualquer modelo causal do Hugging Face
      serve.

Reprodutibilidade e custo
    Algoritmos determinísticos do PyTorch e ordem de inicialização fixa: a mesma semente reproduz as mesmas
    perdas e previsões (verificado contra o banco do artigo). Uma semente de GPT-2 treina em 3 a 4 minutos
    numa RTX 4060 Ti (8 GB); uma de Qwen3-1.7B, em cerca de 30.
"""
