# Como contribuir: novas variações de experimento

O [README](README.md) mostra como reproduzir o artigo. Este guia mostra como estender o trabalho: um ativo novo,
uma regra nova para o B0, outra variante de *prompt*, outro *backbone*, outra configuração do L ou uma análise
nova. As receitas abaixo indicam o arquivo e a função a mexer em cada caso.

## 1. As regras do protocolo

Elas valem para qualquer variação e são o que mantém a comparação justa:

1. **Treino de 2018 a 2022, validação de 2023 a 2024, teste de jan/2025 a out/2026.** Os períodos estão em
   `config.PERIODOS`, e 2018 só aquece as janelas.
2. **Toda escolha é feita sem olhar o teste.** O B0 escolhe a regra só no treino. O Time-LLM e o L escolhem
   variante, limiar k e formato só na validação.
3. **A escolha é gravada antes de o teste existir.** No Time-LLM, `timellm.choose` grava a escolha no banco e
   `timellm.evaluate` se recusa a rodar sem ela. No L, a escolha é a constante `ESCOLHIDA` em `llm/decide.py`, e
   `--periodo teste` só aceita essa configuração.
4. **O teste é avaliado uma vez.** `timellm.evaluate` se recusa a rodar se já houver previsões de teste. Se o teste
   decepcionar, a variação nova entra como uma linha nova, e a antiga não é apagada.
5. **Nada que só se sabe em t entra na decisão de t.** O contexto externo tem defasagem de um pregão
   (`data/features.py`, função `asof`), e uma notícia publicada no dia D só entra no primeiro pregão depois de D.
6. **Sementes fixas.** O Time-LLM usa as sementes 0, 1 e 2 com os algoritmos determinísticos do PyTorch, e o L
   roda com temperatura 0 e semente 0. O mesmo comando reproduz o mesmo número.

## 2. Como o código se organiza

```
ativos/<ativo>.toml ──► data/series.py (contrato mais líquido, Δ = F[t+1] − F[t], teto)
dados/brutos/       ──► data/features.py (retornos, volatilidade, contexto defasado)
                          │
            ┌─────────────┼──────────────────┐
       baseline/       timellm/             llm/
     rules → meta    train → choose      decide (validação → teste)
                     → evaluate
            └─────────────┼──────────────────┘
                          ▼  results/store.py
     resultados/experimentos.sqlite   resultados/llm_texto.sqlite
                          │
                          ▼
     analysis/common.py (decisões num formato único) ──► main_table, significance, exploratory…
```

- **Os braços só gravam, e as análises só leem.** Nenhum número do artigo é calculado durante o treino. As
  métricas saem sempre de `results/metrics.py` (`metricas`) sobre as decisões gravadas.
- **Cada experimento tem um id hierárquico.**
  - B0 e Time-LLM ficam em `experimentos.sqlite`, com ids `<ativo>/B0/regra`, `<ativo>/B0/meta` ou
    `<ativo>/T/<backbone>/<variante>`.
  - O L fica em `llm_texto.sqlite`, com ids `<ativo>/<tarefa>/<variante>/<formato>/<modo>`, por exemplo
    `milho/decisao/anonimizado/prob/no_think`.
- **Tudo é retomável.** Sementes e datas já gravadas são puladas. Para refazer, use `--refazer` no
  `timellm.train` ou `store.apagar(con, eid, seed)` (`results/store.py`).

## 3. Trabalhar sem mexer nos resultados do artigo

Copie os bancos para outra pasta e aponte o código para ela:

```powershell
Copy-Item -Recurse resultados ..\resultados-variacao
$env:COS838_RESULTADOS = "..\resultados-variacao"
```

A partir daí, todos os comandos (braços e análises) leem e gravam nessa pasta. A cópia já traz o B0, o T e o L
do artigo, então a variação nova é comparada com eles nas mesmas condições. Os pesos do Time-LLM vão para
`resultados/checkpoints/` (dentro da pasta de resultados escolhida) com o nome do experimento, por exemplo `boi_gpt2_contexto_seed0.pt`. Uma variante com nome novo
não sobrescreve nada.

## 4. Receitas

### Um ativo novo

1. **Crie `ativos/<ativo>.toml`** copiando um existente. O `cafe.toml` é o mais simples. O que cada campo faz:
   - `b3_produto`: o código da B3 (ex.: `CCM`). É o que o `data.download` procura no boletim diário.
   - `tamanho_contrato`: entra no teto e, por isso, no % do teto.
   - `dia_vencimento`: o dia do mês ou `"ultimo_util"`. Só afeta a variável "dias até o vencimento".
   - `descricao_llm`: a frase em inglês que nomeia o ativo nos *prompts*.
   - `[[contexto]]`: as variáveis externas, com defasagem de um pregão. Os tipos são `yahoo_brl` (série do
     Yahoo convertida para reais), `ptax` e `chuva7` (os polos estão em `POLOS`, em `data/download.py`). O `rotulo` é o texto
     que aparece nos *prompts*.
   - `[b0]`: as variáveis do *meta-labeling* (`feats`) e as regras de contexto candidatas (`regras_contexto`).

   O ativo entra em `config.ATIVOS` sozinho, porque a lista é a pasta `ativos/`.
2. **Baixe os dados.** O primeiro comando baixa todos os pregões desde 2018 e leva horas na primeira vez,
   mas é retomável.

   ```
   uv run python -m cos838.data.download b3 --ativos <ativo>
   uv run python -m cos838.data.download externos
   ```
3. **Rode os braços na ordem do protocolo.**

   ```
   uv run python -m cos838.baseline.run --ativos <ativo>
   uv run python -m cos838.timellm.train  --ativos <ativo>
   uv run python -m cos838.timellm.choose --ativos <ativo>
   uv run python -m cos838.timellm.evaluate   --ativos <ativo>
   uv run python -m cos838.llm.decide decisao --ativo <ativo> --variante anonimizado --formato prob
   uv run python -m cos838.llm.decide decisao --ativo <ativo> --periodo teste
   ```
4. **Leia os números** com os carregadores de `analysis/common.py`:

   ```python
   from cos838.analysis import common as C
   for nome, dec in {"B0": C.b0("arroz"), "T": C.t("arroz", "gpt2"), "L": C.llm("arroz")}.items():
       print(nome, C.resumo(dec, "validacao")["pct_teto"], C.resumo(dec, "teste")["pct_teto"])
   ```

   A Tabela 1 e a figura (`analysis/main_table.py`) reproduzem o artigo e usam a lista fixa `DO_ARTIGO` de `analysis/common.py`.
   Para o ativo novo aparecer nelas, inclua-o nessa lista.

**Faça as escolhas antes de ver os dados**, como foi feito com o café e a soja. Isso vale para o contrato, as
variáveis de contexto e as regras do B0.

### Uma regra nova para o B0

- **Se a regra for o sinal de uma variável de contexto**, basta acrescentá-la a `regras_contexto` no
  `.toml`.
- **Se for outra coisa**, acrescente-a ao dicionário de `candidatas`, em `baseline/rules.py`. Ela recebe a série com as
  variáveis (`data/features.py`) e devolve o lado (+1, −1 ou 0) em cada pregão. Se a regra tiver parâmetros
  ajustados nos dados, devolva também a versão *leave-one-year-out*, como faz a sazonalidade: no ano y, os
  parâmetros vêm dos outros anos do treino.

A regra nova concorre com as outras na escolha pelo acerto médio anual no treino. Rode
`python -m cos838.baseline.run`, que é rápido e grava de novo `<ativo>/B0/regra` e `<ativo>/B0/meta`, e confira a regra
escolhida com `store.escolha(con, "<ativo>/B0/regra")`. Isso muda o *baseline* de todas as comparações, então
use uma pasta de resultados separada (seção 3).

### Uma variante nova de prompt no Time-LLM

1. Acrescente o nome a `VARIANTES` em `timellm/samples.py`.
2. Monte o texto em `prompts`, no mesmo arquivo. Hoje, `contexto = variante != "original"` decide se o contexto entra,
   e `news` e `placebo` acrescentam as manchetes. Uma variante nova costuma ser um ramo a mais nessa função ou
   um argumento a mais em `prompt`. Use só o que se sabe em t−1.
3. Em `timellm/choose.py`, crie um grupo em `GRUPOS` com as variantes que competem entre si, por exemplo
   `"curto": ["contexto", "contexto_curto"]`. A escolha compara só as variantes do mesmo grupo.
4. Rode:

   ```
   uv run python -m cos838.timellm.train  --ativos milho boi --variantes contexto_curto
   uv run python -m cos838.timellm.choose --ativos milho boi --grupo curto
   uv run python -m cos838.timellm.evaluate   --ativos milho boi --grupo curto
   ```

   O `choose` se recusa a gravar por cima de uma escolha existente. Se uma variante do grupo novo já tiver
   escolha de outro grupo (aqui, `contexto`), escolha numa pasta de resultados separada.

O `train` verifica se o *prompt* mais os *patches* cabem no limite de posições do *backbone*. Um *prompt*
muito longo dá erro logo no início, e não um corte silencioso.

### Outro backbone

Acrescente-o a `BACKBONES` em `timellm/train.py`, com o nome curto e o id do Hugging Face, por exemplo
`"llama3.2-1b": "meta-llama/Llama-3.2-1B"`. O modelo lê a dimensão de `config.hidden_size` e os *embeddings*
de `get_input_embeddings()`, então qualquer modelo causal do `transformers` serve sem outra mudança. Os que
não são GPT-2 carregam em bf16. Antes de treinar as 3 sementes, rode uma (`--seeds 0`) para ver o tempo e a
memória: os custos ficam na tabela `custos`.

### Outra configuração do L

- **Variante das entradas:** acrescente-a a `VARIANTES` em `llm/prompts.py` e trate-a na
  função `prompt`. Hoje o nome é lido por prefixo e sufixo: `anonimizado*` esconde nome e datas, `*_semctx`
  tira o contexto e `*_news` ou `*_placebo` põe as manchetes.
- **Formato de resposta:** acrescente-o a `FORMATOS`, `SCHEMAS`, `SISTEMA` e `PEDIDO` (no mesmo arquivo) e
  diga como ler o valor em `ler_valor` e como virar lado em `lados`, ambos em `llm/decide.py`.
- **Rodar na validação:**

  ```
  uv run python -m cos838.llm.decide decisao --ativo milho --variante <variante> --formato <formato>
  ```

  Use `--amostra 100` para uma amostra estratificada por mês, como foi feito com o modo `think`.
- **Mandar a configuração nova para o teste:** é uma decisão de protocolo. Mude `ESCOLHIDA` antes de rodar
  `--periodo teste` e registre por quê.
- **Outro modelo:** troque `MODELO` em `llm/client.py` e use uma pasta de resultados separada. O id do
  experimento não leva o nome do modelo, mas o `config_json` de cada experimento guarda o modelo, o *digest*
  e a versão do Ollama.

### Uma análise nova

Crie um módulo em `src/cos838/analysis/` que leia as decisões com `b0`, `t` e `llm` de `common.py`, calcule
com `metricas` (`results/metrics.py`) ou `resumo` (`common.py`) e grave um `.md` em `resultados/`. Use
`exploratory.py` como modelo. Uma análise não deve treinar nem chamar modelos. Se precisar de uma rodada nova, ela entra no braço
correspondente e grava no banco. Se a análise olha o teste para decidir alguma coisa, diga isso no texto: ela é
exploratória.

## 5. Convenções de código

- **Nomes:** pastas e arquivos de código em inglês, organizados por domínio (`data`, `news`, `results`,
  `baseline`, `timellm`, `llm`, `analysis`). Funções, variáveis, docstrings e saídas ficam em português, e os
  *prompts* ficam em inglês.
- **Docstring por domínio:** o `__init__.py` de cada pasta de `src/cos838/` explica o propósito, os módulos e o
  uso do domínio. Atualize-o quando mudar um módulo da pasta.
- **Docstring de módulo:** todo módulo executável abre com uma que diz o que ele faz e, em `Uso:`, como
  rodá-lo. O `--help` mostra esse texto.
- **Configurações:** o que muda de um ativo para outro vai no `.toml`. O que é uma escolha do protocolo vira
  uma constante com nome no topo do módulo (`GRADE_K`, `SEEDS`, `W`, `HP`).
- **Estilo:** `uvx ruff format src` e `uvx ruff check src` sem erros (configuração no `pyproject.toml`; linhas de até
  120 caracteres).
- **Versões:** o `uv.lock` fixa as versões. Atualize-o (`uv lock --upgrade`) só se for refazer tudo, e confira
  de novo a reprodução do B0 e de uma semente do T.

Antes de fechar uma variação, confira:

- [ ] a escolha foi feita sem olhar o teste e ficou gravada antes de ele rodar;
- [ ] os resultados do artigo continuam iguais, ou a variação rodou numa pasta de resultados separada;
- [ ] `python -m cos838.analysis.main_table` ainda reproduz a Tabela 1;
- [ ] a docstring do domínio (e, se for o caso, o README principal) explica o comando novo.
