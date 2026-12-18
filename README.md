# Quando a LLM supera os métodos tradicionais? Previsão diária em futuros agrícolas da B3

Código, dados e resultados do trabalho final de COS838 (PESC/COPPE/UFRJ, 2026). O artigo está em
[`artigo/main.pdf`](artigo/main.pdf).

A cada pregão, uma estratégia decide comprar, vender ou ficar fora do contrato futuro mais líquido de milho,
boi gordo, café arábica ou soja na B3. A posição é zerada no pregão seguinte. Comparamos três braços:

| braço | o que é | onde |
|:--|:--|:--|
| **B0** | regra simples (momento, sazonalidade ou o mercado externo em R$) escolhida no treino, mais um filtro de *meta-labeling* | `cos838.baseline.run` |
| **T** | Time-LLM (GPT-2 ou Qwen3-1.7B congelado), com ou sem contexto de mercado e manchetes no *prompt* | `cos838.timellm` |
| **L** | Qwen3-8B local (Ollama), que lê os 20 últimos retornos em texto e dá a probabilidade de alta | `cos838.llm` |

**Protocolo.** Treino de 2018 a 2022, validação de 2023 a 2024 e teste de jan/2025 a out/2026. Variantes,
limiares e formatos foram escolhidos só na validação. Cada escolha fica gravada no banco antes de o teste ser
montado, e o teste foi avaliado uma única vez. A métrica principal é o resultado em % do teto: o ganho de acertar
sempre, por contrato e sem custos.

## Estrutura

```
ativos/            um .toml por ativo: código B3, tamanho do contrato, variáveis de contexto, regras do B0
dados/brutos/      ajustes diários da B3 e séries externas (Yahoo, PTAX/BCB, chuva/Open-Meteo), em parquet
resultados/        experimentos.sqlite (B0 e T), llm_texto.sqlite (L), as tabelas .md geradas e
                   checkpoints/ (pesos do Time-LLM, fora do git)
src/cos838/
  config.py        caminhos, períodos e a lista de ativos (lida de ativos/)
  data/            baixa os dados brutos e monta a série e as variáveis de cada pregão
  news/            coleta as manchetes e monta o texto de notícias de cada pregão
  results/         banco de resultados e métricas (% do teto, acerto, faixa morta)
  baseline/        braço B0: regras, escolha no treino, meta-labeling
  timellm/         braço T: modelo, amostras, train → choose (validação) → evaluate (teste, uma vez)
  llm/             braço L: cliente do Ollama, prompts, decide (validação, teste, sonda de memória)
  analysis/        tabelas, figura e números do artigo, lidos dos bancos
artigo/            main.tex, referências e figura
```

Cada pasta de `src/cos838/` abre com a docstring do seu `__init__.py`, que explica o que o domínio faz, como
está organizado e como rodá-lo. Para lê-la no terminal: `uv run python -m pydoc cos838.timellm`.

## Instalação

Requer [uv](https://docs.astral.sh/uv/) e Python 3.12 ou mais recente. O `uv.lock` fixa as versões usadas no
trabalho.

```
uv sync
```

O PyTorch vem com CUDA 12.8. Só o treino do Time-LLM precisa de GPU (foi usada uma RTX 4060 Ti de 8 GB). O
braço L precisa do [Ollama](https://ollama.com) com `ollama pull qwen3:8b` (Q4_K_M; versão 0.40 no trabalho).

## Reproduzir o artigo a partir dos bancos (segundos, CPU)

| no artigo | comando | saída |
|:--|:--|:--|
| Tabela 1 e Figura 2 | `uv run python -m cos838.analysis.main_table` | `resultados/tabela_principal.md`, `artigo/figuras/val_teste.pdf` |
| Significância e poder | `uv run python -m cos838.analysis.significance` | `resultados/significancia.md` |
| QP1 a QP3, custos (validação) | `uv run python -m cos838.analysis.exploratory` | `resultados/exploratorias.md` |
| Outros horizontes (exploratório) | `uv run python -m cos838.analysis.horizons` | `resultados/horizontes.md` |
| QP3: tom das manchetes e estudo de evento | `uv run python -m cos838.analysis.news` (precisa das notícias) | `resultados/noticias.md` |

As saídas já geradas estão em `resultados/`.

## Refazer os experimentos

Cada etapa grava no banco e pode ser retomada. A ordem segue o protocolo.

```
uv run python -m cos838.data.download b3          # opcional: os dados brutos já estão no repositório
uv run python -m cos838.data.download externos

uv run python -m cos838.baseline.run                                                      # segundos

uv run python -m cos838.timellm.train --ativos milho boi cafe soja --backbones gpt2 --variantes original contexto
uv run python -m cos838.timellm.choose --ativos milho boi cafe soja --backbones gpt2
uv run python -m cos838.timellm.evaluate  --ativos milho boi cafe soja --backbones gpt2

uv run python -m cos838.llm.decide decisao --ativo milho --variante anonimizado --formato prob
uv run python -m cos838.llm.decide decisao --ativo milho --periodo teste
```

Tempos numa RTX 4060 Ti: cada semente do Time-LLM com GPT-2 treina em 3 a 4 minutos, e com o Qwen3-1.7B
em cerca de 30. O L responde em menos de 1 segundo por pregão (cerca de 2 minutos com raciocínio). O
`--help` de cada módulo lista as opções: backbones, variantes, sementes, grupo `noticias` e modo `think`.

Para refazer um braço do zero, apague os experimentos dele no banco (`cos838.results.store.apagar`). O `choose`
recusa sobrescrever uma escolha já gravada, e o `evaluate` recusa rodar se o teste já tiver previsões.

**Reprodutibilidade verificada.** Com este código e o `uv.lock`, foram refeitos o B0 (decisões idênticas nos
4 ativos), uma semente do Time-LLM (boi, GPT-2, contexto: perdas por época e previsões idênticas às gravadas)
e uma amostra de chamadas do L (mesmo *prompt* e mesma probabilidade). Os prompts gravados do L também se
reproduzem.

Para estender o trabalho (um ativo novo, outra variante de *prompt*, outro *backbone* ou outra configuração do
L), veja o [guia de contribuição](CONTRIBUTING.md).

## Notícias

As manchetes (Notícias Agrícolas, Agrolink e Canal Rural) **não estão no repositório**, por serem textos de
terceiros. Pelo mesmo motivo, os prompts com manchetes foram apagados de `llm_texto.sqlite`, que guarda só as
respostas. Para recriá-las:

```
uv run python -m cos838.news.collect --fonte na          # e agrolink, canalrural; ~1 requisição/s
uv run python -m cos838.news.pipeline
```

O coletor guarda só o título, o *lead* e as datas, respeita o `robots.txt` e grava em `dados/noticias/` (fora do
git). Para usar outra pasta, defina `COS838_NOTICIAS`. As páginas mudam com o tempo, então uma nova coleta
pode não reproduzir exatamente o conjunto usado no trabalho. Os braços T-news e T-placebo leem a tabela
`contexto_noticias` gerada por `selecionar`.
