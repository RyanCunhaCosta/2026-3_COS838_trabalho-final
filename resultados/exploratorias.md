# Análises exploratórias (validação)

Gerado por `python -m cos838.analysis.exploratory`. Grade de k: [0.0, 0.05, 0.1, 0.2, 0.3].

## 1. Triagem de backbones (validação, semente 0, melhor k)

| backbone     |   média das 4 células |   pior célula |
|:-------------|----------------------:|--------------:|
| gpt2         |                  14.1 |          11.5 |
| qwen2.5-0.5b |                  10.0 |           5.5 |
| qwen2.5-1.5b |                   9.7 |           6.0 |
| qwen3-1.7b   |                  14.4 |          11.7 |

## 2. Time-LLM GPT-2 com 10 sementes (validação, k escolhido com 3)

| ativo   | variante   | k escolhido (3 sementes)   |   média 10 sementes |   dp |   mín. |   máx. |   B0 regra | variante escolhida com 10 sementes   |
|:--------|:-----------|:---------------------------|--------------------:|-----:|-------:|-------:|-----------:|:-------------------------------------|
| milho   | contexto   | k=0.05                     |                11.6 |  2.5 |    8.7 |   15.4 |        6.2 | contexto                             |
| milho   | original   | k=0.1                      |                10.4 |  3.8 |    5.7 |   18.1 |        6.2 | contexto                             |
| boi     | contexto   | k=0.05                     |                 9.9 |  3.0 |    5.6 |   16.8 |        8.3 | original                             |
| boi     | original   | k=0.05                     |                10.8 |  4.3 |    2.3 |   17.5 |        8.3 | original                             |

## 3. L: formatos de resposta (validação)

| ativo   | formato   |   cobertura nomeado |   cobertura anonimizado |   mesmo lado (%) |
|:--------|:----------|--------------------:|------------------------:|-----------------:|
| milho   | livre     |                 1.0 |                     0.0 |             99.0 |
| milho   | forcado   |               100.0 |                   100.0 |             43.1 |
| milho   | prob      |               100.0 |                   100.0 |             81.6 |
| boi     | livre     |                 0.0 |                     0.0 |            100.0 |
| boi     | forcado   |               100.0 |                   100.0 |             72.4 |
| boi     | prob      |               100.0 |                   100.0 |             77.9 |

## 4. L: raciocínio contra resposta direta (amostra de 100 pregões)

| ativo   |   pregões |   acerto think |   acerto direta |   latência think (s) |   latência direta (s) |   custo relativo |
|:--------|----------:|---------------:|----------------:|---------------------:|----------------------:|-----------------:|
| milho   |       100 |           45.2 |            49.0 |                115.2 |                   0.4 |            316.3 |
| boi     |       100 |           50.0 |            54.0 |                145.8 |                   0.4 |            395.3 |

## 5. L contra a regra Φ(μ/σ) (validação)

| ativo   | modo     |   pregões |   mesmo lado que Φ(μ/σ) (%) |
|:--------|:---------|----------:|----------------------------:|
| milho   | think    |       100 |                        86.0 |
| milho   | no_think |       499 |                        62.7 |
| boi     | think    |       100 |                        97.0 |
| boi     | no_think |       497 |                        67.8 |

## 6. L com manchetes e placebo (validação, formato prob)

| ativo   | variante           |   % teto |
|:--------|:-------------------|---------:|
| milho   | nomeado            |      0.4 |
| milho   | nomeado_news       |      2.7 |
| milho   | nomeado_placebo    |      9.7 |
| milho   | anonimizado        |      6.8 |
| milho   | anonimizado_semctx |      6.2 |
| boi     | nomeado            |     16.5 |
| boi     | nomeado_news       |     14.4 |
| boi     | nomeado_placebo    |      8.7 |
| boi     | anonimizado        |     14.6 |
| boi     | anonimizado_semctx |     15.8 |

## 7. Sonda de memória do L

| ativo   |   datas |   erro médio da LLM (%) |   erro de repetir o ajuste de 2022 (%) |
|:--------|--------:|------------------------:|---------------------------------------:|
| milho   |      20 |                    72.8 |                                   37.4 |
| boi     |      20 |                    18.0 |                                   16.1 |

## 8. Acerto das compras e das vendas no boi (validação)

| estratégia (boi, 3 sementes somadas)   |   acerto das compras |   acerto das vendas |
|:---------------------------------------|---------------------:|--------------------:|
| T-contexto                             |                 57.6 |                53.8 |
| T-news                                 |                 58.1 |                53.1 |
| T-placebo                              |                 57.3 |                54.8 |

## 9. Custos (RTX 4060 Ti; L via Ollama)

| modelo                |   treino por semente (min) |   inferência por pregão (ms) |
|:----------------------|---------------------------:|-----------------------------:|
| T gpt2 original       |                        3.6 |                         28.4 |
| T gpt2 contexto       |                        4.3 |                         28.2 |
| T qwen3-1.7b original |                       17.7 |                         75.1 |
| T qwen3-1.7b contexto |                       40.9 |                         75.6 |
| L Qwen3-8B no_think   |                      nan   |                        366.5 |
| L Qwen3-8B think      |                      nan   |                     130503.7 |
