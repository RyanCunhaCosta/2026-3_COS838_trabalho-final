# Notícias sem modelo

Gerado por `python -m cos838.analysis.news`.

## Tom das manchetes contra a direção do pregão seguinte

| ativo   |   acerto treino (2018–2022) |   dias com tom, treino (2018–2022) |   acerto validação |   dias com tom, validação |
|:--------|----------------------------:|-----------------------------------:|-------------------:|--------------------------:|
| milho   |                      49.901 |                               1014 |             52.546 |                       432 |
| boi     |                      55.011 |                                938 |             54.717 |                       371 |

## Estudo de evento (treino; temas e controles WASDE/CONAB; q de Benjamini-Hochberg)

| ativo   | tipo          | grupo    |   testes |   menor_q |   q_abaixo_de_0_10 |
|:--------|:--------------|:---------|---------:|----------:|-------------------:|
| boi     | contemporaneo | controle |        3 |     0.991 |                  0 |
| boi     | contemporaneo | tema     |       20 |     0.604 |                  0 |
| boi     | preditivo     | controle |        9 |     0.655 |                  0 |
| boi     | preditivo     | tema     |       60 |     0.991 |                  0 |
| milho   | contemporaneo | controle |        3 |     0.991 |                  0 |
| milho   | contemporaneo | tema     |       20 |     0.991 |                  0 |
| milho   | preditivo     | controle |        9 |     0.991 |                  0 |
| milho   | preditivo     | tema     |       60 |     0.991 |                  0 |
| total   |               |          |      184 |     0.604 |                  0 |

## Sobreposição entre o placebo e o T-news (as sorteadas saem das mesmas notícias relevantes)

| ativo   | período   |   mediana de relevantes |   % pregões com ≤ 5 (placebo = T-news) |   % esperado de manchetes em comum |
|:--------|:----------|------------------------:|---------------------------------------:|-----------------------------------:|
| milho   | validacao |                    13.0 |                                    0.6 |                               39.3 |
| milho   | teste     |                    11.0 |                                    3.7 |                               49.4 |
| boi     | validacao |                     7.0 |                                   23.5 |                               73.8 |
| boi     | teste     |                     7.0 |                                   22.8 |                               71.2 |
