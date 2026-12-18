# Horizontes de decisão (exploratório: treino e validação)

Gerado por `python -m cos838.analysis.horizons`. Uma decisão a cada h pregões, sem sobreposição.

| ativo   |   h | estratégia      | período   |   decisões |   acerto |   % teto |
|:--------|----:|:----------------|:----------|-----------:|---------:|---------:|
| milho   |   1 | B0 (momento_5)  | treino    |        992 |     51.5 |      8.5 |
| milho   |   1 | B0 (momento_5)  | validacao |        499 |     52.9 |      6.2 |
| milho   |   1 | momento_5       | treino    |        992 |     51.5 |      8.5 |
| milho   |   1 | momento_5       | validacao |        499 |     52.9 |      6.2 |
| milho   |   1 | sempre compra   | treino    |        992 |     51.8 |      7.6 |
| milho   |   1 | sempre compra   | validacao |        499 |     45.9 |     -9.2 |
| milho   |   1 | L               | validacao |        499 |     49.9 |      6.5 |
| milho   |   5 | B0 (momento_5)  | treino    |        197 |     55.8 |     22.7 |
| milho   |   5 | B0 (momento_5)  | validacao |        100 |     56.0 |     22.9 |
| milho   |   5 | momento_5       | treino    |        197 |     55.8 |     22.7 |
| milho   |   5 | momento_5       | validacao |        100 |     56.0 |     22.9 |
| milho   |   5 | sempre compra   | treino    |        197 |     54.8 |     16.3 |
| milho   |   5 | sempre compra   | validacao |        100 |     52.0 |    -18.8 |
| milho   |   5 | L               | treino    |        197 |     55.3 |     25.3 |
| milho   |   5 | L               | validacao |        100 |     59.0 |     25.2 |
| milho   |  21 | B0 (momento_20) | treino    |         42 |     50.0 |      4.3 |
| milho   |  21 | B0 (momento_20) | validacao |         22 |     68.2 |     38.2 |
| milho   |  21 | momento_5       | treino    |         42 |     47.6 |    -18.4 |
| milho   |  21 | momento_5       | validacao |         22 |     50.0 |      7.6 |
| milho   |  21 | sempre compra   | treino    |         42 |     54.8 |     23.5 |
| milho   |  21 | sempre compra   | validacao |         22 |     31.8 |    -37.2 |
| milho   |  21 | L               | validacao |         22 |     45.5 |      3.8 |
| boi     |   1 | B0 (momento_5)  | treino    |        987 |     53.2 |     11.3 |
| boi     |   1 | B0 (momento_5)  | validacao |        497 |     53.1 |      8.3 |
| boi     |   1 | momento_5       | treino    |        987 |     53.2 |     11.3 |
| boi     |   1 | momento_5       | validacao |        497 |     53.1 |      8.3 |
| boi     |   1 | sempre compra   | treino    |        987 |     50.1 |      3.6 |
| boi     |   1 | sempre compra   | validacao |        497 |     51.3 |      3.3 |
| boi     |   1 | L               | validacao |        497 |     53.3 |     14.4 |
| boi     |   5 | B0 (momento_20) | treino    |        189 |     57.7 |     15.1 |
| boi     |   5 | B0 (momento_20) | validacao |         98 |     55.7 |     19.1 |
| boi     |   5 | momento_5       | treino    |        189 |     56.9 |     19.9 |
| boi     |   5 | momento_5       | validacao |         98 |     61.2 |     28.5 |
| boi     |   5 | sempre compra   | treino    |        189 |     57.7 |      5.2 |
| boi     |   5 | sempre compra   | validacao |         98 |     54.1 |      8.0 |
| boi     |   5 | L               | treino    |        189 |     51.3 |      9.6 |
| boi     |   5 | L               | validacao |         98 |     62.2 |     29.9 |
| boi     |  21 | B0 (momento_20) | treino    |         32 |     68.8 |     70.0 |
| boi     |  21 | B0 (momento_20) | validacao |         16 |     43.8 |      3.7 |
| boi     |  21 | momento_5       | treino    |         32 |     67.7 |     71.0 |
| boi     |  21 | momento_5       | validacao |         16 |     62.5 |     31.9 |
| boi     |  21 | sempre compra   | treino    |         32 |     53.1 |     -3.3 |
| boi     |  21 | sempre compra   | validacao |         16 |     56.2 |     23.2 |
| boi     |  21 | L               | validacao |         16 |     62.5 |     61.5 |
