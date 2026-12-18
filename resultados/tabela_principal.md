# Tabela 1: validação e teste por ativo

Gerado por `python -m cos838.analysis.main_table`. Cobertura, acerto e resultado em % do teto. T: média de 3 sementes; faixa = mín. a máx. do % do teto entre sementes no teste. L: temperatura 0, uma execução. ★ = variante escolhida na validação.

| ativo   | estratégia                      |   val. cob. | val. acerto   | val. % teto   |   teste cob. | teste acerto   | teste % teto   | faixa       |
|:--------|:--------------------------------|------------:|:--------------|:--------------|-------------:|:---------------|:---------------|:------------|
| milho   | B0 regra (momento_5)            |         100 | 52,9          | 6,2           |          100 | 52,4           | 1,0            |             |
| milho   | B0 meta                         |          54 | 55,6          | 5,5           |           61 | 47,3           | −6,7           |             |
| milho   | T GPT-2 contexto (k=0,05) ★     |          83 | 53,7          | 12,3          |           79 | 52,1           | −1,3           | −3,0 a 0,0  |
| milho   | T Qwen3-1.7B original (k=0,1) ★ |          68 | 53,9          | 11,2          |           63 | 49,9           | −3,4           | −6,1 a 0,6  |
| milho   | T-news GPT-2 (k=0,1)            |          69 | 55,5          | 11,4          |           59 | 52,1           | −0,1           | −3,9 a 3,2  |
| milho   | T-placebo GPT-2 (k=0)           |         100 | 52,3          | 12,5          |          100 | 50,3           | −4,3           | −11,0 a 0,4 |
| milho   | L Qwen3-8B P anonimizado ★      |         100 | 49,9          | 6,8           |          100 | 54,0           | 6,5            |             |
| boi     | B0 regra (momento_5)            |         100 | 53,1          | 8,3           |          100 | 53,8           | 10,0           |             |
| boi     | B0 meta                         |          63 | 51,8          | 7,0           |           70 | 56,6           | 9,6            |             |
| boi     | T GPT-2 contexto (k=0,05) ★     |          80 | 55,1          | 12,4          |           75 | 52,2           | 4,3            | 0,8 a 7,5   |
| boi     | T Qwen3-1.7B contexto (k=0,2) ★ |          57 | 56,2          | 11,9          |           51 | 50,2           | −1,4           | −4,8 a 1,5  |
| boi     | T-news GPT-2 (k=0)              |         100 | 54,6          | 13,6          |          100 | 53,4           | 8,6            | 6,4 a 12,3  |
| boi     | T-placebo GPT-2 (k=0,05)        |          84 | 55,3          | 13,6          |           84 | 53,2           | 7,3            | −1,3 a 13,0 |
| boi     | L Qwen3-8B P anonimizado ★      |         100 | 53,3          | 14,6          |          100 | 50,4           | −0,3           |             |
| cafe    | B0 regra (ice_brl)              |         100 | 49,1          | 6,4           |          100 | 52,7           | 11,3           |             |
| cafe    | T GPT-2 original (k=0) ★        |         100 | 52,8          | 9,8           |          100 | 51,8           | 1,1            | −3,4 a 6,3  |
| cafe    | L Qwen3-8B P anonimizado ★      |         100 | 49,7          | 11,6          |          100 | 53,0           | 11,2           |             |
| soja    | B0 regra (sazonal)              |         100 | 45,4          | −9,4          |          100 | 45,7           | −6,1           |             |
| soja    | T GPT-2 original (k=0,1) ★      |          67 | 50,0          | 5,9           |           61 | 48,4           | −4,0           | −7,9 a 1,5  |
| soja    | L Qwen3-8B P anonimizado ★      |         100 | 45,6          | −3,3          |          100 | 45,7           | −8,3           |             |
