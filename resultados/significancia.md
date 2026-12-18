# Significância e poder no teste

Gerado por `python -m cos838.analysis.significance`. T = GPT-2 na variante escolhida, resultado diário médio das 3 sementes; L = Qwen3-8B, P anonimizado. Bootstrap em blocos de 10 pregões, 10000 reamostragens, calendário comum de 457 pregões. EMD = efeito mínimo detectável (poder 80%, α = 5%).

## Diferença de % do teto contra o B0 regra

| ativo       | comparação   |   Δ % teto | IC 95%        |   EMD Δ (80%) |
|:------------|:-------------|-----------:|:--------------|--------------:|
| milho       | T − B0       |      -2.25 | -18.1 a +12.2 |         21.45 |
| milho       | L − B0       |       5.54 | -3.1 a +14.3  |         12.33 |
| boi         | T − B0       |      -5.68 | -17.6 a +5.9  |         16.92 |
| boi         | L − B0       |     -10.31 | -20.6 a +0.3  |         14.93 |
| cafe        | T − B0       |     -10.28 | -23.3 a +2.5  |         18.49 |
| cafe        | L − B0       |      -0.14 | -8.8 a +8.5   |         12.47 |
| soja        | T − B0       |       2.08 | -13.1 a +16.7 |         21.38 |
| soja        | L − B0       |      -2.18 | -19.0 a +15.3 |         24.58 |
| média dos 4 | T − B0       |      -4.03 | -10.3 a +2.1  |          8.85 |
| média dos 4 | L − B0       |      -1.77 | -8.0 a +4.5   |          8.93 |

## McNemar contra o B0 regra (p)

| ativo   |   McNemar T × B0 (mediana das sementes) |   McNemar L × B0 |
|:--------|----------------------------------------:|-----------------:|
| milho   |                                    0.93 |             0.44 |
| boi     |                                    0.94 |             0.15 |
| cafe    |                                    0.77 |             1.00 |
| soja    |                                    0.78 |             1.00 |

## Poder no acerto

| ativo    |   pregões operados (B0) |   EMD no acerto (pontos) |
|:---------|------------------------:|-------------------------:|
| milho    |                     456 |                     6.56 |
| boi      |                     455 |                     6.57 |
| cafe     |                     457 |                     6.55 |
| soja     |                     457 |                     6.55 |
| 4 juntos |                    1825 |                     3.28 |

## Sensibilidade do IC da média dos 4 ativos ao tamanho do bloco

|   bloco (pregões) | IC 95% T − B0   | IC 95% L − B0   |
|------------------:|:----------------|:----------------|
|                 1 | -10.4 a +2.6    | -8.2 a +4.7     |
|                 5 | -10.4 a +2.2    | -8.1 a +4.4     |
|                10 | -10.3 a +2.1    | -8.0 a +4.5     |
|                20 | -10.3 a +2.2    | -8.6 a +5.1     |

## Autocorrelação das diferenças diárias de resultado

| comparação   | ativo   |   maior autocorrelação em módulo (defasagens 1 a 10) |
|:-------------|:--------|-----------------------------------------------------:|
| T − B0       | milho   |                                                 0.11 |
| T − B0       | boi     |                                                 0.08 |
| T − B0       | cafe    |                                                 0.12 |
| T − B0       | soja    |                                                 0.08 |
| L − B0       | milho   |                                                 0.09 |
| L − B0       | boi     |                                                 0.09 |
| L − B0       | cafe    |                                                 0.17 |
| L − B0       | soja    |                                                 0.10 |
