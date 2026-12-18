"""Dados de mercado: dos arquivos públicos até a tabela de pregões que todos os braços usam.

Cada linha é um pregão, com o contrato negociado, o alvo e as variáveis conhecidas na hora da decisão. B0,
Time-LLM e L leem exatamente as mesmas linhas, e é isso que torna a comparação justa.

Módulos
    download   baixa os dados brutos para dados/brutos/ (linha de comando, ver abaixo)
    raw        lê os Parquet brutos: ler_b3(ativo) e ler_externo(fonte, serie)
    series     montar_serie(ativo): o contrato negociado em cada pregão, o alvo ΔF e o teto
    features   features(s): retornos, volatilidade, mês e o contexto externo do .toml, tudo de t−1

Fluxo
    download ─► dados/brutos/b3/ativo=<ativo>/ano=<AAAA>.parquet
             └► dados/brutos/externos/fonte=<fonte>/serie=<serie>.parquet
    raw      ─► series    contrato com mais contratos em aberto em t−1; ΔF = ajuste[t+1] − ajuste[t], mesmo ticker
             ─► features  ret1, ret5, vol20, mes_sen, mes_cos, dias_venc e o [[contexto]] do ativo (defasado)

Uso
    uv run python -m cos838.data.download b3 [--ativos milho boi cafe soja]   # um arquivo por pregão, retomável
    uv run python -m cos838.data.download externos                            # Yahoo, PTAX (BCB), chuva

    Os dados do trabalho já estão em dados/brutos/: só é preciso baixar para um ativo ou período novo. O
    boletim da B3 de cada pregão fica em cache em dados/cache/b3/, fora do git.

Regras que não podem quebrar
    - Nada de t entra na decisão de t: features.asof só devolve valores até t−1, e a série guarda os ajustes
      passados de cada linha só até t−1.
    - O alvo não salta na troca de vencimento: ΔF é sempre calculado no mesmo ticker.
    - Toda fonte externa vem do .toml do ativo. Um tipo novo de contexto exige um ramo em
      features.contexto e outro em download.
"""
