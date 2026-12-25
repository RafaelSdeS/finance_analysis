# Plano: manutenabilidade e reprodutibilidade

Revisão de todo o `src/`, dos testes e dos docs, em 2026-12-25. Continua o `archive/REPO_OVERHAUL_PLAN.md`, que terminou em
2026-12-23, e não repete nada dele.

> **Executado em 2026-12-25.** Os textos abaixo são os da revisão, com os números de antes das correções. O resultado e o que
> saiu diferente do planejado estão no fim. O que ficou em aberto está em `docs/NEXT_STEPS.md`.

## Diagnóstico

A estrutura está boa: três estágios sem importação cruzada, sem ciclos, ruff limpo. Na suíte rápida, 430 testes passam e 10
falham, todos por defeitos de dados já listados em `docs/NEXT_STEPS.md`. Não vale reorganizar pastas de novo. O que falta é de outro tipo:

1. **Números errados que os testes não pegam.** Cinco bugs, três deles com informação do futuro.
2. **Um build ou backtest não diz de onde veio.** Três dos cinco snapshots do dataset não são rastreáveis.
3. **Sobra de código.** Cerca de 640 linhas podem sair sem mudar o dataset, e mais 550 se você aprovar D1 e D2.

"Medido" quer dizer conferido nos dados em disco nesta revisão. "Lido" quer dizer visto só no código.

## Regras de execução

- Uma fase por vez. A suíte rápida fica verde antes de seguir.
- As fases 1, 4 e 5 não mudam nenhum valor do dataset. A fase 2 muda, de propósito.
- Precisam do seu ok na hora: rodar build, backtest ou coleta, commit e push.

---

## Fase 1: saber de onde veio cada resultado

Vem primeiro porque o item 1.2 vira a prova de todos os refactors seguintes.

- [x] **1.1 Manifest identifica código e entradas** (`build_dataset/manifest.py:61`). O dataset atual cita `ce9b5f1`, que não tem o
      piso de 2010: foi gerado 16 minutos antes do commit que o criou. O `v3` cita um commit que não está em nenhum branch e o `v1`
      diz "unknown". Gravar commit com marca de "dirty", versões de Python e pyarrow e um hash dos arquivos brutos. *(medido, +10 linhas)*
- [x] **1.2 Hash por coluna no manifest** (`manifest.py:202`). Hoje a comparação usa estatísticas arredondadas e só de colunas
      numéricas: uma mudança só em `sector` ou `cnpj` passa como "No content change". Com o hash, provar que um refactor não mudou nada
      vira comparar dois manifests, sem os 4,5 GB de `~/backups/golden`. *(lido, +5)*
- [x] **1.3 Escrita atômica do dataset** (`chunked.py:138`). Se a passada 3 estoura a memória, o `finally` fecha o arquivo e sobra
      um parquet válido com só parte dos tickers, ao lado do manifest antigo. Escrever em `.partial` e usar `os.replace`. *(lido, +5)*
- [x] **1.4 Snapshot de um build só** (`manifest.py:249`, `build_ml_dataset.py:108`). O `v5` tem treino até 2021-11-25 e um scaler
      ajustado até 2018-10-18, copiado do build anterior. E `terminal_events.parquet`, de que os labels precisam, não está em nenhum
      snapshot. *(medido, 0)*
- [x] **1.5 Congelar as datas de treino e validação** (`manifest.py:139`). Cada build recalcula os cortes; o piso de 2010 moveu o fim do
      treino em três anos. Um `src/build_dataset/frozen_split.json` versionado, usado quando existir. Atende o primeiro item da seção 3 de
      `docs/NEXT_STEPS.md`. *(medido, +8)*
- [x] **1.6 Backtest identificado** (`portfolio/artifacts.py`). Três execuções salvas têm a mesma configuração e o mesmo hash, com Sharpe
      sobre CDI de 0,616, 0,617 e 0,006: o dataset mudou e nada registra isso. Gravar commit, `built_at` do dataset, datas dos cortes,
      parâmetros do LightGBM, versões, previsões e IC. *(medido, +15)*
- [x] **1.7 Contagem de tentativas** (`run_alpha_diagnostic.py:29,187`, `reanalyze.py:35,62`). `n_trials=16` está fixo em quatro lugares,
      e só um dos drivers grava em `trials.csv`. O deflated Sharpe corrige menos do que deveria. *(lido, +12)*
- [x] **1.8 Ambiente travado.** 20 pacotes fixados e 88 instalados. O `osqp`, que resolve o otimizador, não está fixado. Gerar um
      `requirements.lock` e usá-lo no CI. Fixar também `deterministic` e `force_row_wise` no LightGBM e o solver no cvxpy. *(medido, +3)*
- [x] **1.9 Registro de coleta.** Uma linha por execução em `data/raw/<mercado>/collections.jsonl`: data, commit, versão do yfinance,
      etapas e tickers que falharam. Hoje a falha de um ticker é só um aviso e a execução termina com sucesso. *(lido, +15)*

**Pronto quando:** dois builds seguidos dão hashes iguais em todas as colunas, e um build com mudança sem commit aparece como "dirty".

## Fase 2: corrigir os números errados

Nenhum destes está em `docs/NEXT_STEPS.md`. Cada um ganha um teste que falha antes da correção.

- [x] **2.1 Labels com informação do futuro** (`portfolio/panel.py:58-62`). O painel é cortado para o universo líquido e só depois o
      retorno de 252 dias é calculado, contando as linhas que sobraram. Se o papel sai do top 50 e volta anos depois, a janela pula o
      buraco, e o purge de `alpha.py` não percebe. *(medido)*
  - 8,3% dos labels usam a janela errada, com mediana de 454 dias corridos a mais. Retorno mediano usado: +38%. Correto: +6%.
  - 5,4% das linhas ficam sem label embora o preço exista. O retorno mediano delas é -22%; no resto, +6%.
  - Em média, 3,9% das linhas de treino de cada rebalanceamento usam preço posterior à data da previsão (máximo de 11%, em 2012).
  - **Correção:** calcular o label antes de cortar o universo, e ignorar mortes posteriores a `truncate_end`. Cerca de 4 linhas.
- [x] **2.2 Otimizador vê só preços de dentro do universo** (`run_full_backtest.py:47`, `risk.py:15`). Quem entra no universo não pode ser
      comprado por cerca de um ano. Em média 18% dos membros ficam de fora (até 32%); com os preços completos seriam 0,6%. `load_panel`
      passa a devolver os preços sem corte. *(medido, 0 linhas)*
- [x] **2.3 Dividendos na base errada** (`yf/_common.py:171`). O Yahoo entrega o dividendo já dividido pelos splits seguintes; o preço
      e o volume são desfeitos, o dividendo não. De 3.595 proventos anteriores a um split, 89,8% estão errados exatamente pelo fator, em
      179 tickers (BBAS3, 2024-03-12: 0,205 em vez de 0,410). Sem split posterior, 99,2% batem. É o mesmo defeito do volume, corrigido em
      23/12. Atinge `div_yield_12m`, `div_value_*`, `payout_ratio` e `dividend_coverage_ratio`, todas no modelo. *(medido, +5 linhas e
      um reparo dos arquivos em disco)*
- [x] **2.4 Exercício que não termina em dezembro** (`cvm/statements.py:195`, `cvm/ratios.py:26`). O quarto trimestre é calculado por ano
      civil. No fim do exercício, a receita de 12 meses deveria ser igual ao balanço anual: com exercício até dezembro, 0 de 6.863
      divergem; com outro, 77 de 80. São 16 tickers e 36.500 linhas: AGRO3, BIDI3/4/11, BSEV3, CAML3, CSAN3, ECOM3, ESTR4, JALL3,
      PTNT3/4, RAIZ4, SMTO3, TEND3, TRAD3. *(medido, +15)*
- [x] **2.5 `n_quarters_available` revela o futuro** (`features.py:489`). Antes do primeiro balanço, a coluna guarda o total de trimestres
      que a empresa ainda vai publicar, mais um: 392 de 392 tickers, 105.611 linhas. Está no modelo. Deve ser NaN. *(medido, +2)*
- [x] **2.6 `run_full_backtest` não é comparável com `run_alpha_diagnostic`.** Pontua datas anteriores à primeira previsão e sempre liga o
      ajuste contrarian, que no outro é opcional. E a linha "Deflated Sharpe" usa retorno bruto, não o excesso sobre o CDI. *(lido, +10)*
- [x] Um rebuild, os backtests e a atualização dos números em `docs/NEXT_STEPS.md`, `src/portfolio/CLAUDE.md` e `PORTFOLIO_IMPROVEMENT_PLAN.md`.

**Consequência:** o rank-IC de 0,033 e os 6,7% ao ano ainda não são limpos. O efeito das correções nesses números não foi medido.
2.1 e 2.2 não exigem rebuild. 2.3 a 2.5 exigem, e convém juntá-los ao item 1 de `docs/NEXT_STEPS.md` para rodar tudo uma vez só.

## Fase 3: coleta que não falha em silêncio

- [x] **3.1 Balanços anuais de 2026 nunca seriam baixados** (`cvm/statements.py:170`, `filing_dates.py:84`, `shares.py:26`,
      `crosswalk.py:56`). O cache só atualiza o ano corrente, mas o balanço de 2026 é entregue em 2027. O `stmt_dfp_2026.parquet` já
      existe, com 9 empresas. Rebaixar sempre o ano anterior também, numa função só. **Fazer antes da temporada de balanços, em
      fevereiro e março de 2027.** O erro é reversível: basta corrigir e coletar de novo. *(medido, -20)*
- [x] **3.2 Queda de rede lida como "não publicado"** (`cvm/http.py:32`, `sec/http.py:82`). Quando as tentativas acabam, a função devolve
      `None`, igual a um 404. A tabela de ações seria regravada sem o ano corrente e a execução terminaria com sucesso. Lançar erro. *(lido, 0)*
- [x] **3.3 `adj_close` pode ficar velho para sempre** (`refresh.py:98`, `yf/prices.py:206`). Com `--only prices`, um dividendo novo não é
      notado e a data avança. Ao ver um dividendo ou split na ponta, refazer aquele ticker ali mesmo. Elimina a segunda passada e serve
      de ocasião para dividir `collect_prices_yf` (120 linhas). *(lido, -20)*
- [x] **3.4 Escritas atômicas** nos 17 `to_parquet` da coleta e no checkpoint, com um `storage.write_parquet`. Uma interrupção no meio
      pode destruir histórico pago do BolsAI. *(lido, +8)*
- [x] **3.5 Entrada ausente vira erro no build** (`quality_filters.py:198`, `repair.py:42`). Sem `filing_dates.parquet` o build usa o prazo
      legal, que é lookahead, e só imprime um aviso. *(lido, -10)*

## Fase 4: apagar

O dataset não muda. Prova: hashes do item 1.2.

- [x] `build_top50_universe.py`: `main`, `zero_fill_missing_fundamentals` e os dois caminhos `TOP50_*`. Ninguém lê as saídas. *(-80)*
- [x] `cagr_handler.py`: relatório de validação que nunca imprime e o ramo do valor do fornecedor, sempre vazio. *(-150)*
- [x] `yf/fundamentals.py`: só roda com uma opção que um teste proíbe. *(-128)*
- [x] `cvm/sectors.py`: o mesmo cadastro da CVM é baixado de novo para um arquivo que só um teste lê. *(-60)*
- [x] `visualize_portfolio.py` treina tudo de novo para redesenhar. Passar a ler uma execução salva. *(-20)*
- [x] Ramos de antes de 2011 em `run_alpha_diagnostic.py`, que nunca rodam desde o piso de 2010. *(-25)*
- [x] Os 32 cabeçalhos de quatro `print` em 8 módulos do build: usar o `_banner` que já existe em `chunked.py`. *(-90)*
- [x] Código morto menor: `memory.demo()`, `FUNDAMENTALS_NULL_COLS`, `HORIZON_6M_TD`, `latest_run(name_contains)` e outros. *(-90)*

**Fica:** os coletores do BolsAI, mesmo sem uso, por decisão sua (`archive/BOLSAI_EXIT_PLAN.md`).

## Fase 5: legibilidade

- [x] `run_alpha_diagnostic.main` (143 → ~70 linhas): `_scoring_start()`, `_report_ic()` e `reanalyze.main()` no lugar do trecho repetido.
- [x] `repair_unadjusted_splits` (109): `_load_split_events()` e `_find_next_jump()`. Ordenar o mapa de continuidade por data, como
      `continuity.py` já faz.
- [x] Um `_get` com novas tentativas por módulo HTTP, no lugar dos pares quase iguais em `client.py` e `cvm/http.py`. *(-45)*
- [x] `run_full_backtest.py:87-118`: um laço só para as quatro configurações. *(-15)*
- [x] **Testes:** tirar o `sys.path.insert` de 68 arquivos e o rodapé `pytest.main` de 48. O pytest já configura o caminho. Os 14 scripts
      com relatório próprio continuam como estão. *(~ -250)*
- [x] Comentários que ficaram falsos: `build_dataset/CLAUDE.md` diz que a média dos pares exclui o próprio ticker (inclui),
      `refresh.py:15` sugere 12 workers (8 já causaram bloqueio), `paths.py:45`, `build_us_dataset.py:58`, `cvm/http.py:16`.
- [x] **Docs:** há 100 caixas abertas em 7 docs fora da "lista única". Passar cada uma para `docs/NEXT_STEPS.md` ou descartar, e arquivar o plano.

## Antes de recoletar os EUA

- [x] O índice trimestral da SEC fica congelado no primeiro download (`sec/http.py:32`), e a segunda atualização quebra ao comparar datas com
      e sem fuso (`refresh.py:57`).
- [ ] O merge usa a última linha *publicada*, não o último período fiscal. `test_us_final_dataset.py:89` descreve a correção.
- [ ] Lotes podem ter colunas diferentes e quebrar a escrita do parquet (`load_fundamentals`). Inferido, não reproduzido no build.

O primeiro foi feito; os outros dois estão na seção 5 de `docs/NEXT_STEPS.md`.

## Decisões suas

| # | Pergunta | Recomendação |
|---|---|---|
| D1 | Apagar `scale_features.py` e o scaler (130 linhas, mais 178 de teste)? Nenhum código o carrega. | Sim. O LightGBM não precisa, e o git guarda. |
| D2 | Apagar `inspect_all_data.py` e `inspect_company_info.py` (419 linhas)? O caminho `../data` não funciona nem da raiz nem da própria pasta. | Sim. `inspect_ticker.py` fica. |
| D3 | Quais datas congelar em 1.5? | As atuais, 2021-11-25 e 2024-06-11, e tratar o período de teste como já visto. |

## Olhado e deixado como está

- Estrutura de pastas, parsers de `sec/`, `cross_sectional.py` e as funções longas mas lineares de `features.py`.
- Listas curadas à mão em Python (`QUARANTINED_TICKERS`, `MANUAL_TERMINAL_EVENTS`): o motivo está ao lado de cada item.
- Duas bibliotecas HTTP (`httpx` e `requests`): trocar não compensa.
- Custos, giro, anualização e o purge do backtest: corretos, desde que os labels sigam o calendário (2.1).

## Resultado

| | Antes | Depois |
|---|---|---|
| rank-IC (Newey-West t) | 0,033 (1,4) | -0,032 (-1,1) |
| Alpha, por ano | 6,7% | 6,9% |
| Equal-weight, por ano | 6,3% | 6,3% |
| Linhas em `src/` | 11.562 | 10.581 |

O sinal que restava era o vazamento de 2.1. Só a correção dos labels já leva o rank-IC de 0,033 para 0,001; com os dados da fase 2 ele
fica em -0,03, também sem significância. Nas fases 1, 3, 4 e 5 o dataset não mudou: hash igual em todas as colunas, salvo
`has_dividends` e `div_count_12m` do PDGR3, que voltaram ao valor da fase 1.

**Diferente do planejado:**

- 3.3: a busca parcial volta 30 dias, não um. O pedido custa o mesmo, e um provento que o Yahoo publica com atraso também é notado.
- `cagr_handler.py`: a preferência pelo valor do fornecedor ficou (uma linha), porque o caminho do BolsAI continua disponível.
- PDGR3: o fator de split dos proventos de 2008 a 2012 é da ordem de 1e-16 e não dá para desfazer. O arquivo ficou como estava e
  o build continua descartando essas cinco linhas.
- `statements.py` e `ratios.py`: 6 dos 157 fechamentos anuais fora de dezembro ainda diferem do balanço anual. São exercícios de
  transição, mais curtos que 12 meses, em que a soma de 12 meses é o número certo.
- Quatro planos antigos foram para `archive/`, e as caixas abertas deles foram para `docs/NEXT_STEPS.md` ou descartadas por já estarem feitas.
