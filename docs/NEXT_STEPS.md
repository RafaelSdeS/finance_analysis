# Próximos passos

Lista única do que está em aberto, em ordem de prioridade. Atualizada em 2026-12-25, no fim da revisão de manutenibilidade
(`archive/MAINTAINABILITY_PLAN.md`). Os outros docs explicam; o que falta fazer está só aqui.

## Onde estamos

- **Código:** revisado em 2026-12-25, no branch `data-spec-tests`, ainda fora de `main`. Todo build, backtest e coleta grava de que
  commit, versões e entradas veio.
- **Coleta:** as mudanças de 2026-12-25 só foram testadas offline. Na primeira coleta ao vivo, usar poucos tickers (`--tickers`) e ler
  `data/raw/br/collections.jsonl`, que lista o que falhou.
- **Dados BR:** preços até 2026-12-22 e fundamentos até 2026-09-30. O dataset começa em 2010 e tem 1.589.359 linhas, 172
  colunas e 564 tickers.
- **Pesquisa:** não há alpha. Com os labels e os dados corrigidos, o rank-IC é -0,03 (t -1,1); os 0,033 de antes eram lookahead.
  De jun/2012 a dez/2026 o alpha rende 6,9% ao ano, o equal-weight 6,3%, o BOVA11 8,1% e o CDI 9,9%. O otimizador perde de todos
  (de -2,3% a 4,6%). Todo número anterior a 2026-12-25 não vale.
- **Ruído:** mudar duas colunas de um só ticker (PDGR3) levou o alpha de 7,5% para 6,9% ao ano. Diferenças desse tamanho não
  dizem nada.
- **Testes com dados:** 12 falham, todos por defeitos dos dados (tabela no fim).

## 1. Preços fora de escala (fazer primeiro)

Em UGPA3 e NATU3 o Yahoo guarda um trecho antigo multiplicado por um fator fixo, o que cria um salto falso no dia em que
o trecho acaba. Não é split faltando na tabela, então `repair.py` não tem evento para casar. Nos demais a causa ainda
precisa ser confirmada.

- [ ] **UGPA3 e NATU3**, confirmados e no top 50. Antes de 2021-06-28, UGPA3 vale 0,46x o preço do BolsAI. No ano anterior a
      2025-07-02, NATU3 vale 3,37x. Depois dessas datas os dois batem.
- [ ] **Outros 15 papéis** com salto só na nossa série, fora do top 50: AHEB3, AZEV3, BMEB3, BMIN4, BSLI4, CEBR5, CTKA3, FESA3,
      HBTS5, LUXM4, PCAR3, RCSL3, RNEW3, SYNE3, USIM6.
- [ ] **Quatro saltos no top 50 sem segunda fonte no disco:** B3SA3 2011-05-09, CIEL3 2011-05-30, ENBR3 2012-04-11 e LAME4
      2021-07-19. Procurar o fato relevante de cada um antes de mexer: pode ser split, reorganização ou erro.
- [ ] **MMAQ3, MMAQ4 e GSHP3** pagam mais de 200% ao ano em `div_yield_12m`. Em MMAQ3 o preço é cerca de R$ 3 e o dividendo, R$ 670 por
      ação: é o preço que parece estar na base errada.
- [ ] **RAIZ4** vai de R$ 0,30 para R$ 10,83 em 2026-11-03, com o mesmo volume. Não achei grupamento anunciado. Fora do top 50.

**Como conferir:** os arquivos originais do BolsAI estão no commit `5534a97` (`data/raw/prices`). O script
`~/backups/checks_2026-12-23/price_basis.py` lista os dias em que os dois discordam. O BolsAI também erra (165 saltos só nele,
como MBRF3 e SBSP3), então ele serve de alerta, não de verdade.

**Pronto quando:** o script não lista mais nenhum salto só nosso no top 50, e os backtests foram rodados de novo.

## 2. Número de ações

Afeta `market_cap`, `pvp`, `pl`, `vpa` e `turnover_ratio`. É a causa provável de seis das 12 falhas.

- [ ] Contagens absurdas em 10 tickers (AZEV3, AZEV4, CBEE3, MWET3, MWET4, SOND3, SRNA3, TOYB3, TOYB4, VSPT3). Na CVM, 60 empresas
      têm contagem impossível ou que muda mais de 1.000x. Mascarar com NaN e marcar, em vez de tentar adivinhar.
- [ ] Units (BIDI11, ENGI11, IGTI11 e outras): o preço da unit é dividido pelo número de ações da empresa, e o valuation sai 2x
      a 8x errado. Falta saber quantas ações cada unit contém.
- [ ] Tickers da mesma empresa com contagens diferentes. Causa provável: os splits são aplicados por ticker, não por CNPJ.

## 3. Voltar ao alpha

Só depois do item 1. O plano é a Fase V de `PORTFOLIO_IMPROVEMENT_PLAN.md`. Hoje não há sinal a refinar: a pergunta é se existe algum.

- [x] Datas congeladas em `src/build_dataset/frozen_split.json`: treino até 2021-11-25 e validação até 2024-06-11. O período de
      teste já foi visto muitas vezes; tratar como tal.
- [ ] Rever os parâmetros `top_frac` 0,60 e `hold_frac` 0,75: foram escolhidos no universo com lookahead.
- [ ] Se nada passar, vale a saída já aceita: usar equal-weight ou BOVA11 e deixar isto como pesquisa.

## 4. Cobertura BR

- [ ] 90 tickers ATIVO sem arquivo de preço, 12 deles units. Muitos são códigos aposentados (BTOW3, BVMF3, BRDT3, ARZZ3). Coletar
      o que existir e anotar o motivo dos demais em `NO_YF_COVERAGE`.
- [ ] `find_rename_candidates()` aponta 23 pares, como LIQO3 → CTAX3 e IDNT3 → PDTC3. Conferir à mão e pôr em
      `ticker_continuity.json` só o que for renomeação de verdade. Vários são outra classe da mesma empresa (PCAR4 → PCAR3).
- [ ] Oito mortos sem desfecho: AESB3, CSRN3, CSRN5, CSRN6, MEND5, MEND6, VSPT3, YBRA4.
- [ ] Preço recente sem fundamento: KROT3, REAG3, TBLE3.
- [ ] SMLE3 e SMLS3 têm a mesma série de preços. Pôr uma delas em quarentena.
- [ ] P4b do `archive/BR_DATA_RECONSTRUCTION_PLAN.md`: dividendos da CVM para deslistados. Grátis, cerca de 80 linhas.
- [ ] Colheita de CNPJs do BolsAI (P4 do mesmo plano), que destrava fundamentos e dividendos de cerca de 700 deslistados. **Paga.**
- [ ] Balanços de 2026: rodar a coleta depois de março de 2027, quando os relatórios anuais já tiverem sido entregues.
- [ ] Os valores dos fundamentos podem ser os da última reapresentação, não os do primeiro envio. A CVM guarda todas as versões.
- [ ] Gravar no manifest do BR a cobertura por ano (`survivorship_coverage`), como o US já faz.

## 5. Dados US

- [ ] **Antes de recoletar:** o merge usa a última linha *publicada*, não o último período fiscal, e uma reapresentação antiga faz o
      ticker voltar no tempo. `test_us_final_dataset.py` (`_REFERENCE_DATE_REGRESSION`) descreve a correção.
- [ ] **Antes de recoletar:** lotes com colunas diferentes podem quebrar a escrita do parquet (`load_fundamentals`). Inferido, não
      reproduzido.
- [ ] Recoletar do zero: não há nada no disco. O bug do iene lido como dólar já está corrigido.
- [ ] Antes do build, decidir se o ROIC desconta imposto (o BR usa 34%, o US usa 0).
- [ ] Build completo, que nunca rodou até o fim: `US_DATASET_BUILD_PLAN.md`. Esperar perto de 2.960 tickers e 15,4 milhões de linhas.
- [ ] Medir quantas datas de publicação são reais e quantas são estimadas, como já se mede no BR.
- [ ] Se fizer falta: EBITDA (falta a depreciação no `CONCEPT_MAP`), renomeações de tickers, universo líquido point-in-time, snapshots
      versionados e `^GSPC` antes de 1993.

## 6. Dependências

Uma por vez, cada uma comparada coluna a coluna com o dataset anterior.

- [ ] `yfinance` 0.2.66 → 1.x.
- [ ] `pandas` 2.3 → 3, junto com `numpy`.
- [ ] `lightgbm` 4.7.0 tem o CVE-2026-92786, sem correção publicada. Exige abrir um modelo malicioso, e só abrimos os nossos.

## 7. Código, sem pressa

- [ ] `div_value_12m` soma proventos de antes e de depois de um split sem converter a base, por até 12 meses. Pequeno, mas entra no
      `div_yield_12m`.
- [ ] `/graphify . --update` para atualizar o grafo, que é anterior a esta revisão.

## Precisa do seu ok antes

Chamadas pagas ao BolsAI (inclusive a busca de CNPJs do P4), coleta ao vivo, commit, push e merge. O histórico do git não
deve ser reescrito: ele guarda os preços dos deslistados.

## Pode apagar quando quiser

- `~/backups/golden` (4,5 GB): datasets antigos, usados só nas comparações.

**Não apague** `~/backups/finance_br_raw_2026-12-23.tar.gz`, a cópia mais recente dos dados brutos completos (não tem os reparos de
25/12), nem `~/backups/checks_2026-12-23/`, com os scripts de conferência. Os dois `finance_br_*_2026-12-25.tar.gz` guardam os
dividendos e fundamentos de antes dos reparos.

## Os 12 testes que falham com dados

| Teste | O que acusa | Item |
|---|---|---|
| `test_instrument_basis` (4) | número de ações, valor de mercado, valor patrimonial, units | 2 |
| `test_br_data_quality::test_reference_tables_clean` | contagens impossíveis na tabela da CVM | 2 |
| `test_panel_integrity::test_company_level_facts_agree_across_siblings` | contagens diferentes na mesma empresa | 2 |
| `test_panel_integrity::test_equity_has_no_impossible_quarter_jumps` | patrimônio muda mais de 1.000x em 21 tickers, provável erro de unidade no arquivo da CVM | sem item: investigar |
| `test_universe_coverage` (3) | tickers ativos e units sem preço, 107 sem fundamentos | 4 |
| `test_raw_processed_reconciliation` | KROT3, REAG3, TBLE3 e os oito mortos | 4 |
| `test_universe_integrity` | SMLE3 igual a SMLS3 | 4 |
