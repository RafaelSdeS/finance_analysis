# Plano: arrumar o repositório finance_analysis

## Context

A auditoria de 2026-12-23 mostrou que a lógica de features e coleta está boa e bem testada. O que está quebrado fica em volta dela:

- **Dados:** `1b044d8` tirou `data/raw/br` do git e levou junto `ticker_continuity.json`, uma tabela mantida à mão. Sem ela, o build pula as emendas de tickers sem avisar.
- **CI:** nenhum run verde em `main`, `refactor` ou `data-spec-tests` desde julho. Causa atual provável: um bug real, valores em iene lidos como dólar.
- **Coleta BR:** dois orquestradores divergentes (`br/pipeline.py` e `refresh.py`), cada um com falhas silenciosas.
- **Manutenção:** testes que passam sem verificar nada, código morto, 39% de `src/` em comentários/docstrings e docs desatualizados.

**Resultado esperado:** CI verde, um caminho único de coleta BR, dataset idêntico antes e depois do refactor, menos código e docs corretos.

**Decisões tomadas:** restaurar BR do git (fora do versionamento) · trocar `run_all.py` por pytest · BolsAI só para deslistados · recoleta US fica para depois.

## Regras de execução

- Fases em ordem. Só avanço com a suíte rápida verde. Trabalho no branch atual, `data-spec-tests`.
- **Dados brutos congelados até a Fase 8.** Sem isso, a comparação antes/depois não vale.
- Sempre `.venv/bin/python`: o Python do sistema diverge dos pins (cvxpy, lightgbm, lxml).
- **Aprovar este plano autoriza:** editar código, rodar testes, restaurar dados, instalar dependências no `.venv`, rodar o build BR e os backtests de comparação.
- **Não autoriza (peço na hora):** commit, push, coleta ao vivo, chamadas pagas ao BolsAI, fechar PRs.
- Primeiro passo: salvar este plano em `docs/REPO_OVERHAUL_PLAN.md`, com os checkboxes.

---

## Fase 0: Proteger e restaurar os dados

- [x] Criar a tag `data-br-2026-08-26` em `1b044d8^`. O push dela depende do seu ok.
- [x] Backup fora do repo: `git archive --format=tar.gz -o ~/backups/finance_br_raw_2026-08-26.tar.gz 1b044d8^ data/raw/br`
- [x] `.gitignore`: trocar `data/raw/us/` por `data/raw/`.
- [x] Restaurar: `git restore --source=1b044d8^ -- data/raw/br` (2.301 arquivos, 170 MB).
- [x] Mover o JSON para `src/data_collection/br/ticker_continuity.json`, versionado como código, e apagar a cópia em `data/raw/br/reference/`.
- [x] Um só `CONTINUITY_PATH`, em `config.py`. Hoje há três: `build_dataset/paths.py:45` (passa a reexportar), `br/collect_delisted.py:31` e `cvm/ratios.py:189`.
- [x] Remover os 4 `if not exists: return` que escondem a ausência do arquivo (`continuity.py`, `repair.py:93`, `collect_delisted.py:45`, `cvm/ratios.py:201`). `test_missing_map_is_noop` passa a exigir erro.
- [x] Checar BAHI3: é o único dos 33 arquivos que só existem em `main` que não é perna antiga de renomeação.

**Pronto quando:** 1.299 preços no disco, `git status` sem arquivos de dados e `test_ticker_family_resolves_continuity_chain` verde.

## Fase 1: CI verde

- [x] **Bug do iene**, `sec/companyfacts.py`, `_facts_to_frame`: `expected_units = {"shares"} if concept in _SHARES_UNIT_CONCEPTS else {"USD"}`. Todos os outros conceitos de `CONCEPT_MAP` são monetários. Corrigir também o comentário que justificava o comportamento antigo. Os 3 testes que falham já especificam isso.
- [x] **Segurança**, `requirements.txt`: subir `pyarrow` (≥23.0.1), `requests` (≥2.33.0) e `lxml` (≥6.1.0). Remover os pins nunca importados (`certifi`, `charset-normalizer`, `idna`, `urllib3`, `pytz`, `python-dateutil`); o pip resolve versões atuais. O `pytest` sobe na Fase 2.
- [x] `lightgbm` tem um CVE sem correção listada (CVE-2026-92786): ler o aviso e registrar se nos afeta.
- [x] **`ci.yml`:** remover os passos de build e testes de dados, que dependiam de dados versionados. Atualizar `checkout` e `setup-python` para v7.

**Pronto quando:** suíte rápida 100% verde no `.venv` e `pip-audit` limpo, exceto lightgbm e pytest.

## Fase 2: Testes em pytest

- [x] `pyproject.toml`: `testpaths`, `pythonpath = [".", "tests"]`, `--import-mode=importlib` (há dois `test_features.py`), `-ra`, e os marcadores `data` e `live` (`live` fora do padrão).
- [x] *(feito sem `conftest.py`, ver Desvios)* `tests/conftest.py` (~20 linhas): `@pytest.mark.data("br_raw" | "br" | "us_raw" | "us")` **pula com motivo visível** quando falta o dado. Aplicar onde hoje o teste falha ou "passa" sem dados: `test_br_data_quality`, `test_us_data_quality`, `test_universe_coverage`, 3 testes de `test_cvm_statements`, `test_risk::test_real_window` e `test_delisting_anchors`.
- [x] Converter os 21 testes que retornam contagens em `assert`: `test_ticker_continuity` (9), `test_alpha` (7), `test_backtest` (4), `test_company_siblings` (1). **Antes de trocar o runner:** em pytest eles passariam mesmo quebrados.
- [x] `tests/test_data_scripts.py` (~20 linhas): roda via `subprocess` os 14 scripts sem `def test_`, descobertos automaticamente, e exige saída 0. Sem lista manual e sem reescrever os scripts. Os `validate_*.py` entram como `live`.
- [x] `test_final_dataset.py:498`: sair com erro quando o arquivo não existe.
- [x] Um teste sintético para `cvm/statements._parse_statement_year` (empresa comum e banco). É o parser da fonte padrão de fundamentos BR, com 17% de cobertura.
- [x] Subir `pytest` (≥9.0.3), apagar `run_all.py` e `test_run_all_report.py`, e usar `coverage run -m pytest` no CI.

**Pronto quando:** `pytest` passa com e sem dados, e quebrar uma asserção de `test_alpha` de propósito deixa a suíte vermelha.

*Fora:* remover os `sys.path.insert` de ~80 arquivos. Não atrapalham; saem quando o arquivo for editado.

## Fase 3: Dataset de referência

- [x] Rodar o build BR com `BUILD_MEM_BUDGET_GB` fixo, para os lotes serem iguais entre execuções. Copiar o resultado para `~/backups/golden/`.
- [x] Script descartável, fora do repo: compara referência e build novo **coluna a coluna**, exato, incluindo a ordem das colunas.
- [x] Rodar o build duas vezes sem mudar nada, para provar que ele é determinístico.
- [x] Anotar quais testes de dados já falham, e guardar a saída de `run_baseline` e `run_alpha_diagnostic`.

## Fase 4: Um só caminho de coleta BR

Corrige na raiz: universo e etapas passam a ser definidos uma vez, em `br/pipeline.py`, e `refresh.py` os reutiliza.

- [x] `_price_universe(requested=None)`: ativos ∪ já em disco ∪ benchmarks. Substitui o trecho de `run()` e `_recover_stale_company_info_tickers`. Corrige o BOVA11 e os não ativos esquecidos pelo `refresh.py`, e os não ativos ignorados por `--mode update`.
- [x] `_reference_stages()` compartilhado: `filing_dates` → `macro` → `company_info` → `sectors` → `corporate_events`.
  - **`filing_dates` é novo na rotina.** Hoje só `cvm_statements.py` o atualiza, então trimestres novos usam o prazo legal estimado. Isso abre lookahead para quem entrega atrasado.
- [x] Calcular o universo **depois** de `company_info`. Se vier vazio, encerrar com erro em vez de "DONE".
- [x] `--mode full_scale` com chave BolsAI: rodar `collect_delisted` antes dos fundamentos, que exigem arquivo de preço. Sem chave, avisar no log.
- [x] `--steps` no pipeline BR, como o US já tem. Com isso, apagar `br/cvm_statements.py` e atualizar as mensagens que o citam.
- [x] Um só `setup_logging(prefix)`, em `config.py`.
- [x] `build_ml_dataset.main()` chama `terminal_events.main()` no final. Hoje, esquecer esse passo desliga os payoffs sem aviso.
- [x] Testes em `test_universe_derivation.py`: BOVA11 no refresh, não ativo em disco no update, partida a frio com erro, `filing_dates` chamado pelos dois caminhos.

**Pronto quando:** testes verdes, `--dry-run` lista as etapas novas e o dataset continua idêntico à referência.

## Fase 5: Modularizar sem mudar resultado

Comparar com a referência **após cada item**.

- [x] **`build_dataset/chunked.py`** (novo): recebe `compute_features_chunked`, dividida em três funções, uma por passada. O build US deixa de importar do entrypoint BR. `_reclaim_memory` vai para `memory.py`. Sai o parâmetro `dataset`, que só testes usam.
- [x] **`features.py`:** dividir `compute_advanced_features` (215 linhas) em funções privadas, pelas seções já marcadas nos comentários e na mesma ordem.
- [x] **Índices financeiros:** `cvm/ratios.py` passa a usar as fórmulas de `ratios.py`, que aceitará DataFrame. Remover `unit_scale`/`K=1000` (todos os chamadores passam 1). `tax_rate` vira parâmetro explícito: BR 0.34, US 0. A margem bruta BR continua vindo de `gross_profit`. Renomear a versão CVM para acabar com o nome duplicado. Comparar a saída antiga e a nova em todos os demonstrativos CVM em cache.
- [x] `build_us_dataset.py`: `_safe_div` → `features._safe_ratio`, que é idêntica.
- [x] **`portfolio/panel.py`** (novo): `load_panel()` substitui o carregamento repetido em `run_alpha_diagnostic`, `run_full_backtest`, `visualize_portfolio` e `plot_tree`. `make_alpha_weighted_fn` vai para `backtest.py`, o que elimina o import circular.

**Não mexer:** `sec/` (quase tudo com ~90% de cobertura e sem dados US para comparar), a lógica de `collect_prices_yf` e `cross_sectional.py` (longos por causa de comentários).

## Fase 6: Remover código morto

- [x] `one_off/` inteiro, mais `backfill_price_gap` e `_flat_run_fraction` em `yf/prices.py`, usados só por ele, com seus testes.
- [x] `tests/api/`: 813 linhas de sondas do BolsAI.
- [x] `collect_sectors` e `collect_corporate_events` em `br/collectors.py`: ninguém chama.
- [x] `build_universe_gate` em `build_us_dataset.py`: só testes usam. Adaptar para a versão `_from_files`.
- [x] `graphify-out/cache/` (282 arquivos): sai do git, fica no disco.
- [x] `exploration.ipynb`: limpar as saídas (6,3 dos 7,2 MB) e trocar o caminho absoluto por relativo.

Tudo continua recuperável no histórico. *Fora:* `scripts/inspect/` e `br/stats.py`, ferramentas suas de uso manual.

## Fase 7: Legibilidade e docs

- [x] **Comentários:** manter o que é verdade hoje e o porquê; tirar datas, incidentes e "antes era assim". Começar pelos arquivos com 50% ou mais de prosa: `cross_sectional`, `selected_financial_data`, `fds`, `yf/_common`, `terminal_events`, `memory`, `config`, `contrarian`.
  - **Prova:** a AST sem docstrings deve ser idêntica antes e depois.
  - Isso também elimina as citações a 10 docs que não existem mais.
- [x] **`CLAUDE.md`** (36 mil caracteres): na raiz ficam comandos, mapa e regras. As ressalvas vão para `CLAUDE.md` dentro de `src/data_collection/`, `src/build_dataset/` e `src/portfolio/`, que o Claude Code carrega ao trabalhar nessas pastas. Corrigir Setup (`.venv`), Tests, Branches e Data on Disk.
- [x] **`README.md`:** corrigir "git-tracked", "~293 tickers", datas e a menção a BolsAI como fonte padrão.
- [x] **`docs/`:** concluídos e históricos vão para `docs/archive/`. O índice ganha os 4 docs que faltam. Marcar P3 como feito em `BR_DATA_RECONSTRUCTION_PLAN.md`: o código já corrige.
- [x] Atualizar o grafo com `/graphify . --update`.

## Resultados e desvios (2026-12-23)

Fases 0 a 8 feitas.

**Bugs reais corrigidos**

- Valores em iene lidos como dólar (`sec/companyfacts.py`). Era o que deixava o CI vermelho.
- `contrarian.py` multiplicava o lucro por 1000, resto da época em que o BR era guardado em milhares. Só afeta
  `run_alpha_diagnostic --use-exposure` e `diagnose_contrarian`; os números antigos dos dois não valem.
- O backtest dava um resultado diferente a cada execução (27,00%, 26,96%, 27,12%). Empates no alpha seguiam a ordem de um
  `set`, que o Python embaralha a cada processo. Agora o ticker desempata.
- `cagr_handler.py --ticker` procurava os dados fora do repositório.
- `test_memory.py` falhava ao acaso, porque lia a memória livre duas vezes.
- Sem dados brutos, o build parava com "No objects to concatenate". Agora diz para rodar a coleta.

**Desvios do plano**

- Sem `conftest.py`: cada teste pula sozinho quando falta o dado, o que deu menos código.
- `lightgbm` continua com o CVE-2026-92786, sem correção publicada. Ele exige carregar um modelo malicioso, e aqui só
  carregamos modelos treinados localmente.
- Três scripts de validação leem só as colunas ou tickers que usam. Um deles tinha sido morto por falta de memória.
- `graphify update` refez só o grafo do código. A parte semântica dos docs precisa de `/graphify . --update`.
- As pastas vazias `data/raw/br/reference/` e `src/data_collection/one_off/` ficaram no disco: a política de segurança
  bloqueia `rmdir`. O git não as vê.

**Tamanho:** `src/` foi de 13.773 para cerca de 9.500 linhas não vazias. O
`CLAUDE.md` da raiz foi de 36 mil para 6,5 mil caracteres.

**Verificação**

- Dataset idêntico à referência: 2.063.418 linhas × 172 colunas, e `terminal_events` 111 × 4.
- Suíte rápida: 413 testes passam. Cópia limpa sem dados: o que falta é pulado com motivo.
- Com dados, 12 falhas, todas também no código antigo. São defeitos dos dados: `test_instrument_basis` (4),
  `test_panel_integrity` (2), `test_universe_coverage` (3), `test_br_data_quality` (1), `test_raw_processed_reconciliation` e
  `test_universe_integrity` (SMLE3 e SMLS3 têm a mesma série de preços).
- `run_baseline` igual à referência.
- Backtest de alpha: com a ordem dos empates e o LightGBM fixos, código antigo e novo imprimem os mesmos números. Com a
  correção dos empates, duas execuções normais seguidas também são iguais.

---

## Fase 8: Atualizar os dados (com seu ok na hora)

- [x] `python -m src.data_collection.refresh --market br`: traz de agosto até hoje, de graça.
- [x] Rebuild BR, `scale_features` e a suíte completa com dados.
- [x] Comparar com a referência só até 2026-08-24. Diferenças esperadas: ajustes por novos dividendos/splits e datas reais de entrega. Qualquer outra é investigada.
- [x] Merge em `main` e fechamento dos PRs #2 e #3 (Copilot, sem mudanças).

### Resultados da Fase 8 (2026-12-23)

**Coleta:** preços até 2026-12-22, fundamentos até 2026-09-30, dois tickers novos (FASA3, SNSY6). Nenhuma linha perdida.
Dois ajustes no coletor: papéis mortos há mais de 120 dias não contam como falha seguida, e os splits são baixados em
paralelo.

**A comparação achou dois bugs antigos**

- **Volume com lookahead.** O volume do Yahoo já vem ajustado por split, e só o preço era desfeito. `traded_amount`
  carregava os splits futuros: 33,6% das linhas comparáveis erravam mais de 1,5x contra o BolsAI, agora 5,7%. O universo
  líquido concorda com o do BolsAI em 96,1%, antes 89,8%.
- **Número de ações arbitrário.** A CVM republica contagens antigas já ajustadas por splits posteriores, e uma ordenação
  instável escolhia a versão. Agora vale a primeira entregue.

**Efeito na pesquisa:** o sinal de alpha some (rank-IC de 0,048 para 0,003) e o equal-weight de 2011 a 2026-08 cai de 10,0%
para 4,9% ao ano. Detalhes no topo de `PORTFOLIO_IMPROVEMENT_PLAN.md`.

**Outras diferenças até 2026-08-24**

- 33.191 linhas a mais: os dois tickers novos e o histórico que faltava de dez papéis (CTAX3, TEKA3, TEKA4, RSID3 e outros).
- `adj_*` de 137 tickers, por dividendos e splits novos.
- Colunas relativas ao setor, porque a média dos pares muda com os tickers novos.

**Testes com dados:** as mesmas 12 falhas de antes, nenhuma nova.

**Fica em aberto**

- ~~Preços e volumes antes de 2008 ruins~~: resolvido no mesmo dia com o piso em 2010 (P6 do plano BR).
- Seis saltos no universo líquido sem evento registrado, provavelmente splits ou reorganizações que faltam na tabela:
  B3SA3 2011-05-09, CIEL3 2011-05-30, ENBR3 2012-04-11, UGPA3 2021-06-28, LAME4 2021-07-19 e NATU3 2025-07-02.
- RAIZ4 passa de R$ 0,30 para R$ 10,83 em 2026-11-03, com o mesmo volume e sem grupamento conhecido. Está fora do top 50.
- Número de ações ainda errado em torno de muitos splits (`test_instrument_basis.py`).

---

## Verificação final

1. `pytest` verde em clone limpo (sem dados) e no repo (com dados), sem falhas novas em relação à Fase 3.
2. `ruff check .` limpo e CI verde no GitHub.
3. Dataset idêntico à referência ao fim das Fases 4, 5, 6 e 7.
4. `run_baseline` e `run_alpha_diagnostic` com os mesmos números da Fase 3.
5. Partida a frio com `data/` temporário vazio termina com erro claro.

## Riscos

| Risco | Proteção |
|---|---|
| Perder os dados BR | Tag, tarball externo e histórico. **Não reescrever o histórico do git.** |
| Refactor mudar números sem ninguém ver | Comparação exata por coluna após cada item |
| Teste convertido deixar de testar | Quebrar um de propósito e confirmar o vermelho |
| Tickers mortos deixarem a coleta lenta | O cache negativo existente pula após 3 respostas vazias |
| Correção do iene zerar fundamentos de estrangeiras | Intencional: NaN é melhor que iene como dólar |

## Depois deste plano

- `yfinance` 1.x e, separado, `pandas` 3 com `numpy`: cada um isolado e comparado com a referência. O yfinance atual ainda funciona.
- Recoleta US, já com a correção do iene. Decidir antes se o ROIC US desconta imposto.
- P4b (dividendos CVM de deslistados) do plano BR: muda o dataset, então não se mistura com refactor.
