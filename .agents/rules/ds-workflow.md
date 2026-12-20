# Regras do Projeto de Ciência de Dados (DS-AI Workflow)

1. **Dados e Medalhão leve:**
   - Nunca altere arquivos em `data/bronze/` (dados brutos imutáveis).
   - Use `data/silver/` (Parquet) apenas para limpeza **determinística linha a linha** (tipos, datas/fuso, nomes de colunas, deduplicação, joins seguros).
   - Use `data/gold/` (Parquet) para agregações *point-in-time* (sem olhar o futuro) e consolidação no grão da modelagem.
   - Em projetos simples de 1 único CSV limpo, leia direto de `data/bronze/` sem criar camadas artificiais.

2. **Fronteira anti-leakage e unidade de independência (obrigatório em ML):**
   - Nunca faça imputação por média/mediana, scaling, encoding, seleção de features ou rebalanceamento antes do `train_test_split` (ou corte temporal).
   - Divida sempre na **unidade de independência** (`GroupKFold` / `StratifiedGroupKFold` quando a mesma entidade — cliente, paciente, pedido, sensor — aparecer em múltiplas linhas). Valide splits com `assert_no_group_leakage()` para impedir que entidades cruzem treino e validação/teste.
   - Toda transformação que aprende parâmetros dos dados fica em `Pipeline` / `ColumnTransformer` dentro de `src/ds_workflow/features.py`, com `fit()` **exclusivamente no treino**.

3. **Notebooks finos vs. `src/`:**
   - Toda lógica reutilizável (ETL, features, métricas, treino, helpers de visualização) vai em `src/ds_workflow/` com testes em `tests/`.
   - Centralize o cálculo das métricas principais em `src/ds_workflow/` (`evaluate_binary_predictions`) — nunca recalcule métricas principais inline em notebooks com convenções divergentes.
   - Notebooks em `notebooks/` servem apenas para EDA, narrativa e avaliação, sempre seguindo a skill `jupytext-notebooks` (`.py` pareado com `.ipynb` e gráficos acompanhados de descrição calculada + tabela).

4. **Rastreamento e rigor experimental:**
   - Toda rodada de modelagem em `src/ds_workflow/train.py` registra timestamp, modelo, conjunto de features, `split`, `split_role` (`"cv"`, `"validation"` ou `"held_out"`) e métricas em `experiments/runs.jsonl` antes de citar números em texto.
   - Todo ajuste de features, hiperparâmetros e limiares usa apenas `"cv"` / `"validation"`. Reserve o `"held_out"` final para **exatamente 1 avaliação** após congelar o modelo.
   - Em comparações com CV, reporte **diferenças pareadas nos mesmos folds com intervalo** (`compare_paired_scores()`) e classifique como **ruído** qualquer ganho cujo intervalo cruze zero.
   - Valide pipelines de ML com teste de **permutação de rótulos** (`run_label_permutation_check()`) contra vazamento oculto, e transforme todo bug de métrica ou vazamento encontrado em um **teste automatizado verificado por quebra deliberada**.

5. **Reprodutibilidade e segurança:**
   - Gerencie dependências via `pyproject.toml` e rode comandos com `uv run` / `uvx`.
   - Nunca commite dados (`data/`) nem segredos (`.env`).
