# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3
#     name: python3
# ---

# %% [markdown]
# # 01. Análise Exploratória de Dados (EDA)
#
# Notebook fino no padrão **DS-AI Workflow**:
# 1. Antes de explorar aqui, você pode inspecionar o arquivo pelo terminal com:
#    `uv run .agents/skills/jupytext-notebooks/scripts/profile_data.py data/bronze/SEU_ARQUIVO.csv --target SEU_ALVO`
# 2. Leia a base em `data/silver/` (ou direto de `data/bronze/` em projetos simples).
# 3. Use os helpers de `src/ds_workflow/viz.py` para gerar visualizações auditáveis
#    em texto (**gráfico + resumo calculado + tabela**) na mesma célula.
# 4. Depois de rodar, audite via:
#    `uv run .agents/skills/jupytext-notebooks/scripts/read_outputs.py notebooks/01_eda.ipynb`

# %%
import pandas as pd

from ds_workflow import DATA_DIR
from ds_workflow.viz import plot_distribution_by_target, plot_rate_by_category

# TODO: aponte para o seu arquivo em data/silver/ (ou data/bronze/) e defina as colunas
DATASET_PATH = DATA_DIR / "bronze" / "seu_dataset.csv"
TARGET_COL = "target"
EXAMPLE_CATEGORY_COL = "categoria"
EXAMPLE_NUMERIC_COL = "valor_numerico"

if DATASET_PATH.is_file():
    df = (
        pd.read_parquet(DATASET_PATH)
        if DATASET_PATH.suffix.lower() == ".parquet"
        else pd.read_csv(DATASET_PATH)
    )
    print(f"Base carregada: {df.shape[0]:,} linhas x {df.shape[1]} colunas")
    print(f"Colunas com nulos: {df.isna().sum()[lambda s: s > 0].to_dict()}")
else:
    df = None
    print(f"Coloque seu dataset em `{DATASET_PATH}` e atualize as constantes acima para rodar a EDA.")

# %% [markdown]
# ## 1. Exemplo de gráfico categórico (gráfico + resumo + tabela)

# %%
if df is not None and EXAMPLE_CATEGORY_COL in df.columns and TARGET_COL in df.columns:
    _ = plot_rate_by_category(df, category_col=EXAMPLE_CATEGORY_COL, target_col=TARGET_COL)

# %% [markdown]
# ## 2. Exemplo de distribuição numérica (gráfico + resumo + tabela)

# %%
if df is not None and EXAMPLE_NUMERIC_COL in df.columns and TARGET_COL in df.columns:
    _ = plot_distribution_by_target(df, numeric_col=EXAMPLE_NUMERIC_COL, target_col=TARGET_COL)
