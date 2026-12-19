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
# # 02. Avaliação de Modelos e Análise de Erros
#
# Notebook fino para comparar rodadas gravadas em `experiments/runs.jsonl` e
# auditar curvas/erros das predições de validação salvas por `src/ds_workflow/train.py`.

# %%
import pandas as pd

from ds_workflow import EXPERIMENTS_DIR
from ds_workflow.experiments import load_runs
from ds_workflow.viz import plot_roc_and_confusion

runs_df = load_runs()
preds_path = EXPERIMENTS_DIR / "latest_val_predictions.parquet"

if runs_df.empty:
    print("Nenhuma rodada encontrada em `experiments/runs.jsonl`. Rode o treino primeiro.")
else:
    print(f"Rodadas registradas: {len(runs_df)}")
    print(runs_df.to_string(index=False))

# %% [markdown]
# ## 1. Curva ROC e Matriz de Confusão (gráfico + resumo + tabela)

# %%
if preds_path.is_file():
    preds_df = pd.read_parquet(preds_path)
    best_model = str(preds_df["model"].iloc[0])
    _ = plot_roc_and_confusion(
        preds_df["y_true"],
        preds_df["y_prob"],
        model_name=best_model,
        threshold=0.50,
    )
else:
    print(f"Predições de validação ainda não geradas em `{preds_path}`.")
