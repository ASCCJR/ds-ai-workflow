"""Testes unitários dos componentes genéricos do DS-AI Workflow."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ds_workflow import PROJECT_ROOT
from ds_workflow.etl import build_silver
from ds_workflow.experiments import load_runs, log_run
from ds_workflow.features import build_tabular_preprocessor
from ds_workflow.train import train_binary_classification


def _tiny_tabular_df() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 120
    x_num = rng.normal(50.0, 15.0, size=n)
    x_cat = rng.choice(["A", "B", "C"], size=n)
    y = ((x_num > 52.0).astype(int) | ((x_cat == "C") & (rng.random(n) < 0.7))).astype(int)
    x_num[:6] = np.nan
    return pd.DataFrame({"x_num": x_num, "x_cat": x_cat, "target": y})


def test_silver_is_deterministic_and_preserves_nulls() -> None:
    raw = pd.DataFrame(
        {
            " Col A ": [1.0, np.nan, 1.0],
            "Col-B": ["x", "y", "x"],
        }
    )
    silver = build_silver(raw)
    assert list(silver.columns) == ["col_a", "col_b"]
    assert len(silver) == 2
    assert silver["col_a"].isna().sum() == 1


def test_preprocessor_fits_only_on_train_no_leakage() -> None:
    df = _tiny_tabular_df()
    X_train = df.iloc[:90][["x_num", "x_cat"]].copy()
    X_val = df.iloc[90:][["x_num", "x_cat"]].copy()
    X_val.loc[:, "x_num"] = 999_999.0

    prep = build_tabular_preprocessor(["x_num"], ["x_cat"])
    prep.fit(X_train)
    learned_median = prep.named_transformers_["num"].named_steps["imputer"].statistics_[0]
    assert np.isclose(learned_median, X_train["x_num"].median())

    _ = prep.transform(X_val)
    assert np.isclose(
        prep.named_transformers_["num"].named_steps["imputer"].statistics_[0],
        X_train["x_num"].median(),
    )


def test_log_and_load_runs_jsonl(tmp_path: Path) -> None:
    runs_file = tmp_path / "runs.jsonl"
    log_run(
        model="dummy",
        split="80_20",
        metrics={"val_roc_auc": 0.5, "val_f1": 0.0},
        features=["x_num", "x_cat"],
        runs_path=runs_file,
    )
    df_runs = load_runs(runs_file)
    assert len(df_runs) == 1
    assert df_runs.loc[0, "model"] == "dummy"
    assert np.isclose(df_runs.loc[0, "metrics_val_roc_auc"], 0.5)


def test_train_binary_classification_logs_and_beats_baseline(tmp_path: Path) -> None:
    df = _tiny_tabular_df()
    runs_file = tmp_path / "runs.jsonl"
    preds_file = tmp_path / "preds.parquet"

    records = train_binary_classification(
        df,
        target_col="target",
        numeric_features=["x_num"],
        categorical_features=["x_cat"],
        runs_path=runs_file,
        predictions_path=preds_file,
    )
    assert len(records) == 2
    by_model = {r["model"]: r for r in records}
    assert by_model["logistic_regression"]["metrics"]["val_roc_auc"] > by_model["dummy_baseline"]["metrics"]["val_roc_auc"]
    assert preds_file.is_file()


def test_skill_scripts_profile_data_and_read_outputs(tmp_path: Path) -> None:
    # 1. profile_data.py em CSV temporário
    csv_path = tmp_path / "sample.csv"
    _tiny_tabular_df().to_csv(csv_path, index=False)
    profile_script = PROJECT_ROOT / ".agents/skills/jupytext-notebooks/scripts/profile_data.py"
    prof = subprocess.run(
        [sys.executable, str(profile_script), str(csv_path), "--target", "target"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert "120 linhas x 3 colunas" in prof.stdout
    assert "Balanço da variável alvo: `target`" in prof.stdout

    # 2. read_outputs.py detecta gráfico sem texto e aceita gráfico + Markdown
    nb_path = tmp_path / "audit.ipynb"
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "execution_count": 1,
                "metadata": {},
                "source": ["plt.plot([1, 2])"],
                "outputs": [
                    {
                        "output_type": "display_data",
                        "data": {"image/png": "abc", "text/plain": ["<Figure size 640x480>"]},
                        "metadata": {},
                    }
                ],
            }
        ],
    }
    nb_path.write_text(json.dumps(nb), encoding="utf-8")
    read_script = PROJECT_ROOT / ".agents/skills/jupytext-notebooks/scripts/read_outputs.py"
    audit = subprocess.run(
        [sys.executable, str(read_script), str(nb_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert "[AVISO] Célula gera saída visual sem descrição/tabela em texto." in audit.stdout
