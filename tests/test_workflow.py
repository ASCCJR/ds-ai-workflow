"""Testes unitários dos componentes genéricos e guards de rigor do DS-AI Workflow."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ds_workflow import PROJECT_ROOT
from ds_workflow.etl import build_silver
from ds_workflow.experiments import (
    assert_no_group_leakage,
    compare_paired_scores,
    load_runs,
    log_run,
)
from ds_workflow.features import build_tabular_preprocessor
from ds_workflow.train import (
    evaluate_binary_predictions,
    run_label_permutation_check,
    train_binary_classification,
)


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
    assert df_runs.loc[0, "split_role"] == "validation"
    assert np.isclose(df_runs.loc[0, "metrics_val_roc_auc"], 0.5)


def test_held_out_budget_warns_and_blocks_in_strict_mode(tmp_path: Path) -> None:
    runs_file = tmp_path / "runs.jsonl"

    with pytest.raises(ValueError, match="split_role inválido"):
        log_run(
            model="bad",
            split="final",
            split_role="test_final",  # type: ignore[arg-type]
            metrics={"roc_auc": 0.8},
            runs_path=runs_file,
        )

    first = log_run(
        model="xgb_final",
        split="held_out_20",
        split_role="held_out",
        metrics={"roc_auc": 0.87},
        runs_path=runs_file,
    )
    assert first["held_out_access_index"] == 1

    # Quebra deliberada: 2º acesso bloqueado no modo estrito sem gravar no arquivo
    with pytest.raises(RuntimeError, match="excede o orçamento"):
        log_run(
            model="xgb_tuned_again",
            split="held_out_20",
            split_role="held_out",
            metrics={"roc_auc": 0.88},
            runs_path=runs_file,
            strict_held_out=True,
        )
    assert len(load_runs(runs_file)) == 1

    # Modo padrão emite aviso explícito e registra o índice do acesso
    with pytest.warns(UserWarning, match="Acesso #2"):
        second = log_run(
            model="xgb_tuned_again",
            split="held_out_20",
            split_role="held_out",
            metrics={"roc_auc": 0.88},
            runs_path=runs_file,
        )
    assert second["held_out_access_index"] == 2


def test_assert_no_group_leakage_catches_overlapping_entities() -> None:
    # Splits disjuntos passam (ignorando nulos)
    assert_no_group_leakage(["C001", "C002", None], ["C003", "C004", np.nan], entity_name="cliente")

    # Quebra deliberada: 2 clientes cruzam treino e validação
    with pytest.raises(ValueError, match=r"Group leakage detectado: 2 cliente\(s\)"):
        assert_no_group_leakage(
            ["C001", "C002", "C003"],
            ["C002", "C003", "C004"],
            entity_name="cliente",
        )


def test_compare_paired_scores_distinguishes_gain_from_noise() -> None:
    base = [0.800, 0.810, 0.790, 0.820, 0.805]
    better = [0.845, 0.855, 0.838, 0.862, 0.850]
    noisy = [0.803, 0.806, 0.794, 0.817, 0.807]

    gain = compare_paired_scores(base, better)
    assert gain["verdict"] == "confirmed_gain"
    assert gain["crosses_zero"] is False
    assert gain["ci_low"] > 0.0

    noise = compare_paired_scores(base, noisy)
    assert noise["verdict"] == "noise"
    assert noise["crosses_zero"] is True

    loss = compare_paired_scores(better, base)
    assert loss["verdict"] == "confirmed_loss"
    assert loss["crosses_zero"] is False
    assert loss["ci_high"] < 0.0


def test_label_permutation_check_passes_clean_and_fails_on_deliberate_leakage() -> None:
    rng = np.random.default_rng(7)
    X_noise = pd.DataFrame(rng.normal(size=(120, 400)))
    y_bin = pd.Series(rng.integers(0, 2, size=120), name="target")

    def clean_harness(y_perm: pd.Series) -> float:
        X_tr, X_va, y_tr, y_va = train_test_split(
            X_noise, y_perm, test_size=0.3, random_state=42, stratify=y_perm
        )
        pipe = Pipeline(
            [
                ("select", SelectKBest(f_classif, k=10)),
                ("clf", LogisticRegression(max_iter=500)),
            ]
        )
        pipe.fit(X_tr, y_tr)
        prob = pipe.predict_proba(X_va)[:, 1]
        return evaluate_binary_predictions(y_va, prob)["roc_auc"]

    def leaky_harness(y_perm: pd.Series) -> float:
        # Quebra deliberada: seleção de features ANTES do split vaza y_perm para a validação
        X_selected = SelectKBest(f_classif, k=10).fit_transform(X_noise, y_perm)
        X_tr, X_va, y_tr, y_va = train_test_split(
            X_selected, y_perm, test_size=0.3, random_state=42, stratify=y_perm
        )
        clf = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
        prob = clf.predict_proba(X_va)[:, 1]
        return evaluate_binary_predictions(y_va, prob)["roc_auc"]

    clean_res = run_label_permutation_check(clean_harness, y_bin, max_null_roc_auc=0.65)
    assert clean_res["passed"] is True

    leaky_res = run_label_permutation_check(leaky_harness, y_bin, max_null_roc_auc=0.65)
    assert leaky_res["passed"] is False
    assert leaky_res["null_roc_auc"] > 0.70

    with pytest.raises(RuntimeError, match="Leakage detectado"):
        run_label_permutation_check(
            leaky_harness, y_bin, max_null_roc_auc=0.65, raise_on_failure=True
        )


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
    assert by_model["dummy_baseline"]["split_role"] == "validation"
    assert (
        by_model["logistic_regression"]["metrics"]["val_roc_auc"]
        > by_model["dummy_baseline"]["metrics"]["val_roc_auc"]
    )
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
