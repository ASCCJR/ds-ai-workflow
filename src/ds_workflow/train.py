"""Template de treinamento reproduzível, métricas centralizadas e null check de leakage.

Adapte `TARGET_COL`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES` e o caminho da
tabela (`data/gold/...` ou `data/bronze/...` em projetos simples) ao começar um
novo projeto a partir deste template.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ds_workflow import EXPERIMENTS_DIR
from ds_workflow.experiments import log_run
from ds_workflow.features import build_tabular_preprocessor


def evaluate_binary_predictions(
    y_true: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
    *,
    threshold: float = 0.50,
    prefix: str = "",
) -> dict[str, float]:
    """Ponto único de cálculo das métricas de classificação binária (evita divergência inline)."""
    y_true_arr = np.asarray(y_true)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)
    return {
        f"{prefix}roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        f"{prefix}pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        f"{prefix}f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
    }


def run_label_permutation_check(
    fit_and_score: Callable[[pd.Series], float],
    y: pd.Series | np.ndarray,
    *,
    max_null_roc_auc: float = 0.60,
    random_state: int = 42,
    raise_on_failure: bool = False,
) -> dict[str, Any]:
    """Sanity check contra leakage oculto: embaralha o alvo e mede o score do pipeline.

    Se o pipeline ainda pontuar alto (`> max_null_roc_auc`) com rótulos aleatórios,
    há vazamento no fluxo de split, seleção de features ou avaliação.
    """
    rng = np.random.default_rng(random_state)
    y_series = y if isinstance(y, pd.Series) else pd.Series(y)
    y_permuted = pd.Series(
        rng.permutation(y_series.to_numpy()),
        index=y_series.index,
        name=y_series.name,
    )
    null_score = float(fit_and_score(y_permuted))
    passed = bool(null_score <= max_null_roc_auc)
    result = {
        "null_roc_auc": round(null_score, 4),
        "max_null_roc_auc": max_null_roc_auc,
        "passed": passed,
        "random_state": random_state,
    }
    if not passed and raise_on_failure:
        raise RuntimeError(
            f"Leakage detectado no teste de permutação de rótulos: ROC-AUC={null_score:.4f} "
            f"excede o teto nulo de {max_null_roc_auc:.2f}."
        )
    return result


def train_binary_classification(
    df: pd.DataFrame,
    *,
    target_col: str,
    numeric_features: list[str],
    categorical_features: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
    runs_path: Path | None = None,
    predictions_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Executa baseline + modelo linear sem leakage e registra métricas em `runs.jsonl`."""
    all_features = numeric_features + categorical_features
    X = df[all_features].copy()
    y = df[target_col].copy()

    # 1. Split ANTES de qualquer imputação, scaling ou encoding
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    candidates = [
        ("dummy_baseline", DummyClassifier(strategy="most_frequent"), "Baseline majoritário"),
        (
            "logistic_regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
            "Modelo linear regularizado com class_weight='balanced'",
        ),
    ]

    records: list[dict[str, Any]] = []
    best_auc = -1.0
    best_name = ""
    best_probs = None

    for model_name, estimator, notes in candidates:
        pipe = Pipeline(
            steps=[
                ("preprocess", build_tabular_preprocessor(numeric_features, categorical_features)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)

        train_prob = pipe.predict_proba(X_train)[:, 1]
        val_prob = pipe.predict_proba(X_val)[:, 1]

        train_metrics = evaluate_binary_predictions(y_train, train_prob)
        val_metrics = evaluate_binary_predictions(y_val, val_prob, prefix="val_")
        metrics = {
            "train_roc_auc": train_metrics["roc_auc"],
            **val_metrics,
        }
        record = log_run(
            model=model_name,
            split=f"stratified_{int((1 - test_size) * 100)}_{int(test_size * 100)}_seed_{random_state}",
            split_role="validation",
            metrics=metrics,
            features=all_features,
            notes=notes,
            runs_path=runs_path,
        )
        records.append(record)

        if metrics["val_roc_auc"] > best_auc:
            best_auc = metrics["val_roc_auc"]
            best_name = model_name
            best_probs = val_prob

    if best_probs is not None:
        dest_preds = predictions_path or (EXPERIMENTS_DIR / "latest_val_predictions.parquet")
        dest_preds.parent.mkdir(parents=True, exist_ok=True)
        out = X_val.copy()
        out["y_true"] = y_val.values
        out["y_prob"] = best_probs
        out["model"] = best_name
        out.to_parquet(dest_preds, index=False)

    return records
