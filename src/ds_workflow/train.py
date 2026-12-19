"""Template de treinamento reproduzível com log em `experiments/runs.jsonl`.

Adapte `TARGET_COL`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES` e o caminho da
tabela (`data/gold/...` ou `data/bronze/...` em projetos simples) ao começar um
novo projeto a partir deste template.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from ds_workflow import EXPERIMENTS_DIR
from ds_workflow.experiments import log_run
from ds_workflow.features import build_tabular_preprocessor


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
) -> list[dict]:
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

    records: list[dict] = []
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
        val_pred = pipe.predict(X_val)

        metrics = {
            "train_roc_auc": float(roc_auc_score(y_train, train_prob)),
            "val_roc_auc": float(roc_auc_score(y_val, val_prob)),
            "val_pr_auc": float(average_precision_score(y_val, val_prob)),
            "val_f1": float(f1_score(y_val, val_pred, zero_division=0)),
        }
        record = log_run(
            model=model_name,
            split=f"stratified_{int((1 - test_size) * 100)}_{int(test_size * 100)}_seed_{random_state}",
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
