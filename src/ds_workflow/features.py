"""Pré-processamento tabular sklearn sem data leakage.

Todas as transformações que aprendem estatísticas dos dados (imputação por
mediana/moda, StandardScaler, OneHotEncoder) ficam encapsuladas em Pipeline
e são ajustadas (`fit`) exclusivamente no conjunto de treino, após o split.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_tabular_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    *,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Constrói ColumnTransformer genérico para dados tabulares sem leakage."""
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    transformers = []
    if numeric_features:
        transformers.append(("num", Pipeline(steps=num_steps), numeric_features))
    if categorical_features:
        transformers.append(("cat", Pipeline(steps=cat_steps), categorical_features))

    if not transformers:
        raise ValueError("Informe ao menos uma coluna em numeric_features ou categorical_features.")

    return ColumnTransformer(transformers=transformers, remainder="drop")
