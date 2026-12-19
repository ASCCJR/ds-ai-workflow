"""Template de ETL determinístico (Medalhão leve: Bronze -> Silver -> Gold).

Regra de ouro:
- Bronze -> Silver: apenas limpeza determinística linha a linha (tipos, datas,
  padronização de texto, deduplicação). Sem imputação estatística global!
- Silver -> Gold: agregações point-in-time (sem olhar o futuro) no grão do
  problema.
- Em datasets simples de 1 único arquivo limpo, pule este módulo e leia direto
  de `data/bronze/`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ds_workflow import DATA_DIR


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza nomes de colunas para snake_case simples (determinístico)."""
    out = df.copy()
    out.columns = [
        str(col).strip().lower().replace(" ", "_").replace("-", "_")
        for col in out.columns
    ]
    return out


def build_silver(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza determinística linha a linha (personalize para o seu dataset)."""
    df = standardize_column_names(raw_df)
    # TODO: adicione conversões de tipo, datas e normalização de texto específicas do projeto.
    # IMPORTANTE: preserve nulos genuínos para imputação dentro do Pipeline após o split!
    return df.drop_duplicates().reset_index(drop=True)


def build_gold(silver_df: pd.DataFrame) -> pd.DataFrame:
    """Consolidação analítica/modelagem point-in-time (personalize para o seu dataset)."""
    # TODO: adicione agregações point-in-time ou features determinísticas por registro.
    return silver_df.copy()


def run_etl(bronze_path: Path, *, dataset_name: str = "dataset") -> tuple[Path, Path]:
    """Lê de `data/bronze/`, gera Silver e Gold em Parquet e retorna seus caminhos."""
    if not bronze_path.is_file():
        raise FileNotFoundError(f"Arquivo Bronze não encontrado: {bronze_path}")

    raw_df = (
        pd.read_parquet(bronze_path)
        if bronze_path.suffix.lower() == ".parquet"
        else pd.read_csv(bronze_path)
    )
    silver_df = build_silver(raw_df)
    gold_df = build_gold(silver_df)

    silver_path = DATA_DIR / "silver" / f"{dataset_name}_clean.parquet"
    gold_path = DATA_DIR / "gold" / f"{dataset_name}_modeling.parquet"
    silver_path.parent.mkdir(parents=True, exist_ok=True)
    gold_path.parent.mkdir(parents=True, exist_ok=True)

    silver_df.to_parquet(silver_path, index=False)
    gold_df.to_parquet(gold_path, index=False)

    print(
        f"ETL concluído | Bronze: {len(raw_df):,} -> Silver: {len(silver_df):,} "
        f"-> Gold: {len(gold_df):,} ({gold_df.shape[1]} colunas)"
    )
    return silver_path, gold_path
