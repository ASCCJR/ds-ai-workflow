"""Registro estruturado de experimentos e guards de rigor experimental."""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from ds_workflow import EXPERIMENTS_DIR

SplitRole = Literal["cv", "validation", "held_out"]
VALID_SPLIT_ROLES: tuple[SplitRole, ...] = ("cv", "validation", "held_out")


def _count_held_out_runs(runs_path: Path) -> int:
    """Conta quantas rodadas com `split_role == 'held_out'` já existem no arquivo."""
    if not runs_path.is_file():
        return 0
    count = 0
    for line in runs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if record.get("split_role") == "held_out":
            count += 1
    return count


def log_run(
    *,
    model: str,
    split: str,
    metrics: dict[str, float],
    split_role: SplitRole = "validation",
    params: dict[str, Any] | None = None,
    features: list[str] | None = None,
    notes: str = "",
    runs_path: Path | None = None,
    max_held_out_accesses: int = 1,
    strict_held_out: bool = False,
) -> dict[str, Any]:
    """Anexa uma rodada de experimento (1 linha JSON) em `experiments/runs.jsonl`.

    Monitora acessos ao conjunto `held_out`: ao exceder `max_held_out_accesses`,
    emite `UserWarning` (ou levanta `RuntimeError` quando `strict_held_out=True`).
    """
    if split_role not in VALID_SPLIT_ROLES:
        raise ValueError(
            f"split_role inválido: {split_role!r}. Use um de {VALID_SPLIT_ROLES}."
        )
    if max_held_out_accesses < 1:
        raise ValueError("max_held_out_accesses deve ser >= 1.")

    dest = runs_path or (EXPERIMENTS_DIR / "runs.jsonl")
    dest.parent.mkdir(parents=True, exist_ok=True)

    held_out_access_index: int | None = None
    if split_role == "held_out":
        held_out_access_index = _count_held_out_runs(dest) + 1
        if held_out_access_index > max_held_out_accesses:
            msg = (
                f"Acesso #{held_out_access_index} ao split 'held_out' excede o orçamento de "
                f"{max_held_out_accesses} avaliação(ões) em '{dest}'. Evite iterar sobre o "
                "conjunto de teste final."
            )
            if strict_held_out:
                raise RuntimeError(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

    record: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "split": split,
        "split_role": split_role,
        "n_features": len(features) if features is not None else None,
        "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
        "params": params or {},
        "notes": notes,
    }
    if held_out_access_index is not None:
        record["held_out_access_index"] = held_out_access_index

    with dest.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_runs(runs_path: Path | None = None) -> pd.DataFrame:
    """Lê `experiments/runs.jsonl` em um DataFrame pronto para comparação e gráficos."""
    src = runs_path or (EXPERIMENTS_DIR / "runs.jsonl")
    if not src.is_file():
        return pd.DataFrame()

    rows = [
        json.loads(line)
        for line in src.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        return pd.DataFrame()
    return pd.json_normalize(rows, sep="_")


def assert_no_group_leakage(
    train_groups: Iterable[Any],
    val_groups: Iterable[Any],
    *,
    entity_name: str = "entidade",
) -> None:
    """Falha com `ValueError` se qualquer entidade aparecer em treino e validação/teste."""
    train_set = set(pd.Series(list(train_groups)).dropna().tolist())
    val_set = set(pd.Series(list(val_groups)).dropna().tolist())
    overlap = train_set & val_set
    if overlap:
        examples = sorted(overlap, key=str)[:5]
        raise ValueError(
            f"Group leakage detectado: {len(overlap)} {entity_name}(s) cruzam treino e "
            f"validação/teste (ex.: {examples}). Use GroupKFold/StratifiedGroupKFold."
        )


def compare_paired_scores(
    scores_a: Iterable[float],
    scores_b: Iterable[float],
    *,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Compara dois modelos pareados nos mesmos folds/seeds (`B - A`) com IC via t de Student.

    Classifica explicitamente como `'noise'` qualquer diferença cujo intervalo cruze zero.
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence deve estar entre 0 e 1 (ex.: 0.95).")

    arr_a = np.asarray(list(scores_a), dtype=float)
    arr_b = np.asarray(list(scores_b), dtype=float)
    if arr_a.shape != arr_b.shape or arr_a.ndim != 1:
        raise ValueError("scores_a e scores_b devem ser vetores 1D com o mesmo tamanho.")
    n = len(arr_a)
    if n < 2:
        raise ValueError("São necessários pelo menos 2 pares (folds/seeds) para o intervalo.")

    diffs = arr_b - arr_a
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    se_diff = std_diff / math.sqrt(n)

    if se_diff == 0.0:
        ci_low = mean_diff
        ci_high = mean_diff
    else:
        t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, df=n - 1))
        half_width = t_crit * se_diff
        ci_low = mean_diff - half_width
        ci_high = mean_diff + half_width

    crosses_zero = bool(ci_low <= 0.0 <= ci_high)
    if crosses_zero:
        verdict = "noise"
    elif mean_diff > 0.0:
        verdict = "confirmed_gain"
    else:
        verdict = "confirmed_loss"

    return {
        "n_pairs": n,
        "confidence": confidence,
        "mean_diff": round(mean_diff, 6),
        "std_diff": round(std_diff, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "crosses_zero": crosses_zero,
        "verdict": verdict,
    }
