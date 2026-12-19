"""Helpers de visualização no padrão 'pra IA ver': gráfico + descrição + tabela.

Todas as funções derivam a figura, o resumo textual calculado em execução e a
tabela da MESMA agregação, exibindo-os juntos na mesma célula do notebook para
que humanos vejam gráficos limpos e a IA audite os valores exatos via
`scripts/read_outputs.py` sem abrir imagens em base64.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _emit_markdown_and_table(description_md: str, table: pd.DataFrame) -> None:
    """Exibe descrição em Markdown + tabela legível tanto no notebook quanto no terminal."""
    try:
        from IPython.display import Markdown, display

        if "ipykernel" in __import__("sys").modules:
            display(Markdown(description_md))
            display(table)
            return
    except ImportError:
        pass

    print(description_md)
    print(table.to_string(index=False))


def plot_rate_by_category(
    df: pd.DataFrame,
    category_col: str,
    target_col: str,
    *,
    title: str | None = None,
) -> pd.DataFrame:
    """Plota taxa do evento por categoria acompanhada de descrição calculada e tabela."""
    valid = df[[category_col, target_col]].dropna()
    overall_rate = float(valid[target_col].mean()) * 100.0

    agg = (
        valid.groupby(category_col, observed=False)[target_col]
        .agg(n="count", eventos="sum", taxa="mean")
        .reset_index()
        .sort_values("taxa", ascending=False)
    )
    agg["taxa_%"] = (agg["taxa"] * 100.0).round(2)
    table = agg[[category_col, "n", "eventos", "taxa_%"]].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.barh(table[category_col].astype(str), table["taxa_%"], color="#2563EB")
    ax.axvline(overall_rate, color="#EF4444", linestyle="--", linewidth=1.5, label=f"Média geral ({overall_rate:.1f}%)")
    ax.invert_yaxis()
    ax.set_xlabel(f"Taxa de {target_col} (%)")
    ax.set_ylabel(category_col)
    ax.set_title(title or f"Taxa de {target_col} por {category_col} (n={len(valid):,})")
    ax.legend(loc="lower right")
    for bar, val in zip(bars, table["taxa_%"]):
        ax.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    plt.show()

    top = table.iloc[0]
    bottom = table.iloc[-1]
    gap = float(top["taxa_%"] - bottom["taxa_%"])
    desc = (
        f"**Descrição calculada ({category_col} vs. {target_col}):** "
        f"Em `n={len(valid):,}` registros válidos (taxa média geral de **{overall_rate:.2f}%**), "
        f"a maior taxa ocorre em **{top[category_col]}** ({top['taxa_%']:.2f}%, `n={int(top['n'])}`) "
        f"e a menor em **{bottom[category_col]}** ({bottom['taxa_%']:.2f}%, `n={int(bottom['n'])}`), "
        f"uma diferença absoluta de **{gap:.2f} p.p.**"
    )
    _emit_markdown_and_table(desc, table)
    return table


def plot_distribution_by_target(
    df: pd.DataFrame,
    numeric_col: str,
    target_col: str,
    *,
    unit: str = "",
    title: str | None = None,
) -> pd.DataFrame:
    """Plota distribuição de variável numérica separada pelo alvo + descrição + tabela."""
    missing_n = int(df[numeric_col].isna().sum())
    valid = df[[numeric_col, target_col]].dropna()

    summary_rows = []
    for cls in sorted(valid[target_col].unique()):
        vals = valid.loc[valid[target_col] == cls, numeric_col]
        summary_rows.append(
            {
                target_col: cls,
                "n": len(vals),
                "media": round(float(vals.mean()), 2),
                "mediana": round(float(vals.median()), 2),
                "p25": round(float(vals.quantile(0.25)), 2),
                "p75": round(float(vals.quantile(0.75)), 2),
            }
        )
    table = pd.DataFrame(summary_rows)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for cls, color in zip(sorted(valid[target_col].unique()), ("#0EA5E9", "#F97316")):
        vals = valid.loc[valid[target_col] == cls, numeric_col]
        ax.hist(vals, bins=20, alpha=0.55, density=True, label=f"{target_col}={cls} (mediana={vals.median():.1f})", color=color)
    unit_label = f" ({unit})" if unit else ""
    ax.set_xlabel(f"{numeric_col}{unit_label}")
    ax.set_ylabel("Densidade")
    ax.set_title(title or f"Distribuição de {numeric_col} por {target_col} (n={len(valid):,})")
    ax.legend()
    fig.tight_layout()
    plt.show()

    r0, r1 = table.iloc[0], table.iloc[-1]
    diff_med = float(r1["mediana"] - r0["mediana"])
    suffix = f" {unit}" if unit else ""
    desc = (
        f"**Descrição calculada ({numeric_col} por {target_col}):** "
        f"Base com `n={len(valid):,}` válidos (`{missing_n}` nulos omitidos no gráfico). "
        f"Mediana em `{target_col}={r0[target_col]}`: **{r0['mediana']:.2f}{suffix}** "
        f"(IQR {r0['p25']:.2f}–{r0['p75']:.2f}); em `{target_col}={r1[target_col]}`: "
        f"**{r1['mediana']:.2f}{suffix}** (IQR {r1['p25']:.2f}–{r1['p75']:.2f}), "
        f"diferença de **{diff_med:+.2f}{suffix}**."
    )
    _emit_markdown_and_table(desc, table)
    return table


def plot_roc_and_confusion(
    y_true: pd.Series | np.ndarray,
    y_prob: pd.Series | np.ndarray,
    *,
    model_name: str,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Plota curva ROC + matriz de confusão acompanhadas de métricas exatas e tabela."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_prob)
    y_hat = (y_p >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_t, y_p))
    pr_auc = float(average_precision_score(y_t, y_p))
    prec = float(precision_score(y_t, y_hat, zero_division=0))
    rec = float(recall_score(y_t, y_hat, zero_division=0))
    f1 = float(f1_score(y_t, y_hat, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_t, y_hat).ravel()

    fpr, tpr, _ = roc_curve(y_t, y_p)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    axes[0].plot(fpr, tpr, color="#2563EB", linewidth=2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", label="Aleatório (0.500)")
    axes[0].set_xlabel("Taxa de Falsos Positivos (FPR)")
    axes[0].set_ylabel("Taxa de Verdadeiros Positivos (TPR)")
    axes[0].set_title(f"Curva ROC — {model_name}")
    axes[0].legend(loc="lower right")

    cm = np.array([[tn, fp], [fn, tp]])
    axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks([0, 1], labels=["Prev 0", "Prev 1"])
    axes[1].set_yticks([0, 1], labels=["Real 0", "Real 1"])
    axes[1].set_title(f"Matriz de Confusão (limiar={threshold:.2f})")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12, fontweight="bold")

    fig.tight_layout()
    plt.show()

    table = pd.DataFrame(
        [
            {"metrica": "ROC-AUC", "valor": round(roc_auc, 4)},
            {"metrica": "PR-AUC", "valor": round(pr_auc, 4)},
            {"metrica": f"Precision (thr={threshold:.2f})", "valor": round(prec, 4)},
            {"metrica": f"Recall (thr={threshold:.2f})", "valor": round(rec, 4)},
            {"metrica": f"F1 (thr={threshold:.2f})", "valor": round(f1, 4)},
            {"metrica": "TN / FP / FN / TP", "valor": f"{tn} / {fp} / {fn} / {tp}"},
        ]
    )
    desc = (
        f"**Descrição calculada (avaliação `{model_name}`, n={len(y_t):,}, limiar={threshold:.2f}):** "
        f"ROC-AUC = **{roc_auc:.4f}**, PR-AUC = **{pr_auc:.4f}**, "
        f"Precision = **{prec:.4f}**, Recall = **{rec:.4f}**, F1 = **{f1:.4f}**. "
        f"Matriz de confusão: `TN={tn}`, `FP={fp}`, `FN={fn}`, `TP={tp}`."
    )
    _emit_markdown_and_table(desc, table)
    return table
