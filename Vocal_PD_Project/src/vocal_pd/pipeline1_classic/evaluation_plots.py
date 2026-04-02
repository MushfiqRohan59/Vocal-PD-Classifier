from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def _ensure_parent_dir(path: Path) -> None:
    """
    Create the parent directory for a target file when needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)


def build_confusion_matrix_df(
    y_true: Sequence[int] | pd.Series | np.ndarray,
    y_pred: Sequence[int] | pd.Series | np.ndarray,
    class_names: tuple[str, str] = ("Control", "PD"),
) -> pd.DataFrame:
    """
    Build a labeled confusion matrix dataframe.

    Rows represent true labels and columns represent predicted labels.
    """
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    row_names = [f"True {class_names[0]}", f"True {class_names[1]}"]
    col_names = [f"Pred {class_names[0]}", f"Pred {class_names[1]}"]

    return pd.DataFrame(cm, index=row_names, columns=col_names)


def print_confusion_matrix_to_terminal(
    y_true: Sequence[int] | pd.Series | np.ndarray,
    y_pred: Sequence[int] | pd.Series | np.ndarray,
    header: str,
    class_names: tuple[str, str] = ("Control", "PD"),
) -> None:
    """
    Print a labeled confusion matrix to the terminal.
    """
    cm_df = build_confusion_matrix_df(
        y_true=y_true,
        y_pred=y_pred,
        class_names=class_names,
    )

    print(header)
    print(cm_df.to_string())
    print("")


def save_confusion_matrix_plot(
    y_true: Sequence[int] | pd.Series | np.ndarray,
    y_pred: Sequence[int] | pd.Series | np.ndarray,
    output_path: Path,
    title: str,
    class_names: tuple[str, str] = ("Control", "PD"),
) -> Path:
    """
    Save a confusion matrix diagram with explicit true/predicted labels.
    """
    _ensure_parent_dir(output_path)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, aspect="auto")

    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(class_names)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(class_names)

    max_val = float(np.max(cm)) if cm.size else 0.0
    threshold = max_val / 2.0 if max_val > 0 else 0.0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = int(cm[i, j])
            text_color = "white" if value > threshold else "black"
            ax.text(
                j,
                i,
                str(value),
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return output_path


def _select_top_features_for_correlation(
    X_full: pd.DataFrame,
    feature_importance_df: pd.DataFrame,
    max_features: int = 15,
) -> list[str]:
    """
    Select the top SHAP-ranked features that are present in X_full.
    """
    if feature_importance_df.empty:
        raise ValueError("feature_importance_df is empty; cannot build correlation heatmap.")

    if "feature" not in feature_importance_df.columns:
        raise KeyError("feature_importance_df must contain a 'feature' column.")

    top_features = [
        f
        for f in feature_importance_df["feature"].head(max_features).tolist()
        if f in X_full.columns
    ]

    if len(top_features) == 0:
        raise ValueError("No top features from feature_importance_df were found in X_full.")

    return top_features


def _build_top_feature_correlation_df(
    X_full: pd.DataFrame,
    top_features: list[str],
) -> pd.DataFrame:
    """
    Build a Pearson correlation matrix for the selected top features.
    """
    X_num = X_full[top_features].apply(pd.to_numeric, errors="coerce").copy()

    # Constant columns can produce all-NaN correlations. Keeping them is fine,
    # but NaNs are replaced with 0.0 for a readable plotted matrix.
    corr_df = X_num.corr(method="pearson")
    corr_df = corr_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return corr_df


def save_top_feature_heatmap(
    X_full: pd.DataFrame,
    feature_importance_df: pd.DataFrame,
    output_path: Path,
    title: str,
    y_true: Sequence[int] | pd.Series | np.ndarray | None = None,
    y_score: Sequence[float] | pd.Series | np.ndarray | None = None,
    max_features: int = 15,
) -> Path:
    """
    Save an annotated Pearson correlation heatmap for the top SHAP-ranked
    features.

    The function name is kept unchanged for backward compatibility with the
    existing trainer and runner code.

    Additional side effect:
    A CSV file containing the same correlation matrix is saved next to the plot.
    """
    _ensure_parent_dir(output_path)

    top_features = _select_top_features_for_correlation(
        X_full=X_full,
        feature_importance_df=feature_importance_df,
        max_features=max_features,
    )
    corr_df = _build_top_feature_correlation_df(
        X_full=X_full,
        top_features=top_features,
    )

    # Save raw numeric matrix beside the plot for later inspection or frontend use.
    corr_csv_path = output_path.with_suffix(".csv")
    corr_df.to_csv(corr_csv_path, index=True)

    n_features = len(top_features)
    fig_size = max(8.0, 0.8 * n_features)

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(corr_df.to_numpy(dtype=float), vmin=-1.0, vmax=1.0, aspect="equal")

    ax.set_title(title)
    ax.set_xlabel("Top SHAP-ranked features")
    ax.set_ylabel("Top SHAP-ranked features")

    ax.set_xticks(np.arange(n_features))
    ax.set_yticks(np.arange(n_features))
    ax.set_xticklabels(top_features, rotation=45, ha="right")
    ax.set_yticklabels(top_features)

    # Add correlation values into every cell.
    values = corr_df.to_numpy(dtype=float)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = float(values[i, j])
            text_color = "white" if abs(val) >= 0.50 else "black"
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return output_path


def save_metrics_json(metrics: dict, output_path: Path) -> Path:
    """
    Save a metrics dictionary as JSON.

    This helper is useful for per-model evaluation artifacts.
    """
    _ensure_parent_dir(output_path)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return output_path