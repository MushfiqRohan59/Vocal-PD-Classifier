from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _safe_float(value: Any) -> float | None:
    """
    Convert numeric-like values to float while preserving missing values as None.
    """
    if value is None:
        return None
    try:
        value = float(value)
    except Exception:
        return None

    if np.isnan(value) or np.isinf(value):
        return None
    return value


def _format_metric(value: float | None) -> str:
    """
    Format a metric for terminal printing.
    """
    if value is None:
        return "n/a"
    return f"{value:.4f}"


def _candidate_thresholds(y_prob: np.ndarray) -> np.ndarray:
    """
    Build a compact but reliable threshold search grid from predicted probabilities.

    Why this is done
    ----------------
    Searching only a fixed evenly spaced grid can miss useful operating points on
    tiny datasets. Searching every unique probability is more faithful to the
    data while still being inexpensive at this scale.
    """
    y_prob = np.asarray(y_prob, dtype=float).ravel()

    if y_prob.size == 0:
        return np.asarray([0.5], dtype=float)

    unique_probs = np.unique(np.clip(y_prob, 0.0, 1.0))
    base_grid = np.linspace(0.0, 1.0, 201, dtype=float)

    thresholds = np.unique(
        np.concatenate(
            [
                np.asarray([0.0, 0.5, 1.0], dtype=float),
                unique_probs,
                base_grid,
            ]
        )
    )
    thresholds = np.clip(thresholds, 0.0, 1.0)
    return thresholds


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float | int | None]:
    """
    Compute binary classification metrics at a specified threshold.

    Warning cleanup
    ---------------
    Precision/recall/f-score warnings usually appear when one class is missing
    from the predictions. Those warnings are avoided by using explicit
    `zero_division=0` handling.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    threshold = float(threshold)

    if len(y_true) != len(y_prob):
        raise ValueError(
            f"y_true and y_prob length mismatch: {len(y_true)} vs {len(y_prob)}"
        )

    y_pred = (y_prob >= threshold).astype(int)

    # Confusion matrix is forced to binary label order.
    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = None
    if (tn + fp) > 0:
        specificity = float(tn / (tn + fp))

    roc_auc = None
    unique_classes = np.unique(y_true)
    if len(unique_classes) == 2:
        try:
            roc_auc = _safe_float(roc_auc_score(y_true, y_prob))
        except Exception:
            roc_auc = None

    accuracy = _safe_float(accuracy_score(y_true, y_pred))
    precision = _safe_float(
        precision_score(y_true, y_pred, zero_division=0)
    )
    recall = _safe_float(
        recall_score(y_true, y_pred, zero_division=0)
    )
    f1 = _safe_float(
        f1_score(y_true, y_pred, zero_division=0)
    )
    f2 = _safe_float(
        fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)
    )

    balanced_accuracy = None
    if specificity is not None and recall is not None:
        balanced_accuracy = float((specificity + recall) / 2.0)

    return {
        "threshold": float(threshold),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "f2": f2,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_auc,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n_items": int(len(y_true)),
    }


# ---------------------------------------------------------------------------
# Threshold policies
# ---------------------------------------------------------------------------

def find_default_threshold() -> dict[str, Any]:
    """
    Return the standard default threshold payload.
    """
    return {
        "threshold": 0.5,
        "reason": "Standard 0.50 decision boundary",
    }


def find_screening_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    specificity_floor: float = 0.25,
) -> dict[str, Any]:
    """
    Find a screening-oriented threshold.

    Policy
    ------
    1. Prefer thresholds that satisfy the specificity floor.
    2. Among those, maximize F2.
    3. Break ties by higher recall, then higher ROC-independent balanced accuracy,
       then lower threshold to remain slightly more screening-oriented.

    Fallback
    --------
    If no threshold satisfies the specificity floor, the best overall F2 is used.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()

    thresholds = _candidate_thresholds(y_prob)
    rows: list[dict[str, Any]] = []

    for thr in thresholds:
        metrics = compute_metrics_at_threshold(y_true, y_prob, float(thr))
        metrics["meets_specificity_floor"] = (
            metrics["specificity"] is not None
            and metrics["specificity"] >= float(specificity_floor)
        )
        rows.append(metrics)

    df = np_to_df(rows)

    df_meets = df[df["meets_specificity_floor"] == True].copy()
    if not df_meets.empty:
        df_meets = df_meets.sort_values(
            by=["f2", "recall", "balanced_accuracy", "threshold"],
            ascending=[False, False, False, True],
            ignore_index=True,
        )
        best = df_meets.iloc[0].to_dict()
        reason = (
            f"Highest F2 among thresholds with specificity >= {specificity_floor:.2f}"
        )
        return {
            "threshold": float(best["threshold"]),
            "reason": reason,
            "metrics": best,
        }

    df = df.sort_values(
        by=["f2", "recall", "balanced_accuracy", "threshold"],
        ascending=[False, False, False, True],
        ignore_index=True,
    )
    best = df.iloc[0].to_dict()
    reason = (
        "No threshold satisfied the screening specificity floor; "
        "selected highest overall F2."
    )
    return {
        "threshold": float(best["threshold"]),
        "reason": reason,
        "metrics": best,
    }


def find_balanced_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """
    Find a balanced operating threshold.

    Policy
    ------
    1. Maximize balanced accuracy.
    2. Break ties by higher F1.
    3. Break remaining ties by threshold closest to 0.5.

    Why balanced accuracy is used
    -----------------------------
    Balanced accuracy is easier to interpret than raw accuracy when the
    operating point shifts sensitivity and specificity.
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()

    thresholds = _candidate_thresholds(y_prob)
    rows: list[dict[str, Any]] = []

    for thr in thresholds:
        metrics = compute_metrics_at_threshold(y_true, y_prob, float(thr))
        distance_to_mid = abs(float(thr) - 0.5)
        metrics["distance_to_mid"] = float(distance_to_mid)
        rows.append(metrics)

    df = np_to_df(rows).sort_values(
        by=["balanced_accuracy", "f1", "distance_to_mid"],
        ascending=[False, False, True],
        ignore_index=True,
    )
    best = df.iloc[0].to_dict()

    return {
        "threshold": float(best["threshold"]),
        "reason": "Highest balanced accuracy, then highest F1, then closest to 0.50",
        "metrics": best,
    }


def compute_all_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    specificity_floor: float = 0.25,
) -> dict[str, dict[str, Any]]:
    """
    Compute threshold payloads for default, screening, and balanced modes.

    Returns
    -------
    dict
        A structured mapping containing:
        - threshold
        - reason
        - metrics
    """
    y_true = np.asarray(y_true, dtype=int).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()

    default_info = find_default_threshold()
    default_metrics = compute_metrics_at_threshold(
        y_true=y_true,
        y_prob=y_prob,
        threshold=default_info["threshold"],
    )

    screening_info = find_screening_threshold(
        y_true=y_true,
        y_prob=y_prob,
        specificity_floor=specificity_floor,
    )

    balanced_info = find_balanced_threshold(
        y_true=y_true,
        y_prob=y_prob,
    )

    return {
        "default": {
            "threshold": float(default_info["threshold"]),
            "reason": default_info["reason"],
            "metrics": default_metrics,
        },
        "screening": {
            "threshold": float(screening_info["threshold"]),
            "reason": screening_info["reason"],
            "metrics": screening_info["metrics"],
        },
        "balanced": {
            "threshold": float(balanced_info["threshold"]),
            "reason": balanced_info["reason"],
            "metrics": balanced_info["metrics"],
        },
    }


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def np_to_df(rows: list[dict[str, Any]]):
    """
    Create a DataFrame from metric rows with predictable numeric coercion.
    """
    import pandas as pd

    df = pd.DataFrame(rows)

    numeric_cols = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "f2",
        "specificity",
        "balanced_accuracy",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
        "n_items",
        "distance_to_mid",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def print_threshold_table(
    model_name: str,
    threshold_results: dict[str, dict[str, Any]],
    dataset_label: str,
) -> None:
    """
    Print threshold metrics in a structured terminal table.

    Supported input formats
    -----------------------
    This works both for:
    - `compute_all_thresholds(...)` output
    - test result payloads of the shape:
        {
          "default": {"threshold": ..., "metrics": ..., "reason": ...},
          ...
        }
    """
    dataset_label = str(dataset_label).upper()

    print("\n" + "-" * 90)
    print(f"{dataset_label} THRESHOLD SUMMARY -> {model_name}")
    print("-" * 90)

    rows = []
    for mode_name in ["default", "screening", "balanced"]:
        if mode_name not in threshold_results:
            continue

        entry = threshold_results[mode_name]
        metrics = entry.get("metrics", {})
        rows.append(
            {
                "mode": mode_name,
                "threshold": _safe_float(entry.get("threshold")),
                "roc_auc": _safe_float(metrics.get("roc_auc")),
                "accuracy": _safe_float(metrics.get("accuracy")),
                "precision": _safe_float(metrics.get("precision")),
                "recall": _safe_float(metrics.get("recall")),
                "f1": _safe_float(metrics.get("f1")),
                "f2": _safe_float(metrics.get("f2")),
                "specificity": _safe_float(metrics.get("specificity")),
                "balanced_accuracy": _safe_float(metrics.get("balanced_accuracy")),
                "reason": entry.get("reason", ""),
            }
        )

    for row in rows:
        print(
            f"[{row['mode']:<10}] "
            f"thr={_format_metric(row['threshold'])} | "
            f"AUC={_format_metric(row['roc_auc'])} | "
            f"Acc={_format_metric(row['accuracy'])} | "
            f"Prec={_format_metric(row['precision'])} | "
            f"Rec={_format_metric(row['recall'])} | "
            f"F1={_format_metric(row['f1'])} | "
            f"F2={_format_metric(row['f2'])} | "
            f"Spec={_format_metric(row['specificity'])} | "
            f"BalAcc={_format_metric(row['balanced_accuracy'])}"
        )
        if row["reason"]:
            print(f"  reason: {row['reason']}")