from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .grid_config import POS_LABEL, THRESHOLD_SELECTION_METRIC, specificity_score_binary


def get_positive_class_scores(model, X, pos_label: int = POS_LABEL) -> tuple[np.ndarray, str]:
    """
    Return continuous scores aligned to the chosen positive class.

    Preference order:
    1) predict_proba -> probability for the positive class
    2) decision_function -> signed score where larger means more positive
    3) predict -> hard labels as a last-resort fallback

    Returns:
        scores: continuous or pseudo-continuous values
        score_type: one of {"predict_proba", "decision_function", "predict"}

    This helper is central to keeping threshold logic consistent across model
    families. It also handles class-order alignment so the returned score always
    increases with the likelihood of the chosen positive label.
    """
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        classes = getattr(model, "classes_", None)

        if classes is None:
            # This fallback is rarely needed, but it preserves compatibility
            # with estimators that expose probabilities without classes_.
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return np.asarray(proba[:, 1], dtype=float), "predict_proba"
            return np.asarray(proba, dtype=float).ravel(), "predict_proba"

        classes = list(classes)
        if pos_label not in classes:
            raise ValueError(f"pos_label={pos_label} not found in model.classes_={classes}")

        pos_idx = classes.index(pos_label)
        return np.asarray(proba[:, pos_idx], dtype=float), "predict_proba"

    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X))

        # Binary classification is expected here. If a non-1D output appears,
        # the safest fallback is the model's direct prediction output.
        if scores.ndim != 1:
            return np.asarray(model.predict(X), dtype=float), "predict"

        classes = getattr(model, "classes_", None)
        if classes is not None and len(classes) == 2:
            classes = list(classes)

            # sklearn binary decision_function is aligned to classes_[1].
            # If the positive class is in position 0, the sign must be flipped
            # so that larger values still indicate a stronger positive signal.
            if classes[1] == pos_label:
                return scores.astype(float), "decision_function"
            if classes[0] == pos_label:
                return (-scores).astype(float), "decision_function"

        return scores.astype(float), "decision_function"

    return np.asarray(model.predict(X), dtype=float), "predict"


def predict_with_threshold(
    y_scores: Sequence[float],
    threshold: float,
    pos_label: int = POS_LABEL,
    neg_label: int = 0,
) -> np.ndarray:
    """
    Convert continuous scores into class labels using a threshold.

    The returned prediction is the positive class when score >= threshold.
    """
    y_scores = np.asarray(y_scores, dtype=float)
    return np.where(y_scores >= float(threshold), pos_label, neg_label)


def evaluate_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_scores: Sequence[float] | None = None,
    pos_label: int = POS_LABEL,
) -> dict[str, float | int]:
    """
    Evaluate binary predictions and optional continuous scores.

    Returned metrics include:
    - accuracy
    - precision
    - recall
    - f1
    - f2
    - specificity
    - confusion-matrix counts
    - roc_auc when continuous scores are available
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    y_true_bin = (y_true == pos_label).astype(int)
    y_pred_bin = (y_pred == pos_label).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()

    out: dict[str, float | int] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, pos_label=pos_label, zero_division=0)),
        "specificity": float(specificity_score_binary(y_true, y_pred, pos_label=pos_label)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if y_scores is not None and len(np.unique(y_true_bin)) > 1:
        try:
            out["roc_auc"] = float(roc_auc_score(y_true_bin, np.asarray(y_scores, dtype=float)))
        except Exception:
            out["roc_auc"] = float("nan")
    else:
        out["roc_auc"] = float("nan")

    return out


def get_candidate_thresholds(
    y_scores: Sequence[float],
    score_type: str,
    *,
    grid_min: float = 0.05,
    grid_max: float = 0.95,
    step: float = 0.01,
    quantiles_for_margin_scores: int = 101,
) -> np.ndarray:
    """
    Build candidate thresholds appropriate to the available score type.

    For predict_proba:
        A fixed probability grid is appropriate and interpretable.

    For decision_function:
        Score scale is model-dependent, so candidate thresholds are drawn from
        score quantiles and always include 0.0, which is the natural default for
        many margin-based binary classifiers.

    For predict:
        Thresholding is not meaningful because only hard labels are available.
        An empty array is returned in that case.
    """
    y_scores = np.asarray(y_scores, dtype=float)

    if score_type == "predict_proba":
        thresholds = np.arange(grid_min, grid_max + (step / 2.0), step, dtype=float)
        thresholds = np.clip(thresholds, 0.0, 1.0)
        return np.unique(np.round(thresholds, 6))

    if score_type == "decision_function":
        if y_scores.size == 0:
            return np.array([], dtype=float)

        quantiles = np.linspace(0.0, 1.0, quantiles_for_margin_scores)
        thresholds = np.quantile(y_scores, quantiles)
        thresholds = np.append(thresholds, 0.0)
        return np.unique(np.round(thresholds.astype(float), 6))

    return np.array([], dtype=float)


def threshold_sweep_from_scores(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    thresholds: Iterable[float],
    *,
    pos_label: int = POS_LABEL,
    neg_label: int = 0,
) -> pd.DataFrame:
    """
    Evaluate a sequence of thresholds against one set of scores.

    The returned dataframe is intentionally wide because it is useful both for
    model metadata and for later analysis.
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores, dtype=float)

    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        y_pred = predict_with_threshold(
            y_scores=y_scores,
            threshold=float(threshold),
            pos_label=pos_label,
            neg_label=neg_label,
        )
        metrics = evaluate_predictions(
            y_true=y_true,
            y_pred=y_pred,
            y_scores=y_scores,
            pos_label=pos_label,
        )
        metrics["threshold"] = float(threshold)
        rows.append(metrics)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    preferred_cols = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "f2",
        "specificity",
        "roc_auc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    cols = [c for c in preferred_cols if c in df.columns] + [c for c in df.columns if c not in preferred_cols]
    return df[cols]


def select_best_threshold_from_scores(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    *,
    score_type: str,
    metric: str = THRESHOLD_SELECTION_METRIC,
    pos_label: int = POS_LABEL,
    neg_label: int = 0,
    candidate_thresholds: Sequence[float] | None = None,
) -> tuple[float | None, pd.DataFrame]:
    """
    Select the best threshold for one score vector.

    Returns:
        selected_threshold:
            float when thresholding is meaningful, otherwise None

        sweep_df:
            dataframe with metrics for all evaluated thresholds

    Selection policy:
    - primary sort: chosen metric
    - tie-break 1: recall
    - tie-break 2: precision
    - tie-break 3: accuracy
    - tie-break 4: smallest threshold

    The final tie-break intentionally favors a lower threshold. On small datasets,
    this is often a safer choice when the primary metric is tied and recall is
    operationally important.
    """
    if score_type == "predict":
        # No threshold search is possible when only hard labels are available.
        return None, pd.DataFrame()

    if candidate_thresholds is None:
        candidate_thresholds = get_candidate_thresholds(y_scores=y_scores, score_type=score_type)

    sweep_df = threshold_sweep_from_scores(
        y_true=y_true,
        y_scores=y_scores,
        thresholds=candidate_thresholds,
        pos_label=pos_label,
        neg_label=neg_label,
    )

    if sweep_df.empty:
        return None, sweep_df

    if metric not in sweep_df.columns:
        raise KeyError(
            f"Unknown threshold metric '{metric}'. "
            f"Available columns: {list(sweep_df.columns)}"
        )

    sort_cols = [metric]
    ascending = [False]

    for tie_col in ("recall", "precision", "accuracy"):
        if tie_col in sweep_df.columns and tie_col not in sort_cols:
            sort_cols.append(tie_col)
            ascending.append(False)

    sort_cols.append("threshold")
    ascending.append(True)

    best_row = sweep_df.sort_values(by=sort_cols, ascending=ascending).iloc[0]
    return float(best_row["threshold"]), sweep_df


def select_best_threshold_for_model(
    model,
    X,
    y_true: Sequence[int],
    *,
    metric: str = THRESHOLD_SELECTION_METRIC,
    pos_label: int = POS_LABEL,
    neg_label: int = 0,
    candidate_thresholds: Sequence[float] | None = None,
) -> tuple[float | None, str, pd.DataFrame]:
    """
    End-to-end threshold selection directly from a fitted model and feature matrix.

    Returns:
        selected_threshold
        score_type
        sweep_df
    """
    y_scores, score_type = get_positive_class_scores(model=model, X=X, pos_label=pos_label)
    selected_threshold, sweep_df = select_best_threshold_from_scores(
        y_true=y_true,
        y_scores=y_scores,
        score_type=score_type,
        metric=metric,
        pos_label=pos_label,
        neg_label=neg_label,
        candidate_thresholds=candidate_thresholds,
    )
    return selected_threshold, score_type, sweep_df


def apply_model_threshold(
    model,
    X,
    *,
    threshold: float | None,
    pos_label: int = POS_LABEL,
    neg_label: int = 0,
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Produce predictions using a stored threshold when possible.

    Behavior:
    - predict_proba: applies the provided threshold
    - decision_function: applies the provided threshold if present, otherwise 0.0
    - predict: falls back to model.predict()

    Returns:
        y_pred
        y_scores
        score_type
    """
    y_scores, score_type = get_positive_class_scores(model=model, X=X, pos_label=pos_label)

    if score_type == "predict_proba":
        used_threshold = 0.5 if threshold is None else float(threshold)
        y_pred = predict_with_threshold(
            y_scores=y_scores,
            threshold=used_threshold,
            pos_label=pos_label,
            neg_label=neg_label,
        )
        return y_pred, y_scores, score_type

    if score_type == "decision_function":
        used_threshold = 0.0 if threshold is None else float(threshold)
        y_pred = predict_with_threshold(
            y_scores=y_scores,
            threshold=used_threshold,
            pos_label=pos_label,
            neg_label=neg_label,
        )
        return y_pred, y_scores, score_type

    return np.asarray(model.predict(X)), y_scores, score_type


def evaluate_model_with_threshold(
    model,
    X,
    y_true: Sequence[int],
    *,
    threshold: float | None,
    pos_label: int = POS_LABEL,
    neg_label: int = 0,
) -> dict[str, float | int | None | str]:
    """
    Evaluate a fitted model using a stored threshold policy.

    This helper is intended for consistent downstream reporting after threshold
    selection has already been completed.
    """
    y_pred, y_scores, score_type = apply_model_threshold(
        model=model,
        X=X,
        threshold=threshold,
        pos_label=pos_label,
        neg_label=neg_label,
    )

    metrics = evaluate_predictions(
        y_true=y_true,
        y_pred=y_pred,
        y_scores=y_scores,
        pos_label=pos_label,
    )

    metrics["threshold_used"] = None if threshold is None else float(threshold)
    metrics["score_type"] = score_type
    return metrics