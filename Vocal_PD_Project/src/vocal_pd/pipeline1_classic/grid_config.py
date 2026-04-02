from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)

POS_LABEL = 1
PRIMARY_REFIT_METRIC = "roc_auc"
THRESHOLD_SELECTION_METRIC = "f2"

# ---------------------------------------------------------------------
# Low-variance filtering
# ---------------------------------------------------------------------
# A threshold of 0.0 removes only constant features after imputation.
LOW_VARIANCE_THRESHOLD = 0.0


def specificity_score_binary(y_true, y_pred) -> float:
    """
    Compute specificity for binary classification.

    Specificity is defined as:
        TN / (TN + FP)

    If there are no negative samples, NaN is returned.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    negative_mask = y_true == 0
    n_negative = int(np.sum(negative_mask))
    if n_negative == 0:
        return float("nan")

    true_negative = int(np.sum((y_true == 0) & (y_pred == 0)))
    return float(true_negative / n_negative)


SCORING = {
    "roc_auc": "roc_auc",
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "specificity": make_scorer(specificity_score_binary),
}

# A separate scorer is useful for explicit threshold-policy reporting later.
SCORING["balanced_recall"] = make_scorer(
    recall_score,
    pos_label=POS_LABEL,
    zero_division=0,
)


@dataclass(frozen=True)
class SmallDataCVConfig:
    """
    Cross-validation settings tuned for a small binary classification dataset.
    """
    outer_splits: int = 5
    inner_splits: int = 5
    shuffle: bool = True
    random_state: int = 42


SMALL_DATA_CV = SmallDataCVConfig()


PARAM_GRIDS: dict[str, list[dict]] = {
    "LogReg": [
        {
            # Pure L2 regularization
            "clf__C": [0.01, 0.1, 1.0, 10.0],
            "clf__l1_ratio": [0.0],
            "clf__solver": ["lbfgs", "liblinear"],
            "clf__max_iter": [3000],
        },
        {
            # Pure L1 regularization
            "clf__C": [0.01, 0.1, 1.0, 10.0],
            "clf__l1_ratio": [1.0],
            "clf__solver": ["liblinear"],
            "clf__max_iter": [3000],
        },
    ],
    "SVM_RBF": [
        {
            "clf__C": [0.1, 1.0, 10.0],
            "clf__gamma": ["scale", 0.01, 0.1],
        }
    ],
    "RandomForest": [
        {
            "clf__n_estimators": [100, 300],
            "clf__max_depth": [None, 3, 5],
            "clf__min_samples_split": [2, 5],
            "clf__min_samples_leaf": [1, 2, 4],
        }
    ],
    "XGBoost": [
        {
            "clf__n_estimators": [100, 300],
            "clf__max_depth": [2, 3, 5],
            "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
            "clf__subsample": [0.7, 0.9],
            "clf__colsample_bytree": [0.7, 0.9],
            "clf__reg_alpha": [0.0, 0.1],
            "clf__reg_lambda": [1.0, 5.0],
        }
    ],
}


def get_param_grid(model_name: str) -> list[dict]:
    """
    Return the parameter grid for one model.

    A KeyError is raised if the model name is unknown.
    """
    if model_name not in PARAM_GRIDS:
        raise KeyError(
            f"Unknown model_name='{model_name}'. "
            f"Available model names: {list(PARAM_GRIDS.keys())}"
        )
    return PARAM_GRIDS[model_name]


def count_grid_combinations(param_grid: list[dict]) -> int:
    """
    Count the total number of hyperparameter combinations in a sklearn-style
    parameter grid.
    """
    total = 0
    for subgrid in param_grid:
        lengths = [len(v) for v in subgrid.values()]
        if len(lengths) == 0:
            total += 1
        else:
            total += int(np.prod(lengths))
    return total