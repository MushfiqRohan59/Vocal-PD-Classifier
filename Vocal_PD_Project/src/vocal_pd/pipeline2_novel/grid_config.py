from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any


# ---------------------------------------------------------------------------
# Inner-CV search settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InnerCVConfig:
    """
    Configuration for inner cross-validation during nested search.

    This is intentionally separate from run_pipeline_2.py so the search policy
    is centralized and easy to tune without touching trainer logic.
    """

    n_splits: int = 3
    shuffle: bool = True
    random_state: int = 42


# Primary model-selection metric for inner CV.
# Threshold selection should happen after model selection, not before.
PRIMARY_SELECTION_METRIC = "roc_auc"


# ---------------------------------------------------------------------------
# Model-specific search grids
# ---------------------------------------------------------------------------

MODEL_PARAM_GRIDS: dict[str, dict[str, list[Any]]] = {
    "cnn_baseline": {
        "learning_rate": [1e-4, 5e-4],
        "dropout": [0.3, 0.5],
        "l2_weight": [1e-4, 1e-3],
        "batch_size": [16, 32],
        "dense_units": [64, 128],
        "batch_norm": [False],
        "freeze_backbone": [True],   # unused by this model, kept for uniformity
        "fine_tune_at": [None],      # unused by this model, kept for uniformity
    },
    "cnn_bilstm": {
        "learning_rate": [1e-4, 5e-4],
        "dropout": [0.3, 0.5],
        "l2_weight": [1e-4, 1e-3],
        "batch_size": [16, 32],
        "dense_units": [64, 128],
        "batch_norm": [False],
        "freeze_backbone": [True],   # unused by this model, kept for uniformity
        "fine_tune_at": [None],      # unused by this model, kept for uniformity
    },
    "inceptionv3_transfer": {
        "learning_rate": [1e-4, 5e-4],
        "dropout": [0.3, 0.5],
        "l2_weight": [1e-4, 1e-3],
        "batch_size": [16, 32],
        "dense_units": [128, 256],
        "batch_norm": [False],       # head BN is already fixed in models.py
        "freeze_backbone": [True, False],
        "fine_tune_at": [None],      # can later expand to layer indices if needed
    },
}


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def get_inner_cv_config() -> InnerCVConfig:
    """
    Return the default inner-CV configuration for nested search.
    """
    return InnerCVConfig()


def get_primary_selection_metric() -> str:
    """
    Return the metric used to rank inner-search trials.
    """
    return PRIMARY_SELECTION_METRIC


def available_model_names() -> list[str]:
    """
    Return the stable list of models that have defined search grids.
    """
    return list(MODEL_PARAM_GRIDS.keys())


def get_model_param_grid(model_name: str) -> dict[str, list[Any]]:
    """
    Return the raw parameter grid for one model.
    """
    model_name = str(model_name).strip()
    if model_name not in MODEL_PARAM_GRIDS:
        raise ValueError(
            f"Unknown model_name='{model_name}'. "
            f"Available: {available_model_names()}"
        )
    return MODEL_PARAM_GRIDS[model_name]


def expand_param_grid(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """
    Expand a dict-of-lists grid into a list of parameter dicts.

    Example
    -------
    {
        "lr": [1e-4, 5e-4],
        "dropout": [0.3, 0.5],
    }

    becomes

    [
        {"lr": 1e-4, "dropout": 0.3},
        {"lr": 1e-4, "dropout": 0.5},
        {"lr": 5e-4, "dropout": 0.3},
        {"lr": 5e-4, "dropout": 0.5},
    ]
    """
    if not param_grid:
        return []

    keys = list(param_grid.keys())
    values_product = product(*(param_grid[key] for key in keys))
    return [dict(zip(keys, values)) for values in values_product]


def get_model_param_combinations(model_name: str) -> list[dict[str, Any]]:
    """
    Return the expanded parameter combinations for one model.
    """
    return expand_param_grid(get_model_param_grid(model_name))


def count_param_combinations(param_grid: dict[str, list[Any]]) -> int:
    """
    Count the number of combinations in a parameter grid.
    """
    if not param_grid:
        return 0

    total = 1
    for values in param_grid.values():
        total *= len(values)
    return total


def count_model_combinations(model_name: str) -> int:
    """
    Count the number of hyperparameter combinations for one model.
    """
    return count_param_combinations(get_model_param_grid(model_name))


def build_search_summary() -> dict[str, Any]:
    """
    Build a compact summary of the configured nested-search space.
    """
    inner_cv = get_inner_cv_config()

    model_summaries: dict[str, Any] = {}
    total_trials = 0

    for model_name in available_model_names():
        grid = get_model_param_grid(model_name)
        n_combos = count_param_combinations(grid)
        total_trials += n_combos

        model_summaries[model_name] = {
            "n_combinations": n_combos,
            "grid_keys": list(grid.keys()),
            "grid": grid,
        }

    return {
        "primary_selection_metric": get_primary_selection_metric(),
        "inner_cv": {
            "n_splits": inner_cv.n_splits,
            "shuffle": inner_cv.shuffle,
            "random_state": inner_cv.random_state,
        },
        "models": model_summaries,
        "total_combinations_across_models": total_trials,
    }
