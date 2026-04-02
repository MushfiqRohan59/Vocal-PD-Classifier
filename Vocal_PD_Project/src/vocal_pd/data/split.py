# src/vocal_pd/data/split.py
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


def make_holdout_split(y: np.ndarray, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=y
    )
    return np.asarray(train_idx), np.asarray(test_idx)


def repeated_stratified_kfold(n_splits: int, n_repeats: int, seed: int):
    """
    yields (repeat_id, skf) where skf is a StratifiedKFold iterator
    """
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        yield r, skf