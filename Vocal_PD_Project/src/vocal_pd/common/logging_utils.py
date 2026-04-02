# src/vocal_pd/common/logging_utils.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import pandas as pd

DEFAULT_COLUMNS = [
    "experiment_id",
    "pipeline",
    "date",
    "model_name",
    "accuracy",
    "f1",
    "roc_auc",
    "specificity",
]


def append_log_row(log_path: Path, row: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if log_path.exists():
        df = pd.read_csv(log_path)
    else:
        df = pd.DataFrame(columns=DEFAULT_COLUMNS)

    # ensure base cols exist
    for c in DEFAULT_COLUMNS:
        row.setdefault(c, None)

    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(log_path, index=False)