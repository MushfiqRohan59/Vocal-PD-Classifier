# src/vocal_pd/run_pipeline_1/mfcc_loader.py
from __future__ import annotations

import re
import pandas as pd


def detect_mfcc_columns(df: pd.DataFrame) -> list[str]:
    """
    Matches MFCC1..MFCC10 (case-insensitive) in the MFCC_means sheet.
    """
    cols = []
    for c in df.columns:
        if re.match(r"^MFCC\d+$", str(c).strip(), flags=re.IGNORECASE):
            cols.append(c)

    def key(x: str) -> int:
        m = re.findall(r"\d+", x)
        return int(m[0]) if m else 999

    return sorted(cols, key=key)