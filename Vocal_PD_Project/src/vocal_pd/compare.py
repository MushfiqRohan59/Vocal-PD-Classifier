# src/vocal_pd/compare.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd

from vocal_pd.common.artifacts import save_csv


@dataclass
class Comparator:
    reports_dir: Path

    def save_summary(self, classic_metrics: dict, novel_metrics: dict, out_name: str = "comparison_summary.csv") -> Path:
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame([
            {"pipeline": "classic", **classic_metrics},
            {"pipeline": "novel", **novel_metrics},
        ])
        out_path = self.reports_dir / out_name
        save_csv(df, out_path)
        return out_path