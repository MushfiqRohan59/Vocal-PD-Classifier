# src/vocal_pd/config/experiment_ids.py
from __future__ import annotations

from datetime import datetime
from pathlib import Path


def make_experiment_id(pipeline: str, method: str, version: int = 1) -> tuple[str, str]:
    """
    Example:
    P1_CV_v01_2026-02-21
    """
    date_str = datetime.now().strftime("%Y-%m-%d")
    exp_id = f"{pipeline}_{method}_v{version:02d}_{date_str}"
    return exp_id, date_str


def make_run_dir(outputs_root: Path, pipeline_folder: str, exp_id: str) -> Path:
    """
    outputs/<classic|novel>/runs/<exp_id>/
    """
    run_dir = outputs_root / pipeline_folder / "runs" / exp_id
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    return run_dir