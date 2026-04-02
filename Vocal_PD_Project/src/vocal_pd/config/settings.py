# src/vocal_pd/config/settings.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Reproducibility
    seed: int = 42

    # =========================
    # Pipeline 1 (Classic)
    # =========================
    p1_target_sr: int = 8000
    p1_f0_min: int = 75
    p1_f0_max: int = 300

    p1_n_splits: int = 5
    p1_n_repeats: int = 5
    p1_test_size: float = 0.2

    mfcc_sheet_name: str = "MFCC_means"
    expected_mfcc_count: int = 10

    use_age: bool = True
    use_sex: bool = True

    # =========================
    # Pipeline 2 (Novel)
    # =========================
    p2_sr: int = 16000
    p2_duration_sec: float = 3.0
    p2_n_mels: int = 128
    p2_img_size: int = 224
    p2_batch_size: int = 8
    p2_epochs: int = 15

    # Filenames
    p1_features_csv: str = "pipeline1_features.csv"
    p2_cache_npz: str = "pipeline2_logmel.npz"