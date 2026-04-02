# src/vocal_pd/data/audio_loader.py
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import librosa
import numpy as np


def load_wav(path: Path, sr: int, mono: bool = True) -> Tuple[np.ndarray, int]:
    y, sr_ = librosa.load(str(path), sr=sr, mono=mono)
    return y, sr_