# export/schema.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class PredictionResponse:
    pipeline: str
    model_name: str
    pred_label: int
    prob_pd: float
    extra: Optional[Dict[str, Any]] = None