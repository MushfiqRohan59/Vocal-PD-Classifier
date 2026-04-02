# export/model_registry.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelRegistry:
    registry_path: Path

    def save(self, classic_model_path: Path, novel_model_path: Path) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"classic": str(classic_model_path), "novel": str(novel_model_path)}
        self.registry_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> dict:
        return json.loads(self.registry_path.read_text(encoding="utf-8"))