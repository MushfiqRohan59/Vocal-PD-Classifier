# src/vocal_pd/paths.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectPaths:
    project_root: Path

    data_dir: Path
    audio_dir: Path
    metadata_dir: Path
    processed_dir: Path

    outputs_dir: Path
    classic_runs_dir: Path
    classic_unified_dir: Path
    novel_runs_dir: Path
    reports_dir: Path

    models_dir: Path
    classic_models_dir: Path
    novel_models_dir: Path

    @staticmethod
    def from_root(project_root: Path) -> "ProjectPaths":
        data_dir = project_root / "data"
        audio_dir = data_dir / "audio"
        metadata_dir = data_dir / "metadata"
        processed_dir = data_dir / "processed"

        outputs_dir = project_root / "outputs"
        classic_runs_dir = outputs_dir / "classic" / "runs"
        classic_unified_dir = outputs_dir / "classic" / "unified"
        novel_runs_dir = outputs_dir / "novel"
        reports_dir = outputs_dir / "reports"

        models_dir = project_root / "models"
        classic_models_dir = models_dir / "classic"
        novel_models_dir = models_dir / "novel"

        # Ensure dirs exist
        processed_dir.mkdir(parents=True, exist_ok=True)
        (processed_dir / "splits").mkdir(parents=True, exist_ok=True)

        classic_runs_dir.mkdir(parents=True, exist_ok=True)
        classic_unified_dir.mkdir(parents=True, exist_ok=True)
        novel_runs_dir.mkdir(parents=True, exist_ok=True)
        reports_dir.mkdir(parents=True, exist_ok=True)

        classic_models_dir.mkdir(parents=True, exist_ok=True)
        novel_models_dir.mkdir(parents=True, exist_ok=True)

        return ProjectPaths(
            project_root=project_root,
            data_dir=data_dir,
            audio_dir=audio_dir,
            metadata_dir=metadata_dir,
            processed_dir=processed_dir,
            outputs_dir=outputs_dir,
            classic_runs_dir=classic_runs_dir,
            classic_unified_dir=classic_unified_dir,
            novel_runs_dir=novel_runs_dir,
            reports_dir=reports_dir,
            models_dir=models_dir,
            classic_models_dir=classic_models_dir,
            novel_models_dir=novel_models_dir,
        )