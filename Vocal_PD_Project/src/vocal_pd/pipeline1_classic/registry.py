from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def _to_jsonable(value: Any) -> Any:
    """
    Convert nested values into JSON-safe Python types.
    """
    try:
        import numpy as np
        import pandas as pd
    except Exception:
        np = None
        pd = None

    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_to_jsonable(v) for v in value]
    if np is not None and isinstance(value, np.integer):
        return int(value)
    if np is not None and isinstance(value, np.floating):
        return float(value)
    if np is not None and isinstance(value, np.bool_):
        return bool(value)
    if pd is not None and pd.isna(value):
        return None
    return value


@dataclass
class ModelRegistryEntry:
    """
    Frontend/backend-facing description of one saved model bundle.

    Paths are stored as strings so the JSON payload remains simple to consume
    from non-Python clients.
    """
    model_name: str
    artifact_path: str
    metadata_path: str
    shap_dir: str | None
    feature_columns: list[str]
    score_type: str
    selected_threshold: float | None
    threshold_metric: str
    grid_refit_metric: str
    best_params: dict[str, Any]
    best_cv_score_full_data: float
    n_grid_combinations: int
    nested_mean_metrics: dict[str, Any]
    nested_std_metrics: dict[str, Any]
    oof_default_metrics: dict[str, Any]
    oof_selected_metrics: dict[str, Any]
    is_default: bool = False
    use_age: bool = False
    use_sex: bool = False

    # Optional evaluation/frontend asset paths
    evaluation_dir: str | None = None
    metrics_json_path: str | None = None
    confusion_matrix_default_path: str | None = None
    confusion_matrix_screening_path: str | None = None
    confusion_matrix_balanced_path: str | None = None
    confusion_matrix_selected_path: str | None = None
    top15_feature_correlation_heatmap_path: str | None = None
    top15_feature_correlation_csv_path: str | None = None
    top15_feature_heatmap_path: str | None = None


@dataclass
class PipelineRegistry:
    """
    Top-level artifact registry written at the end of a unified pipeline run.

    This file is intended to be the single lookup entrypoint for downstream
    services that need to:
    - list available models
    - locate a saved artifact by model name
    - locate SHAP assets by model name
    - identify the default model
    """
    run_id: str
    pipeline_name: str
    evaluation_protocol: str
    default_model: str
    feature_columns: list[str]
    use_age: bool
    use_sex: bool
    models: dict[str, ModelRegistryEntry] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the registry into a nested dictionary suitable for JSON export.
        """
        payload = asdict(self)
        return _to_jsonable(payload)

    def save(self, path: str | Path) -> Path:
        """
        Write the registry to disk as JSON.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

        return path


def build_registry_entry(model_metadata: dict[str, Any]) -> ModelRegistryEntry:
    """
    Convert a saved per-model metadata payload into a registry entry.

    Expected keys come from trainer.build_model_metadata() and
    trainer.save_model_bundle().
    """
    required = {
        "model_name",
        "artifact_path",
        "metadata_path",
        "feature_columns",
        "score_type",
        "selected_threshold",
        "threshold_metric",
        "grid_refit_metric",
        "best_params",
        "best_cv_score_full_data",
        "n_grid_combinations",
        "nested_mean_metrics",
        "nested_std_metrics",
        "oof_default_metrics",
        "oof_selected_metrics",
        "is_default",
        "use_age",
        "use_sex",
    }
    missing = required.difference(model_metadata.keys())
    if missing:
        raise KeyError(
            "model_metadata is missing required keys: "
            f"{sorted(missing)}"
        )

    return ModelRegistryEntry(
        model_name=str(model_metadata["model_name"]),
        artifact_path=str(model_metadata["artifact_path"]),
        metadata_path=str(model_metadata["metadata_path"]),
        shap_dir=(
            None
            if model_metadata.get("shap_dir") is None
            else str(model_metadata["shap_dir"])
        ),
        feature_columns=[str(c) for c in model_metadata["feature_columns"]],
        score_type=str(model_metadata["score_type"]),
        selected_threshold=(
            None
            if model_metadata.get("selected_threshold") is None
            else float(model_metadata["selected_threshold"])
        ),
        threshold_metric=str(model_metadata["threshold_metric"]),
        grid_refit_metric=str(model_metadata["grid_refit_metric"]),
        best_params=_to_jsonable(model_metadata["best_params"]),
        best_cv_score_full_data=float(model_metadata["best_cv_score_full_data"]),
        n_grid_combinations=int(model_metadata["n_grid_combinations"]),
        nested_mean_metrics=_to_jsonable(model_metadata["nested_mean_metrics"]),
        nested_std_metrics=_to_jsonable(model_metadata["nested_std_metrics"]),
        oof_default_metrics=_to_jsonable(model_metadata["oof_default_metrics"]),
        oof_selected_metrics=_to_jsonable(model_metadata["oof_selected_metrics"]),
        is_default=bool(model_metadata["is_default"]),
        use_age=bool(model_metadata["use_age"]),
        use_sex=bool(model_metadata["use_sex"]),

        evaluation_dir=(
            None if model_metadata.get("evaluation_dir") is None
            else str(model_metadata["evaluation_dir"])
        ),
        metrics_json_path=(
            None if model_metadata.get("metrics_json_path") is None
            else str(model_metadata["metrics_json_path"])
        ),
        confusion_matrix_default_path=(
            None if model_metadata.get("confusion_matrix_default_path") is None
            else str(model_metadata["confusion_matrix_default_path"])
        ),
        confusion_matrix_screening_path=(
            None if model_metadata.get("confusion_matrix_screening_path") is None
            else str(model_metadata["confusion_matrix_screening_path"])
        ),
        confusion_matrix_balanced_path=(
            None if model_metadata.get("confusion_matrix_balanced_path") is None
            else str(model_metadata["confusion_matrix_balanced_path"])
        ),
        confusion_matrix_selected_path=(
            None if model_metadata.get("confusion_matrix_selected_path") is None
            else str(model_metadata["confusion_matrix_selected_path"])
        ),
        top15_feature_correlation_heatmap_path=(
            None if model_metadata.get("top15_feature_correlation_heatmap_path") is None
            else str(model_metadata["top15_feature_correlation_heatmap_path"])
        ),
        top15_feature_correlation_csv_path=(
            None if model_metadata.get("top15_feature_correlation_csv_path") is None
            else str(model_metadata["top15_feature_correlation_csv_path"])
        ),
        top15_feature_heatmap_path=(
            None if model_metadata.get("top15_feature_heatmap_path") is None
            else str(model_metadata["top15_feature_heatmap_path"])
        ),
    )


def build_pipeline_registry(
    *,
    run_id: str,
    pipeline_name: str,
    evaluation_protocol: str,
    default_model: str,
    feature_columns: list[str],
    use_age: bool,
    use_sex: bool,
    model_metadata_by_name: dict[str, dict[str, Any]],
) -> PipelineRegistry:
    """
    Build the full registry object from per-model metadata payloads.
    """
    if default_model not in model_metadata_by_name:
        raise KeyError(
            f"default_model='{default_model}' not found in model metadata keys: "
            f"{list(model_metadata_by_name.keys())}"
        )

    registry_models: dict[str, ModelRegistryEntry] = {}
    for model_name, metadata in model_metadata_by_name.items():
        entry = build_registry_entry(metadata)
        registry_models[model_name] = entry

    return PipelineRegistry(
        run_id=str(run_id),
        pipeline_name=str(pipeline_name),
        evaluation_protocol=str(evaluation_protocol),
        default_model=str(default_model),
        feature_columns=[str(c) for c in feature_columns],
        use_age=bool(use_age),
        use_sex=bool(use_sex),
        models=registry_models,
    )


def save_pipeline_registry(
    *,
    output_root: str | Path,
    run_id: str,
    pipeline_name: str,
    evaluation_protocol: str,
    default_model: str,
    feature_columns: list[str],
    use_age: bool,
    use_sex: bool,
    model_metadata_by_name: dict[str, dict[str, Any]],
    filename: str = "registry.json",
) -> tuple[PipelineRegistry, Path]:
    """
    Build and save the registry in one step.

    Returns:
        registry object
        path to the saved JSON file
    """
    output_root = Path(output_root)
    registry = build_pipeline_registry(
        run_id=run_id,
        pipeline_name=pipeline_name,
        evaluation_protocol=evaluation_protocol,
        default_model=default_model,
        feature_columns=feature_columns,
        use_age=use_age,
        use_sex=use_sex,
        model_metadata_by_name=model_metadata_by_name,
    )
    save_path = registry.save(output_root / filename)
    return registry, save_path


def load_pipeline_registry(path: str | Path) -> dict[str, Any]:
    """
    Load a saved registry JSON as a plain dictionary.

    Returning a dictionary keeps the function lightweight for backend services
    that only need lookup behavior and not dataclass reconstruction.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def validate_registry_paths(
    registry: dict[str, Any] | PipelineRegistry,
    *,
    base_dir: str | Path | None = None,
) -> dict[str, list[str]]:
    """
    Validate that all paths referenced by the registry exist on disk.

    Parameters
    ----------
    registry:
        Either a plain dictionary loaded from JSON or a PipelineRegistry object.

    base_dir:
        Optional base directory used to resolve relative paths.

    Returns
    -------
    dict with:
        - "missing": list of missing paths
        - "existing": list of existing paths

    Path validation is useful after artifact export and before a frontend or
    inference service begins serving the model bundles.
    """
    if isinstance(registry, PipelineRegistry):
        registry_dict = registry.to_dict()
    else:
        registry_dict = registry

    base_dir = None if base_dir is None else Path(base_dir)

    def resolve_path(path_str: str) -> Path:
        p = Path(path_str)
        if p.is_absolute() or base_dir is None:
            return p
        return base_dir / p

    paths_to_check: list[str] = []
    models = registry_dict.get("models", {})
    for _, entry in models.items():
        for key in (
            "artifact_path",
            "metadata_path",
            "shap_dir",
            "evaluation_dir",
            "metrics_json_path",
            "confusion_matrix_default_path",
            "confusion_matrix_screening_path",
            "confusion_matrix_balanced_path",
            "confusion_matrix_selected_path",
            "top15_feature_correlation_heatmap_path",
            "top15_feature_correlation_csv_path",
            "top15_feature_heatmap_path",
        ):
            value = entry.get(key)
            if value:
                paths_to_check.append(str(value))

        existing: list[str] = []
        missing: list[str] = []

        for path_str in paths_to_check:
            resolved = resolve_path(path_str)
            if resolved.exists():
                existing.append(str(resolved))
            else:
                missing.append(str(resolved))

        return {
            "missing": missing,
            "existing": existing,
        }
