from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def build_registry(
    run_id: str,
    run_dir: Path,
    models_results: list[dict[str, Any]],
    training_summaries: dict[str, dict[str, Any]],
    preprocessing_config: dict[str, Any],
    default_model: str | None = None,
) -> dict[str, Any]:
    """
    Build the main registry.json structure for Pipeline 2.

    Why this file exists
    --------------------
    The registry is the single backend/frontend lookup artifact for one run.
    It tells the application:

    - which models exist
    - where their artifacts are stored
    - which threshold values should be used
    - what the aggregate evaluation results are
    - which model is the default UI selection

    Important frontend rule
    -----------------------
    All models are preserved in the registry because the frontend is expected
    to display all models and later run inference across all models for one
    uploaded voice sample.
    """
    run_dir = Path(run_dir)

    if default_model is None and models_results:
        default_model = _select_default_model(models_results)

    models_registry: dict[str, Any] = {}

    for result in models_results:
        model_name = str(result["model_name"])
        training_summary = training_summaries.get(model_name, {})

        model_root = run_dir / "models" / model_name
        evaluation_root = run_dir / "evaluation" / model_name
        gradcam_root = run_dir / "gradcam" / model_name
        npz_root = run_dir / "npz" / model_name

        fold_artifacts = _discover_fold_artifacts(
            run_dir=run_dir,
            model_root=model_root,
            evaluation_root=evaluation_root,
            gradcam_root=gradcam_root,
            npz_root=npz_root,
        )


        thresholds = result.get("thresholds", {})
        validation = result.get("validation", {})
        test = result.get("test", {})

        test_default_metrics = test.get("default", {}).get("metrics", {})
        test_screening_metrics = test.get("screening", {}).get("metrics", {})
        test_balanced_metrics = test.get("balanced", {}).get("metrics", {})

        entry = {
            # ------------------------------------------------------------------
            # Identity
            # ------------------------------------------------------------------
            "model_name": model_name,
            "is_default_model": model_name == default_model,

            # ------------------------------------------------------------------
            # Aggregated artifact paths
            # ------------------------------------------------------------------
            "model_root": _relative_path(run_dir, model_root),
            "metadata_path": _relative_path(run_dir, model_root / "metadata_aggregated.json"),
            "evaluation_root": _relative_path(run_dir, evaluation_root),
            "gradcam_root": _relative_path(run_dir, gradcam_root),
            "npz_root": _relative_path(run_dir, npz_root),

            # ------------------------------------------------------------------
            # Fold-aware artifact discovery
            # ------------------------------------------------------------------
            "n_folds_found": int(len(fold_artifacts)),
            "fold_artifacts": fold_artifacts,

            # ------------------------------------------------------------------
            # Serving placeholders
            # ------------------------------------------------------------------
            # These are intentionally present now so the registry schema stays
            # stable when full-data serving exports are added later.
            
            "serving_model_path": _relative_path_or_none(
                run_dir, model_root / "serving_model.keras"
            ),
            "serving_metadata_path": _relative_path_or_none(
                run_dir, model_root / "serving_metadata.json"
            ),
            "serving_thresholds_path": _relative_path_or_none(
                run_dir, model_root / "serving_thresholds.json"
            ),
            "serving_report_path": _relative_path_or_none(
                run_dir, model_root / "serving_report.json"
            ),
            "serving_gradcam_dir": _relative_path_or_none(
                run_dir, gradcam_root / "serving_model"
            ),
            "serving_gradcam_saved": _count_matching_files(
                gradcam_root / "serving_model",
                "*.png",
            ),

            # ------------------------------------------------------------------
            # Thresholds
            # ------------------------------------------------------------------
            "default_threshold": _safe_float(thresholds.get("default_threshold")),
            "screening_threshold": _safe_float(thresholds.get("screening_threshold")),
            "balanced_threshold": _safe_float(thresholds.get("balanced_threshold")),
            "selected_threshold": _safe_float(thresholds.get("selected_threshold")),

            # ------------------------------------------------------------------
            # Evaluation summary
            # ------------------------------------------------------------------
            "evaluation_level": result.get("evaluation_level"),
            "aggregation_mode": result.get("aggregation"),
            "gradcam_saved": int(result.get("gradcam_saved", 0)),

            "validation_default_metrics": _json_safe(validation.get("default", {}).get("metrics", {})),
            "validation_screening_metrics": _json_safe(validation.get("screening", {}).get("metrics", {})),
            "validation_balanced_metrics": _json_safe(validation.get("balanced", {}).get("metrics", {})),

            "test_default_metrics": _json_safe(test_default_metrics),
            "test_screening_metrics": _json_safe(test_screening_metrics),
            "test_balanced_metrics": _json_safe(test_balanced_metrics),

            # ------------------------------------------------------------------
            # Flat test metrics for quick UI/backend access
            # ------------------------------------------------------------------
            "test_default_accuracy": _safe_float(test_default_metrics.get("accuracy")),
            "test_default_f1": _safe_float(test_default_metrics.get("f1")),
            "test_default_roc_auc": _safe_float(test_default_metrics.get("roc_auc")),
            "test_default_specificity": _safe_float(test_default_metrics.get("specificity")),

            "test_screening_accuracy": _safe_float(test_screening_metrics.get("accuracy")),
            "test_screening_precision": _safe_float(test_screening_metrics.get("precision")),
            "test_screening_recall": _safe_float(test_screening_metrics.get("recall")),
            "test_screening_f1": _safe_float(test_screening_metrics.get("f1")),
            "test_screening_f2": _safe_float(test_screening_metrics.get("f2")),
            "test_screening_roc_auc": _safe_float(test_screening_metrics.get("roc_auc")),
            "test_screening_specificity": _safe_float(test_screening_metrics.get("specificity")),
            "test_screening_balanced_accuracy": _safe_float(
                test_screening_metrics.get("balanced_accuracy")
            ),

            "test_balanced_accuracy": _safe_float(test_balanced_metrics.get("accuracy")),
            "test_balanced_precision": _safe_float(test_balanced_metrics.get("precision")),
            "test_balanced_recall": _safe_float(test_balanced_metrics.get("recall")),
            "test_balanced_f1": _safe_float(test_balanced_metrics.get("f1")),
            "test_balanced_f2": _safe_float(test_balanced_metrics.get("f2")),
            "test_balanced_roc_auc": _safe_float(test_balanced_metrics.get("roc_auc")),
            "test_balanced_specificity": _safe_float(test_balanced_metrics.get("specificity")),
            "test_balanced_balanced_accuracy": _safe_float(
                test_balanced_metrics.get("balanced_accuracy")
            ),

            # ------------------------------------------------------------------
            # Training summary
            # ------------------------------------------------------------------
            "training_summary": _json_safe(training_summary),
        }

        models_registry[model_name] = entry

    registry = {
        "run_id": run_id,
        "created": datetime.now().isoformat(),
        "pipeline": "pipeline2_novel",
        "default_model": default_model,
        "frontend_mode": "show_all_models",
        "inference_mode": "run_all_models",
        "models_order": _order_model_names(models_results, default_model=default_model),
        "models": models_registry,
        "preprocessing": _json_safe(preprocessing_config),
        "threshold_modes": ["default", "screening", "balanced"],
    }
    return registry


def save_registry(registry: dict[str, Any], path: Path) -> None:
    """
    Save registry JSON to disk.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(registry), f, indent=2)


def build_model_metadata(
    model_name: str,
    eval_result: dict[str, Any],
    training_summary: dict[str, Any],
    input_shape: tuple[int, int, int],
    preprocessing_config: dict[str, Any],
    gradcam_layer: str = "gradcam_target",
) -> dict[str, Any]:
    """
    Build the per-model aggregated metadata JSON.

    Why this file exists
    --------------------
    This file is the detailed companion to registry.json for one model. It is
    intended for backend inspection, frontend detail pages, and future serving
    export alignment.
    """
    thresholds = eval_result.get("thresholds", {})
    validation = eval_result.get("validation", {})
    test = eval_result.get("test", {})

    metadata = {
        "model_name": model_name,
        "input_shape": list(input_shape),
        "preprocessing": _json_safe(preprocessing_config),

        # ------------------------------------------------------------------
        # Thresholds
        # ------------------------------------------------------------------
        "thresholds": {
            "default_threshold": _safe_float(thresholds.get("default_threshold")),
            "screening_threshold": _safe_float(thresholds.get("screening_threshold")),
            "balanced_threshold": _safe_float(thresholds.get("balanced_threshold")),
            "selected_threshold": _safe_float(thresholds.get("selected_threshold")),
        },

        # ------------------------------------------------------------------
        # Evaluation summary
        # ------------------------------------------------------------------
        "evaluation_level": eval_result.get("evaluation_level"),
        "aggregation_mode": eval_result.get("aggregation"),
        "gradcam_saved": int(eval_result.get("gradcam_saved", 0)),
        "validation": _json_safe(validation),
        "test": _json_safe(test),

        # ------------------------------------------------------------------
        # Training summary
        # ------------------------------------------------------------------
        "training": {
            "epochs_ran": _safe_float(training_summary.get("epochs_ran")),
            "best_epoch": _safe_float(training_summary.get("best_epoch")),
            "best_val_accuracy": _safe_float(training_summary.get("best_val_accuracy")),
            "final_train_loss": _safe_float(training_summary.get("final_train_loss")),
            "final_val_loss": _safe_float(training_summary.get("final_val_loss")),
            "final_train_accuracy": _safe_float(training_summary.get("final_train_accuracy")),
            "final_val_accuracy": _safe_float(training_summary.get("final_val_accuracy")),
            "grid_search_params": _json_safe(training_summary.get("grid_search_params")),
        },

        # ------------------------------------------------------------------
        # Explainability
        # ------------------------------------------------------------------
        "gradcam_layer": gradcam_layer,
        "gradcam_level": "chunk_level",
    }
    return metadata


def save_model_metadata(metadata: dict[str, Any], path: Path) -> None:
    """
    Save one model metadata JSON file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(metadata), f, indent=2)


def build_leaderboard(models_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Build a flat leaderboard table across all Pipeline 2 models.

    Ranking policy
    --------------
    Screening-first evaluation is the current focus, so sorting is based on:
    1. test_screening_f2
    2. test_screening_recall
    3. test_default_roc_auc
    """
    rows: list[dict[str, Any]] = []

    for result in models_results:
        model_name = str(result["model_name"])
        thresholds = result.get("thresholds", {})
        test_default = result.get("test", {}).get("default", {}).get("metrics", {})
        test_screening = result.get("test", {}).get("screening", {}).get("metrics", {})
        test_balanced = result.get("test", {}).get("balanced", {}).get("metrics", {})

        row = {
            "model_name": model_name,
            "evaluation_level": result.get("evaluation_level"),
            "aggregation_mode": result.get("aggregation"),

            "default_threshold": _safe_float(thresholds.get("default_threshold")),
            "screening_threshold": _safe_float(thresholds.get("screening_threshold")),
            "balanced_threshold": _safe_float(thresholds.get("balanced_threshold")),
            "selected_threshold": _safe_float(thresholds.get("selected_threshold")),

            "test_default_accuracy": _safe_float(test_default.get("accuracy")),
            "test_default_precision": _safe_float(test_default.get("precision")),
            "test_default_recall": _safe_float(test_default.get("recall")),
            "test_default_f1": _safe_float(test_default.get("f1")),
            "test_default_f2": _safe_float(test_default.get("f2")),
            "test_default_roc_auc": _safe_float(test_default.get("roc_auc")),
            "test_default_specificity": _safe_float(test_default.get("specificity")),
            "test_default_balanced_accuracy": _safe_float(
                test_default.get("balanced_accuracy")
            ),
            "test_default_tn": _safe_float(test_default.get("tn")),
            "test_default_fp": _safe_float(test_default.get("fp")),
            "test_default_fn": _safe_float(test_default.get("fn")),
            "test_default_tp": _safe_float(test_default.get("tp")),

            "test_screening_accuracy": _safe_float(test_screening.get("accuracy")),
            "test_screening_precision": _safe_float(test_screening.get("precision")),
            "test_screening_recall": _safe_float(test_screening.get("recall")),
            "test_screening_f1": _safe_float(test_screening.get("f1")),
            "test_screening_f2": _safe_float(test_screening.get("f2")),
            "test_screening_roc_auc": _safe_float(test_screening.get("roc_auc")),
            "test_screening_specificity": _safe_float(test_screening.get("specificity")),
            "test_screening_balanced_accuracy": _safe_float(
                test_screening.get("balanced_accuracy")
            ),
            "test_screening_tn": _safe_float(test_screening.get("tn")),
            "test_screening_fp": _safe_float(test_screening.get("fp")),
            "test_screening_fn": _safe_float(test_screening.get("fn")),
            "test_screening_tp": _safe_float(test_screening.get("tp")),

            "test_balanced_accuracy": _safe_float(test_balanced.get("accuracy")),
            "test_balanced_precision": _safe_float(test_balanced.get("precision")),
            "test_balanced_recall": _safe_float(test_balanced.get("recall")),
            "test_balanced_f1": _safe_float(test_balanced.get("f1")),
            "test_balanced_f2": _safe_float(test_balanced.get("f2")),
            "test_balanced_roc_auc": _safe_float(test_balanced.get("roc_auc")),
            "test_balanced_specificity": _safe_float(test_balanced.get("specificity")),
            "test_balanced_balanced_accuracy": _safe_float(
                test_balanced.get("balanced_accuracy")
            ),
            "test_balanced_tn": _safe_float(test_balanced.get("tn")),
            "test_balanced_fp": _safe_float(test_balanced.get("fp")),
            "test_balanced_fn": _safe_float(test_balanced.get("fn")),
            "test_balanced_tp": _safe_float(test_balanced.get("tp")),

            "gradcam_saved": int(result.get("gradcam_saved", 0)),
        }
        rows.append(row)

    rows.sort(
        key=lambda r: (
            _sortable_number(r.get("test_screening_f2")),
            _sortable_number(r.get("test_screening_recall")),
            _sortable_number(r.get("test_default_roc_auc")),
        ),
        reverse=True,
    )
    return rows


def save_leaderboard(rows: list[dict[str, Any]], path: Path) -> None:
    """
    Save the leaderboard CSV.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(_json_safe(rows))


def build_run_summary(
    run_id: str,
    models_results: list[dict[str, Any]],
    training_summaries: dict[str, dict[str, Any]],
    dataset_stats: dict[str, Any],
    run_config: dict[str, Any],
    start_time: datetime,
    end_time: datetime | None = None,
) -> dict[str, Any]:
    """
    Build a compact run summary JSON.

    This file is intended for quick inspection and reporting.
    """
    if end_time is None:
        end_time = datetime.now()

    duration_sec = float((end_time - start_time).total_seconds())
    best_model = _select_default_model(models_results) if models_results else None

    model_summaries: dict[str, Any] = {}
    for result in models_results:
        model_name = str(result["model_name"])
        test_default = result.get("test", {}).get("default", {}).get("metrics", {})
        test_screening = result.get("test", {}).get("screening", {}).get("metrics", {})
        test_balanced = result.get("test", {}).get("balanced", {}).get("metrics", {})
        train_summary = training_summaries.get(model_name, {})

        model_summaries[model_name] = {
            "evaluation_level": result.get("evaluation_level"),
            "aggregation_mode": result.get("aggregation"),
            "screening_f2": _safe_float(test_screening.get("f2")),
            "screening_f1": _safe_float(test_screening.get("f1")),
            "screening_recall": _safe_float(test_screening.get("recall")),
            "screening_specificity": _safe_float(test_screening.get("specificity")),
            "screening_threshold": _safe_float(
                result.get("thresholds", {}).get("screening_threshold")
            ),
            "default_accuracy": _safe_float(test_default.get("accuracy")),
            "default_f1": _safe_float(test_default.get("f1")),
            "balanced_f1": _safe_float(test_balanced.get("f1")),
            "roc_auc": _safe_float(test_default.get("roc_auc")),
            "epochs_ran": _safe_float(train_summary.get("epochs_ran")),
            "best_epoch": _safe_float(train_summary.get("best_epoch")),
            "best_val_accuracy": _safe_float(train_summary.get("best_val_accuracy")),
            "gradcam_saved": int(result.get("gradcam_saved", 0)),
        }

    summary = {
        "run_id": run_id,
        "pipeline": "pipeline2_novel",
        "created": start_time.isoformat(),
        "completed": end_time.isoformat(),
        "duration_seconds": round(duration_sec, 1),
        "duration_human": _format_duration(duration_sec),
        "best_model": best_model,
        "frontend_mode": "show_all_models",
        "inference_mode": "run_all_models",
        "models_trained": int(len(models_results)),
        "model_names": [str(r["model_name"]) for r in models_results],
        "dataset": _json_safe(dataset_stats),
        "run_config": _json_safe(run_config),
        "model_summaries": _json_safe(model_summaries),
    }
    return summary


def save_run_summary(summary: dict[str, Any], path: Path) -> None:
    """
    Save the run summary JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(summary), f, indent=2)


def save_run_config(config: dict[str, Any], path: Path) -> None:
    """
    Save the full run configuration JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_json_safe(config), f, indent=2)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _select_default_model(models_results: list[dict[str, Any]]) -> str | None:
    """
    Select the default model for UI emphasis.

    Selection rule
    --------------
    Current Pipeline 2 is screening-oriented, so the primary ranking signal is
    test screening F2. Ties fall back to screening recall, then default ROC-AUC.
    """
    if not models_results:
        return None

    ranked = sorted(
        models_results,
        key=lambda r: (
            _sortable_number(
                r.get("test", {}).get("screening", {}).get("metrics", {}).get("f2")
            ),
            _sortable_number(
                r.get("test", {}).get("screening", {}).get("metrics", {}).get("recall")
            ),
            _sortable_number(
                r.get("test", {}).get("default", {}).get("metrics", {}).get("roc_auc")
            ),
        ),
        reverse=True,
    )
    return str(ranked[0]["model_name"])


def _discover_fold_artifacts(
    run_dir: Path,
    model_root: Path,
    evaluation_root: Path,
    gradcam_root: Path,
    npz_root: Path,
) -> list[dict[str, Any]]:
    """
    Discover fold-level artifacts saved by the run script.

    All returned paths are relative to the run directory so they match the
    top-level registry path convention.
    """
    fold_names: set[str] = set()

    for root in [model_root, evaluation_root, gradcam_root, npz_root]:
        if root.exists():
            for child in root.iterdir():
                if child.is_dir() and child.name.startswith("fold_"):
                    fold_names.add(child.name)

    fold_artifacts: list[dict[str, Any]] = []

    for fold_name in sorted(fold_names, key=_fold_sort_key):
        model_fold_dir = model_root / fold_name
        eval_fold_dir = evaluation_root / fold_name
        gradcam_fold_dir = gradcam_root / fold_name
        npz_fold_dir = npz_root / fold_name

        fold_entry = {
            "fold_name": fold_name,
            "model_dir": _relative_path_or_none(run_dir, model_fold_dir),
            "best_model_path": _relative_path_or_none(run_dir, model_fold_dir / "best_model.keras"),
            "history_path": _relative_path_or_none(run_dir, model_fold_dir / "history.csv"),

            "evaluation_dir": _relative_path_or_none(run_dir, eval_fold_dir),
            "metrics_path": _relative_path_or_none(run_dir, eval_fold_dir / "metrics.json"),
            "validation_predictions_path": _relative_path_or_none(
                run_dir, eval_fold_dir / "validation_predictions.csv"
            ),
            "test_predictions_path": _relative_path_or_none(
                run_dir, eval_fold_dir / "test_predictions.csv"
            ),
            "validation_chunk_predictions_path": _relative_path_or_none(
                run_dir, eval_fold_dir / "validation_chunk_predictions.csv"
            ),
            "test_chunk_predictions_path": _relative_path_or_none(
                run_dir, eval_fold_dir / "test_chunk_predictions.csv"
            ),
            "confusion_matrix_default_path": _relative_path_or_none(
                run_dir, eval_fold_dir / "confusion_matrix_default.png"
            ),
            "confusion_matrix_screening_path": _relative_path_or_none(
                run_dir, eval_fold_dir / "confusion_matrix_screening.png"
            ),
            "confusion_matrix_balanced_path": _relative_path_or_none(
                run_dir, eval_fold_dir / "confusion_matrix_balanced.png"
            ),
            "roc_curve_path": _relative_path_or_none(
                run_dir, eval_fold_dir / "roc_curve.png"
            ),

            "gradcam_dir": _relative_path_or_none(run_dir, gradcam_fold_dir),

            "npz_dir": _relative_path_or_none(run_dir, npz_fold_dir),
            "train_npz_path": _relative_path_or_none(run_dir, npz_fold_dir / "train.npz"),
            "val_npz_path": _relative_path_or_none(run_dir, npz_fold_dir / "val.npz"),
            "test_npz_path": _relative_path_or_none(run_dir, npz_fold_dir / "test.npz"),
            "train_metadata_csv_path": _relative_path_or_none(
                run_dir, npz_fold_dir / "train_metadata.csv"
            ),
            "val_metadata_csv_path": _relative_path_or_none(
                run_dir, npz_fold_dir / "val_metadata.csv"
            ),
            "test_metadata_csv_path": _relative_path_or_none(
                run_dir, npz_fold_dir / "test_metadata.csv"
            ),
        }
        fold_artifacts.append(fold_entry)

    return fold_artifacts



def _order_model_names(
    models_results: list[dict[str, Any]],
    default_model: str | None,
) -> list[str]:
    """
    Order model names for frontend display.

    Rule
    ----
    - default model first
    - remaining models sorted by screening F2 descending
    - ties broken by screening recall, then default ROC-AUC
    """
    ranked = sorted(
        models_results,
        key=lambda r: (
            _sortable_number(
                r.get("test", {}).get("screening", {}).get("metrics", {}).get("f2")
            ),
            _sortable_number(
                r.get("test", {}).get("screening", {}).get("metrics", {}).get("recall")
            ),
            _sortable_number(
                r.get("test", {}).get("default", {}).get("metrics", {}).get("roc_auc")
            ),
        ),
        reverse=True,
    )

    ordered_names = [str(r["model_name"]) for r in ranked]

    if default_model is None or default_model not in ordered_names:
        return ordered_names

    remaining = [name for name in ordered_names if name != default_model]
    return [default_model] + remaining



def _relative_path(base_dir: Path, target_path: Path) -> str:
    """
    Return a POSIX-style relative path.

    This keeps artifact references portable across environments.
    """
    return str(Path(target_path).resolve().relative_to(Path(base_dir).resolve())).replace("\\", "/")


def _relative_path_or_none(base_dir: Path, target_path: Path) -> str | None:
    """
    Return a relative path if the target exists, otherwise None.
    """
    target_path = Path(target_path)
    if not target_path.exists():
        return None
    return _relative_path(base_dir, target_path)

def _count_matching_files(directory: Path, pattern: str = "*") -> int:
    """
    Count files matching a glob pattern inside a directory.
    """
    directory = Path(directory)
    if not directory.exists() or not directory.is_dir():
        return 0
    return sum(1 for _ in directory.glob(pattern))

def _safe_float(value: Any) -> float | None:
    """
    Convert numeric values into plain Python float.

    Returns None when conversion is not possible.
    """
    if value is None:
        return None
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


def _sortable_number(value: Any) -> float:
    """
    Convert a possibly missing metric into a sortable float.
    """
    safe = _safe_float(value)
    return safe if safe is not None else float("-inf")


def _fold_sort_key(name: str) -> tuple[int, str]:
    """
    Sort fold names such as fold_1, fold_2, ..., fold_10 numerically.
    """
    try:
        suffix = str(name).split("_")[-1]
        return (int(suffix), str(name))
    except Exception:
        return (10**9, str(name))


def _format_duration(seconds: float) -> str:
    """
    Format elapsed seconds into a readable duration string.
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    return f"{hours}h {minutes}m"


def _json_safe(obj: Any) -> Any:
    """
    Recursively convert objects into JSON-safe Python types.
    """
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, bool):
        return obj

    if isinstance(obj, (int, float, str, type(None))):
        return obj

    try:
        return float(obj)
    except (TypeError, ValueError):
        return str(obj)
