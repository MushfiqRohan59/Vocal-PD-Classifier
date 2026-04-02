from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


# -----------------------------------------------------------------------------
# Import-path setup
# -----------------------------------------------------------------------------
# This script is expected to live under <repo-root>/scripts/.
# The package code lives under <repo-root>/src/.
_THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = _THIS_FILE.parent.parent
SRC_PATH = PROJECT_ROOT / "src"
_DEFAULT_PROJECT_ROOT = PROJECT_ROOT

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


from vocal_pd.pipeline1_classic.SHAP import Pipeline1LocalSHAPExplainer
from vocal_pd.pipeline1_classic.dataset_builder import ClassicDatasetBuilder
from vocal_pd.pipeline1_classic.feature_extractor import AudioFeatureExtractor
from vocal_pd.pipeline1_classic.grid_config import (
    LOW_VARIANCE_THRESHOLD,
    PARAM_GRIDS,
    SmallDataCVConfig,
)
from vocal_pd.pipeline1_classic.models import ClassicModelFactory
from vocal_pd.pipeline1_classic.preprocessing import make_ml_ready
from vocal_pd.pipeline1_classic.registry import (
    save_pipeline_registry,
    validate_registry_paths,
)
from vocal_pd.pipeline1_classic.trainer import ClassicTrainer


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


def _save_json(payload: dict[str, Any], path: Path) -> Path:
    """
    Save a JSON payload with parent-directory creation.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2)
    return path


def _make_run_id(prefix: str = "pipeline_1") -> str:
    """
    Create a stable UTC timestamp-based run identifier.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{stamp}"


def _default_processed_csv(project_root: Path) -> Path:
    return project_root / "data" / "processed" / "pipeline1_features.csv"


def _default_audio_root(project_root: Path) -> Path:
    return project_root / "data" / "audio"


def _default_metadata_xlsx(project_root: Path) -> Path:
    return project_root / "data" / "metadata" / "Demographics_age_sex.xlsx"


def _default_output_base(project_root: Path) -> Path:
    return project_root / "outputs" / "classic" / "unified"


def parse_args() -> argparse.Namespace:
    """
    Parse command-line options for the unified Pipeline 1 runner.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Unified Pipeline 1 runner: dataset build/load, leakage-safe nested "
            "GridSearchCV evaluation, full-data refit, model export, SHAP export, "
            "evaluation artifact export, and registry export."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=_DEFAULT_PROJECT_ROOT,
        help="Repository root. Used to derive default input/output paths.",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=None,
        help="Directory containing source WAV files. Defaults to <project-root>/data/audio.",
    )
    parser.add_argument(
        "--metadata-xlsx",
        type=Path,
        default=None,
        help="Workbook containing demographics and feature sheets.",
    )
    parser.add_argument(
        "--processed-csv",
        type=Path,
        default=None,
        help="Cached dataset CSV. Defaults to <project-root>/data/processed/pipeline1_features.csv.",
    )
    parser.add_argument(
        "--output-base-dir",
        type=Path,
        default=None,
        help="Base directory for versioned unified-run outputs.",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Optional explicit run identifier. Auto-generated when omitted.",
    )

    parser.add_argument(
        "--rebuild-dataset",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force rebuild of the processed feature dataset before training.",
    )
    parser.add_argument(
        "--use-age",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include age as a model feature.",
    )
    parser.add_argument(
        "--use-sex",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include sex as a model feature.",
    )
    parser.add_argument(
        "--use-sex-aware-pitch-bounds",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use sex metadata only to choose extraction-time pitch bounds. "
            "This does not force sex to become a model feature."
        ),
    )
    parser.add_argument(
        "--mfcc-sheet-name",
        type=str,
        default="MFCC_means",
        help="Workbook sheet name used for MFCC means.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used across model construction, CV, and SHAP sampling.",
    )

    # ------------------------------------------------------------------
    # Acoustic front-end settings
    # ------------------------------------------------------------------
    parser.add_argument(
        "--target-sr",
        type=int,
        default=8000,
        help="Audio resampling rate used by the feature extractor.",
    )
    parser.add_argument(
        "--f0-min",
        type=int,
        default=75,
        help="Default minimum F0 when sex-aware pitch bounds are not used.",
    )
    parser.add_argument(
        "--f0-max",
        type=int,
        default=500,
        help="Default maximum F0 when sex-aware pitch bounds are not used.",
    )
    parser.add_argument(
        "--male-f0-min",
        type=int,
        default=75,
        help="Minimum F0 used for male voices when sex-aware pitch bounds are enabled.",
    )
    parser.add_argument(
        "--male-f0-max",
        type=int,
        default=300,
        help="Maximum F0 used for male voices when sex-aware pitch bounds are enabled.",
    )
    parser.add_argument(
        "--female-f0-min",
        type=int,
        default=100,
        help="Minimum F0 used for female voices when sex-aware pitch bounds are enabled.",
    )
    parser.add_argument(
        "--female-f0-max",
        type=int,
        default=500,
        help="Maximum F0 used for female voices when sex-aware pitch bounds are enabled.",
    )
    parser.add_argument(
        "--segment-mode",
        type=str,
        default="central_voiced",
        choices=["full", "central_voiced"],
        help="Waveform segment used for feature extraction.",
    )
    parser.add_argument(
        "--segment-duration-sec",
        type=float,
        default=1.5,
        help="Target duration for the central voiced segment.",
    )
    parser.add_argument(
        "--silence-top-db",
        type=float,
        default=25.0,
        help="Energy threshold used to trim leading and trailing silence.",
    )

    # ------------------------------------------------------------------
    # CV / search settings
    # ------------------------------------------------------------------
    parser.add_argument(
        "--outer-splits",
        type=int,
        default=5,
        help="Number of outer folds for nested CV.",
    )
    parser.add_argument(
        "--inner-splits",
        type=int,
        default=5,
        help="Number of inner folds for GridSearchCV.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Parallel jobs for GridSearchCV.",
    )
    parser.add_argument(
        "--grid-verbose",
        type=int,
        default=0,
        help="Verbosity level passed to GridSearchCV.",
    )

    # ------------------------------------------------------------------
    # SHAP settings
    # ------------------------------------------------------------------
    parser.add_argument(
        "--background-size",
        type=int,
        default=20,
        help="Background sample size used by SHAP explainers.",
    )
    parser.add_argument(
        "--kernel-nsamples",
        type=int,
        default=100,
        help="KernelExplainer sample budget for SVM local/global SHAP.",
    )
    parser.add_argument(
        "--global-sample-size",
        type=int,
        default=None,
        help="Optional cap for rows used in global SHAP outputs.",
    )
    parser.add_argument(
        "--max-display",
        type=int,
        default=15,
        help="Maximum features displayed in SHAP plots and local summaries.",
    )

    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    """
    Resolve any omitted paths from the selected project root.
    """
    args.project_root = Path(args.project_root).resolve()

    if args.audio_root is None:
        args.audio_root = _default_audio_root(args.project_root)
    else:
        args.audio_root = Path(args.audio_root).resolve()

    if args.metadata_xlsx is None:
        args.metadata_xlsx = _default_metadata_xlsx(args.project_root)
    else:
        args.metadata_xlsx = Path(args.metadata_xlsx).resolve()

    if args.processed_csv is None:
        args.processed_csv = _default_processed_csv(args.project_root)
    else:
        args.processed_csv = Path(args.processed_csv).resolve()

    if args.output_base_dir is None:
        args.output_base_dir = _default_output_base(args.project_root)
    else:
        args.output_base_dir = Path(args.output_base_dir).resolve()

    if args.run_id is None or str(args.run_id).strip() == "":
        args.run_id = _make_run_id()

    return args


def build_or_load_dataset(args: argparse.Namespace) -> pd.DataFrame:
    """
    Build the processed dataset or load it from cache.

    The unified runner uses a single cached dataset so repeated model training,
    SHAP generation, and registry export operate on the same feature table.

    Important note:
    When extraction settings change, the cached dataset must be rebuilt.
    """
    if args.processed_csv.exists() and not args.rebuild_dataset:
        print("\n" + "=" * 90)
        print("DATASET")
        print("=" * 90)
        print(f"[INFO] Loading cached dataset: {args.processed_csv}")
        print("[INFO] Use --rebuild-dataset when extraction settings have changed.")
        df = pd.read_csv(args.processed_csv)
        print(f"[INFO] Loaded dataframe shape: {df.shape}")
        return df

    print("\n" + "=" * 90)
    print("DATASET")
    print("=" * 90)
    print("[INFO] Building dataset from source files")
    print(f"[INFO] audio_root                  : {args.audio_root}")
    print(f"[INFO] metadata_xlsx              : {args.metadata_xlsx}")
    print(f"[INFO] mfcc_sheet                 : {args.mfcc_sheet_name}")
    print(f"[INFO] target_sr                  : {args.target_sr}")
    print(f"[INFO] segment_mode               : {args.segment_mode}")
    print(f"[INFO] segment_duration_sec       : {args.segment_duration_sec}")
    print(f"[INFO] use_sex_aware_pitch_bounds : {args.use_sex_aware_pitch_bounds}")

    if not args.audio_root.exists():
        raise FileNotFoundError(f"audio_root does not exist: {args.audio_root}")

    if not args.metadata_xlsx.exists():
        raise FileNotFoundError(f"metadata_xlsx does not exist: {args.metadata_xlsx}")

    extractor = AudioFeatureExtractor(
        target_sr=args.target_sr,
        f0_min=args.f0_min,
        f0_max=args.f0_max,
        segment_mode=args.segment_mode,
        segment_duration_sec=args.segment_duration_sec,
        silence_top_db=args.silence_top_db,
        male_f0_min=args.male_f0_min,
        male_f0_max=args.male_f0_max,
        female_f0_min=args.female_f0_min,
        female_f0_max=args.female_f0_max,
    )

    builder = ClassicDatasetBuilder(
        audio_root=args.audio_root,
        demographics_xlsx=args.metadata_xlsx,
        mfcc_sheet_name=args.mfcc_sheet_name,
        extractor=extractor,
        use_sex_aware_pitch_bounds=args.use_sex_aware_pitch_bounds,
    )

    df = builder.build()

    args.processed_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.processed_csv, index=False)

    print(f"[INFO] Built dataframe shape: {df.shape}")
    print(f"[SAVED] {args.processed_csv}")

    return df


def build_dataset_manifest(
    *,
    args: argparse.Namespace,
    df: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, Any]:
    """
    Create a run-level manifest describing the dataset and feature matrix.
    """
    label_counts = y.value_counts(dropna=False).sort_index().to_dict()

    manifest = {
        "run_id": args.run_id,
        "project_root": str(args.project_root),
        "audio_root": str(args.audio_root),
        "metadata_xlsx": str(args.metadata_xlsx),
        "processed_csv": str(args.processed_csv),
        "rebuild_dataset": bool(args.rebuild_dataset),
        "mfcc_sheet_name": args.mfcc_sheet_name,
        "dataset_shape": {
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
        },
        "ml_ready_shape": {
            "rows": int(X.shape[0]),
            "cols": int(X.shape[1]),
        },
        "label_counts": {str(k): int(v) for k, v in label_counts.items()},
        "feature_columns": list(X.columns),
        "use_age": bool(args.use_age),
        "use_sex": bool(args.use_sex),
        "use_sex_aware_pitch_bounds": bool(args.use_sex_aware_pitch_bounds),
        "target_sr": int(args.target_sr),
        "f0_min": int(args.f0_min),
        "f0_max": int(args.f0_max),
        "male_f0_min": int(args.male_f0_min),
        "male_f0_max": int(args.male_f0_max),
        "female_f0_min": int(args.female_f0_min),
        "female_f0_max": int(args.female_f0_max),
        "segment_mode": args.segment_mode,
        "segment_duration_sec": float(args.segment_duration_sec),
        "silence_top_db": float(args.silence_top_db),
        "low_variance_threshold": float(LOW_VARIANCE_THRESHOLD),
    }
    return manifest


def build_run_config_payload(args: argparse.Namespace) -> dict[str, Any]:
    """
    Save the exact runtime configuration used for a unified run.
    """
    return {
        "run_id": args.run_id,
        "project_root": str(args.project_root),
        "audio_root": str(args.audio_root),
        "metadata_xlsx": str(args.metadata_xlsx),
        "processed_csv": str(args.processed_csv),
        "output_base_dir": str(args.output_base_dir),
        "rebuild_dataset": bool(args.rebuild_dataset),
        "use_age": bool(args.use_age),
        "use_sex": bool(args.use_sex),
        "use_sex_aware_pitch_bounds": bool(args.use_sex_aware_pitch_bounds),
        "mfcc_sheet_name": args.mfcc_sheet_name,
        "seed": int(args.seed),
        "target_sr": int(args.target_sr),
        "f0_min": int(args.f0_min),
        "f0_max": int(args.f0_max),
        "male_f0_min": int(args.male_f0_min),
        "male_f0_max": int(args.male_f0_max),
        "female_f0_min": int(args.female_f0_min),
        "female_f0_max": int(args.female_f0_max),
        "segment_mode": args.segment_mode,
        "segment_duration_sec": float(args.segment_duration_sec),
        "silence_top_db": float(args.silence_top_db),
        "outer_splits": int(args.outer_splits),
        "inner_splits": int(args.inner_splits),
        "n_jobs": int(args.n_jobs),
        "grid_verbose": int(args.grid_verbose),
        "background_size": int(args.background_size),
        "kernel_nsamples": int(args.kernel_nsamples),
        "global_sample_size": (
            None if args.global_sample_size is None else int(args.global_sample_size)
        ),
        "max_display": int(args.max_display),
        "low_variance_threshold": float(LOW_VARIANCE_THRESHOLD),
    }


def main() -> None:
    args = resolve_paths(parse_args())
    output_root = args.output_base_dir / args.run_id
    output_root.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 90)
    print("PIPELINE 1 UNIFIED RUN")
    print("=" * 90)
    print(f"[INFO] run_id                      : {args.run_id}")
    print(f"[INFO] project_root                : {args.project_root}")
    print(f"[INFO] output_root                 : {output_root}")
    print(f"[INFO] processed_csv               : {args.processed_csv}")
    print(f"[INFO] use_age/use_sex             : {args.use_age} / {args.use_sex}")
    print(f"[INFO] use_sex_aware_pitch_bounds  : {args.use_sex_aware_pitch_bounds}")
    print(f"[INFO] target_sr                   : {args.target_sr}")
    print(f"[INFO] segment_mode                : {args.segment_mode}")
    print(f"[INFO] low_variance_threshold      : {LOW_VARIANCE_THRESHOLD}")

    df = build_or_load_dataset(args)
    X, y = make_ml_ready(df, use_age=args.use_age, use_sex=args.use_sex)

    print("\n" + "=" * 90)
    print("ML-READY DATA")
    print("=" * 90)
    print(f"[INFO] X shape         : {X.shape}")
    print(f"[INFO] y shape         : {y.shape}")
    print(f"[INFO] Feature columns : {len(X.columns)}")
    print(f"[INFO] Label counts    : {y.value_counts().sort_index().to_dict()}")

    manifest = build_dataset_manifest(args=args, df=df, X=X, y=y)
    _save_json(manifest, output_root / "dataset_manifest.json")
    _save_json(build_run_config_payload(args), output_root / "run_config.json")

    cv_config = SmallDataCVConfig(
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        shuffle=True,
        random_state=args.seed,
    )

    models = ClassicModelFactory(
        seed=args.seed,
        variance_threshold=LOW_VARIANCE_THRESHOLD,
    ).build_models()

    trainer = ClassicTrainer(
        cv_config=cv_config,
        n_jobs=args.n_jobs,
        verbose=args.grid_verbose,
    )

    print("\n" + "=" * 90)
    print("NESTED CV EVALUATION")
    print("=" * 90)
    leaderboard_df, nested_results = trainer.evaluate_all_models(
        models=models,
        param_grids=PARAM_GRIDS,
        X=X,
        y=y,
    )
    trainer.save_leaderboard(leaderboard_df, output_root, filename="leaderboard.csv")

    print("\n" + "=" * 90)
    print("LEADERBOARD")
    print("=" * 90)
    try:
        print(leaderboard_df.to_string(index=False))
    except Exception:
        print(leaderboard_df)

    default_model_name = str(leaderboard_df.iloc[0]["model_name"])
    print(f"\n[INFO] Default model selected from OOF ranking: {default_model_name}")

    print("\n" + "=" * 90)
    print("FINAL FULL-DATA REFIT")
    print("=" * 90)
    final_fits = trainer.fit_all_final_models(
        models=models,
        param_grids=PARAM_GRIDS,
        X=X,
        y=y,
    )

    shap_root = output_root / "shap"
    evaluation_root = output_root / "evaluation"

    shap_runner = Pipeline1LocalSHAPExplainer(
        output_root=shap_root,
        background_size=args.background_size,
        random_state=args.seed,
        max_display=args.max_display,
        kernel_nsamples=args.kernel_nsamples,
        global_sample_size=args.global_sample_size,
    )

    model_metadata_by_name: dict[str, dict[str, Any]] = {}
    shap_summary_rows: list[dict[str, Any]] = []

    print("\n" + "=" * 90)
    print("ARTIFACT EXPORT + SHAP + EVALUATION PLOTS")
    print("=" * 90)

    for model_name in models.keys():
        nested_result = nested_results[model_name]
        final_fit = final_fits[model_name]
        model_shap_dir = shap_root / model_name

        is_default = model_name == default_model_name

        metadata = trainer.save_model_bundle(
            output_root=output_root,
            nested_result=nested_result,
            final_fit=final_fit,
            feature_columns=list(X.columns),
            use_age=args.use_age,
            use_sex=args.use_sex,
            is_default=is_default,
            shap_dir=str(model_shap_dir),
        )

        global_importance_df = shap_runner.explain_model(
            model_name=model_name,
            fitted_model=final_fit.fitted_model,
            X_full=X,
            oof_case_df=nested_result.oof_predictions,
            selected_threshold=nested_result.selected_threshold,
            score_type=nested_result.score_type,
        )

        evaluation_paths = trainer.save_evaluation_artifacts(
            evaluation_root=evaluation_root,
            nested_result=nested_result,
            X_full=X,
            feature_importance_df=global_importance_df,
        )

        metadata.update(
            {
                "evaluation_dir": str((evaluation_root / model_name).resolve()),
                **evaluation_paths,
            }
        )

        with Path(metadata["metadata_path"]).open("w", encoding="utf-8") as f:
            json.dump(_to_jsonable(metadata), f, indent=2)

        model_metadata_by_name[model_name] = metadata

        top_global_feature = None
        top_global_mean_abs_shap = None
        if not global_importance_df.empty:
            top_global_feature = str(global_importance_df.iloc[0]["feature"])
            top_global_mean_abs_shap = float(global_importance_df.iloc[0]["mean_abs_shap"])

        shap_summary_rows.append(
            {
                "model_name": model_name,
                "is_default": is_default,
                "selected_threshold": nested_result.selected_threshold,
                "top_global_feature": top_global_feature,
                "top_global_mean_abs_shap": top_global_mean_abs_shap,
                "evaluation_dir": str((evaluation_root / model_name).resolve()),
            }
        )

    shap_summary_df = pd.DataFrame(shap_summary_rows)
    shap_summary_df.to_csv(output_root / "shap_summary.csv", index=False)

    registry, registry_path = save_pipeline_registry(
        output_root=output_root,
        run_id=args.run_id,
        pipeline_name="Pipeline1ClassicUnified",
        evaluation_protocol="nested_stratified_cv_then_full_refit",
        default_model=default_model_name,
        feature_columns=list(X.columns),
        use_age=args.use_age,
        use_sex=args.use_sex,
        model_metadata_by_name=model_metadata_by_name,
    )

    registry_validation = validate_registry_paths(registry, base_dir=args.project_root)
    _save_json(registry_validation, output_root / "registry_validation.json")

    summary_payload = {
        "run_id": args.run_id,
        "output_root": str(output_root),
        "default_model": default_model_name,
        "n_models": int(len(models)),
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "use_age": bool(args.use_age),
        "use_sex": bool(args.use_sex),
        "use_sex_aware_pitch_bounds": bool(args.use_sex_aware_pitch_bounds),
        "low_variance_threshold": float(LOW_VARIANCE_THRESHOLD),
        "leaderboard_path": str(output_root / "leaderboard.csv"),
        "shap_summary_path": str(output_root / "shap_summary.csv"),
        "evaluation_root": str(evaluation_root.resolve()),
        "registry_path": str(registry_path),
        "registry_validation": registry_validation,
    }
    _save_json(summary_payload, output_root / "run_summary.json")

    print("\n" + "=" * 90)
    print("UNIFIED RUN COMPLETE")
    print("=" * 90)
    print(f"[DONE] run_id        : {args.run_id}")
    print(f"[DONE] output_root   : {output_root}")
    print(f"[DONE] default_model : {default_model_name}")
    print(f"[DONE] registry      : {registry_path}")
    print(f"[DONE] leaderboard   : {output_root / 'leaderboard.csv'}")
    print(f"[DONE] shap_summary  : {output_root / 'shap_summary.csv'}")
    print(f"[DONE] evaluation    : {evaluation_root}")


if __name__ == "__main__":
    main()