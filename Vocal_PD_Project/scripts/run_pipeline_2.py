#!/usr/bin/env python3
# scripts/run_pipeline_2.py
from __future__ import annotations

import gc
import json
import os
import random
import sys
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings(
    "ignore",
    message=r".*The structure of `inputs` doesn't match the expected structure.*",
    category=UserWarning,
)

import tensorflow as tf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

tf.get_logger().setLevel("ERROR")
try:
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
except Exception:
    pass



# ---------------------------------------------------------------------------
# Ensure project root is on the Python path
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for p in [str(ROOT), str(SRC)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ---------------------------------------------------------------------------
# Pipeline 2 imports
# ---------------------------------------------------------------------------
from vocal_pd.pipeline2_novel.spectrograms import SpectrogramMaker
from vocal_pd.pipeline2_novel.augmentations import WaveformAugmenter, Augmenter
from vocal_pd.pipeline2_novel.datasets import (
    NovelDatasetBuilder,
    collect_wavs,
    print_split_stats,
)
from vocal_pd.pipeline2_novel.models import NovelModelFactory
from vocal_pd.pipeline2_novel.trainer import NovelTrainer
from vocal_pd.pipeline2_novel.evaluate import NovelEvaluator, print_final_leaderboard
from vocal_pd.pipeline2_novel.registry import (
    build_registry,
    save_registry,
    build_model_metadata,
    save_model_metadata,
    build_leaderboard,
    save_leaderboard,
    build_run_summary,
    save_run_summary,
    save_run_config,
)
from vocal_pd.pipeline2_novel.grid_config import (
    build_search_summary,
    get_inner_cv_config,
    get_model_param_combinations,
    get_primary_selection_metric,
)

from vocal_pd.pipeline2_novel.GradCAM import generate_gradcam_examples

# ===========================================================================
# CONFIG
# ===========================================================================

# --- Reproducibility ---
SEED = 42

# --- Data ---
DATA_ROOT = Path("data")

# --- Preprocessing ---
SR = 8000
DURATION_SEC = 1.5
N_MELS = 128
N_FFT = 1024
HOP_LENGTH = 615
NOISE_REDUCTION = True

# --- Waveform augmentation ---
WAV_AUG_ENABLED = True
WAV_AUG_P_NOISE = 0.5
WAV_AUG_NOISE_STD_MIN = 0.002
WAV_AUG_NOISE_STD_MAX = 0.015
WAV_AUG_P_PITCH = 0.5
WAV_AUG_PITCH_MIN = -2.0
WAV_AUG_PITCH_MAX = 2.0
WAV_AUG_P_STRETCH = 0.5
WAV_AUG_STRETCH_MIN = 0.85
WAV_AUG_STRETCH_MAX = 1.15

# --- Spectrogram augmentation ---
SPEC_AUG_ENABLED = True
SPEC_AUG_P_MASK = 0.8
SPEC_AUG_TIME_MASK_MAX = 12
SPEC_AUG_FREQ_MASK_MAX = 16

# --- Cross-validation ---
N_SPLITS = 5
INTERNAL_VAL_SIZE = 0.15

# --- Models ---
# All models are kept deployable because the frontend should show all models
# and run all models for a user-uploaded sample.
MODELS_TO_RUN = [
    "cnn_baseline",
    "cnn_bilstm",
    "inceptionv3_transfer",
]

# --- Shared Grad-CAM target layer ---
GRADCAM_TARGET_LAYER = "gradcam_target"

# --- Training hyperparameters ---
EPOCHS = 40
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
DROPOUT = 0.5
L2_WEIGHT = 1e-4
DENSE_UNITS = 128
PATIENCE = 20
USE_BATCH_NORM = False
FREEZE_BACKBONE = False
FINE_TUNE_AT = None

# --- Nested inner search ---
NESTED_SEARCH_ENABLED = False
SEARCH_EPOCHS = 10
SEARCH_PATIENCE = 5


# --- Evaluation ---
GRADCAM_PER_CLASS = 3
GRADCAM_ALPHA = 0.4
SPECIFICITY_FLOOR = 0.25
AGGREGATION_MODE = "mean"

# --- Output ---
OUTPUT_BASE = Path("outputs/novel")


# ===========================================================================
# HELPERS
# ===========================================================================

def set_seeds(seed: int) -> None:
    """
    Set random seeds across Python, NumPy, and TensorFlow.

    This improves reproducibility for fold splits, augmentation randomness,
    and model initialization.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def make_run_id() -> str:
    """
    Create a unique run identifier for artifact versioning.
    """
    now = datetime.now()
    return f"P2_NOVEL_{now.strftime('%Y%m%d_%H%M%S')}_v2"


def build_preprocessing_config(spec_maker: SpectrogramMaker) -> dict[str, Any]:
    """
    Build the preprocessing configuration stored in metadata and registry.

    This keeps inference-time preprocessing consistent with training-time
    preprocessing.
    """
    return {
        "sr": SR,
        "duration_sec": DURATION_SEC,
        "n_mels": N_MELS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "noise_reduction": NOISE_REDUCTION,
        "input_shape": list(spec_maker.get_input_shape()),
        "wav_augmentation_enabled": WAV_AUG_ENABLED,
        "spec_augmentation_enabled": SPEC_AUG_ENABLED,
        "aggregation_mode": AGGREGATION_MODE,
        "specificity_floor": SPECIFICITY_FLOOR,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "dropout": DROPOUT,
        "l2_weight": L2_WEIGHT,
        "dense_units": DENSE_UNITS,
        "use_batch_norm": USE_BATCH_NORM,
        "freeze_backbone": FREEZE_BACKBONE,
        "fine_tune_at": FINE_TUNE_AT,
        "models_to_run": MODELS_TO_RUN,
    }


def build_run_config() -> dict[str, Any]:
    """
    Build the full run configuration used for reproducibility.
    """
    return {
        "seed": SEED,
        "data_root": str(DATA_ROOT),
        "sr": SR,
        "duration_sec": DURATION_SEC,
        "n_mels": N_MELS,
        "n_fft": N_FFT,
        "hop_length": HOP_LENGTH,
        "noise_reduction": NOISE_REDUCTION,
        "wav_aug_enabled": WAV_AUG_ENABLED,
        "spec_aug_enabled": SPEC_AUG_ENABLED,
        "n_splits": N_SPLITS,
        "internal_val_size": INTERNAL_VAL_SIZE,
        "models_to_run": MODELS_TO_RUN,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "dropout": DROPOUT,
        "l2_weight": L2_WEIGHT,
        "dense_units": DENSE_UNITS,
        "patience": PATIENCE,
        "use_batch_norm": USE_BATCH_NORM,
        "freeze_backbone": FREEZE_BACKBONE,
        "fine_tune_at": FINE_TUNE_AT,
        "nested_search_enabled": NESTED_SEARCH_ENABLED,
        "search_epochs": SEARCH_EPOCHS if NESTED_SEARCH_ENABLED else None,
        "search_patience": SEARCH_PATIENCE if NESTED_SEARCH_ENABLED else None,
        "nested_search": build_search_summary() if NESTED_SEARCH_ENABLED else None,
        "gradcam_per_class": GRADCAM_PER_CLASS,
        "gradcam_alpha": GRADCAM_ALPHA,
        "gradcam_target_layer": GRADCAM_TARGET_LAYER,
        "specificity_floor": SPECIFICITY_FLOOR,
        "aggregation_mode": AGGREGATION_MODE,
        "output_base": str(OUTPUT_BASE),
    }



def _format_duration(seconds: float) -> str:
    """
    Convert elapsed seconds into a readable string.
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


def _mean_numeric(values: list[Any]) -> float | None:
    """
    Average numeric values while skipping missing values.
    """
    cleaned = [float(v) for v in values if v is not None]
    if not cleaned:
        return None
    return float(np.mean(cleaned))


def aggregate_fold_metrics(
    fold_metrics: list[dict],
    model_name: str,
) -> dict:
    """
    Aggregate fold-level evaluation outputs into one model-level summary.

    This function expects one non-null evaluation dict per fold.
    A defensive validation step is included so the run fails with a
    clear message if a fold returns None or an unexpected structure.
    """
    if not fold_metrics:
        raise ValueError(f"No fold metrics were collected for model '{model_name}'.")

    invalid_indices = [
        idx for idx, item in enumerate(fold_metrics, start=1)
        if item is None or not isinstance(item, dict)
    ]
    if invalid_indices:
        raise ValueError(
            f"Invalid fold metrics for model '{model_name}'. "
            f"These folds returned None or a non-dict value: {invalid_indices}"
        )

    required_top_keys = {"model_name", "thresholds", "validation", "test"}
    for idx, item in enumerate(fold_metrics, start=1):
        missing = required_top_keys.difference(item.keys())
        if missing:
            raise ValueError(
                f"Fold {idx} for model '{model_name}' is missing keys: {sorted(missing)}"
            )

    agg_result = {
        "model_name": model_name,
        "evaluation_level": fold_metrics[0].get("evaluation_level", "chunk_level"),
        "aggregation": fold_metrics[0].get("aggregation", "none"),
        "thresholds": {},
        "validation": {},
        "test": {},
        "gradcam_saved": int(sum(f.get("gradcam_saved", 0) for f in fold_metrics)),
    }

    # Average thresholds across folds
    for t_key in [
        "default_threshold",
        "screening_threshold",
        "balanced_threshold",
        "selected_threshold",
    ]:
        values = [
            float(f["thresholds"][t_key])
            for f in fold_metrics
            if t_key in f["thresholds"] and f["thresholds"][t_key] is not None
        ]
        agg_result["thresholds"][t_key] = float(np.mean(values)) if values else None

    # Average metrics for validation and test at each mode
    for split_name in ["validation", "test"]:
        for mode in ["default", "screening", "balanced"]:
            mode_entries = [f[split_name][mode] for f in fold_metrics]

            metric_keys = set()
            for entry in mode_entries:
                metric_keys.update(entry.get("metrics", {}).keys())

            averaged_metrics = {}
            for metric_key in sorted(metric_keys):
                vals = []
                for entry in mode_entries:
                    value = entry.get("metrics", {}).get(metric_key)
                    if value is not None:
                        try:
                            vals.append(float(value))
                        except (TypeError, ValueError):
                            pass
                averaged_metrics[metric_key] = float(np.mean(vals)) if vals else None

            thresholds_key = f"{mode}_threshold"
            agg_result[split_name][mode] = {
                "threshold": agg_result["thresholds"].get(thresholds_key),
                "metrics": averaged_metrics,
                "reason": f"Averaged across {len(fold_metrics)} folds",
            }

    return agg_result


# ===========================================================================
# NESTED SEARCH HELPERS
# ===========================================================================

def _save_json(payload: dict[str, Any], out_path: Path) -> None:
    """
    Save a JSON payload to disk.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _predict_probabilities(model: tf.keras.Model, X: np.ndarray) -> np.ndarray:
    """
    Run a direct forward pass and return 1D probabilities.
    """
    outputs = model(X, training=False)
    return np.asarray(outputs).reshape(-1).astype(float)


def _aggregate_for_inner_scoring(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metadata,
    aggregation: str = "mean",
) -> tuple[np.ndarray, np.ndarray]:
    """
    Aggregate chunk-level validation predictions to file level for inner search.

    If file metadata is missing, this falls back to chunk-level scoring.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if metadata is None:
        return y_true, y_prob

    if hasattr(metadata, "metadata"):
        metadata = metadata.metadata

    if not isinstance(metadata, pd.DataFrame):
        return y_true, y_prob

    if metadata.empty or "file_id" not in metadata.columns:
        return y_true, y_prob

    df = metadata.reset_index(drop=True).copy()
    df["y_true"] = y_true
    df["y_prob"] = y_prob

    if aggregation == "mean":
        prob_agg = "mean"
    elif aggregation == "max":
        prob_agg = "max"
    else:
        raise ValueError(
            f"Unsupported aggregation='{aggregation}'. Expected 'mean' or 'max'."
        )

    grouped = (
        df.groupby("file_id", as_index=False)
        .agg(
            y_true=("y_true", "first"),
            y_prob=("y_prob", prob_agg),
        )
        .copy()
    )

    return (
        grouped["y_true"].to_numpy(dtype=int),
        grouped["y_prob"].to_numpy(dtype=float),
    )


def _score_inner_validation_fold(
    *,
    model: tf.keras.Model,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_metadata=None,
    train_summary=None,
    params=None,
    model_name: str,
    inner_fold_index: int,
    trial_dir: Path,
) -> dict[str, Any]:
    """
    Score one trained inner-fold model on its validation fold.

    Current ranking metric is ROC-AUC computed at file level when metadata
    contains file_id, otherwise chunk level as a fallback.
    """
    val_prob = _predict_probabilities(model, X_val)
    y_eval, prob_eval = _aggregate_for_inner_scoring(
        y_true=y_val,
        y_prob=val_prob,
        metadata=val_metadata,
        aggregation=AGGREGATION_MODE,
    )

    if len(np.unique(y_eval)) < 2:
        roc_auc = 0.5
    else:
        roc_auc = float(roc_auc_score(y_eval, prob_eval))

    return {
        "roc_auc": roc_auc,
        "n_eval_items": int(len(y_eval)),
        "inner_fold_index": int(inner_fold_index),
    }


def _build_inner_splits(
    *,
    ds_builder: NovelDatasetBuilder,
    X_paths: np.ndarray,
    y_labels: np.ndarray,
    inner_cv_config,
) -> list[dict[str, Any]]:
    """
    Build inner train/validation splits from outer-train file paths only.

    This preserves file-level separation because the split is done on file
    paths before chunk generation.
    """
    inner_splits: list[dict[str, Any]] = []

    inner_skf = StratifiedKFold(
        n_splits=inner_cv_config.n_splits,
        shuffle=inner_cv_config.shuffle,
        random_state=inner_cv_config.random_state,
    )

    for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
        inner_skf.split(X_paths, y_labels),
        start=1,
    ):
        X_inner_train_paths = X_paths[inner_train_idx]
        y_inner_train = y_labels[inner_train_idx]
        X_inner_val_paths = X_paths[inner_val_idx]
        y_inner_val = y_labels[inner_val_idx]

        print(
            f"    [inner fold {inner_fold}/{inner_cv_config.n_splits}] "
            f"building train/val arrays..."
        )

        inner_train_split = ds_builder.build_split(
            X_inner_train_paths,
            y_inner_train,
            augment=True,
        )
        inner_val_split = ds_builder.build_split(
            X_inner_val_paths,
            y_inner_val,
            augment=False,
        )

        inner_splits.append(
            {
                "X_train": inner_train_split.X,
                "y_train": inner_train_split.y,
                "X_val": inner_val_split.X,
                "y_val": inner_val_split.y,
                "train_metadata": inner_train_split.metadata,
                "val_metadata": inner_val_split.metadata,
            }
        )

    return inner_splits


def _default_model_params() -> dict[str, Any]:
    """
    Return the default training/model parameters used when nested search is off.
    """
    return {
        "learning_rate": LEARNING_RATE,
        "dropout": DROPOUT,
        "l2_weight": L2_WEIGHT,
        "batch_size": BATCH_SIZE,
        "dense_units": DENSE_UNITS,
        "batch_norm": USE_BATCH_NORM,
        "freeze_backbone": FREEZE_BACKBONE,
        "fine_tune_at": FINE_TUNE_AT,
    }

def _params_signature(params: dict[str, Any]) -> str:
    """
    Convert a params dict into a stable JSON signature for counting.
    """
    return json.dumps(params, sort_keys=True)


def _select_final_params(
    params_by_fold: list[dict[str, Any]],
    fallback_params: dict[str, Any],
) -> dict[str, Any]:
    """
    Pick one final parameter set for full-data refit.

    Minimal rule:
    - choose the most frequent best-param set across outer folds
    - fall back to defaults if nothing is available
    """
    if not params_by_fold:
        return dict(fallback_params)

    signature_counts = Counter(_params_signature(p) for p in params_by_fold)
    best_signature = signature_counts.most_common(1)[0][0]
    selected_params = json.loads(best_signature)

    return {**fallback_params, **selected_params}

def _relative_to_run(run_dir: Path, target_path: Path) -> str:
    """
    Convert a path to a portable run-relative POSIX path.
    """
    return str(Path(target_path).resolve().relative_to(Path(run_dir).resolve())).replace("\\", "/")

# ===========================================================================
# MAIN
# ===========================================================================

def main() -> None:
    """
    Run the full Pipeline 2 experiment.

    Current flow
    ------------
    1. collect audio file paths
    2. initialize preprocessing and augmentation
    3. optionally run a lightweight pre-search for each model
    4. train and evaluate each model across stratified folds
    5. aggregate results
    6. export registry, leaderboard, and summary artifacts

    Important note
    --------------
    This stage is still cross-validation-first. It does not yet export one
    full-data serving model per architecture. That later phase should save
    serving artifacts for all three models because the frontend will expose
    all three, not only one default model.
    """
    start_time = datetime.now()
    set_seeds(SEED)

    run_id = make_run_id()
    run_dir = OUTPUT_BASE / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("  PIPELINE 2 (NOVEL / DEEP LEARNING) — UNIFIED RUN")
    print("=" * 80)
    print(f"  Run ID:        {run_id}")
    print(f"  Output:        {run_dir}")
    print(f"  Data root:     {DATA_ROOT}")
    print(f"  Models:        {MODELS_TO_RUN}")
    print(f"  SR:            {SR} Hz")
    print(f"  Duration:      {DURATION_SEC}s")
    print(f"  K-Folds:       {N_SPLITS}")
    print(f"  Augmentation:  wav={WAV_AUG_ENABLED}, spec={SPEC_AUG_ENABLED}")
    print(f"  Epochs:        {EPOCHS}")
    print(f"  Nested search: {NESTED_SEARCH_ENABLED}")
    print(f"  Aggregation:   {AGGREGATION_MODE}")
    print(f"  Seed:          {SEED}")
    print("=" * 80)

    save_run_config(build_run_config(), run_dir / "run_config.json")

    # ------------------------------------------------------------------
    # Step 1: collect WAV files
    # ------------------------------------------------------------------
    print("\n[Step 1] Collecting WAV files...")
    wav_paths, labels = collect_wavs(DATA_ROOT)
    X_all_paths = np.asarray(wav_paths)
    y_all = np.asarray(labels, dtype=np.int64)

    print(f"  Total WAVs found: {len(wav_paths)}")
    print_split_stats("FULL", y_all)

    # ------------------------------------------------------------------
    # Step 2: initialize preprocessing stack
    # ------------------------------------------------------------------
    spec_maker = SpectrogramMaker(
        sr=SR,
        duration_sec=DURATION_SEC,
        n_mels=N_MELS,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        noise_reduction=NOISE_REDUCTION,
    )

    wav_augmenter = WaveformAugmenter(
        enabled=WAV_AUG_ENABLED,
        sr=SR,
        p_noise=WAV_AUG_P_NOISE,
        noise_std_min=WAV_AUG_NOISE_STD_MIN,
        noise_std_max=WAV_AUG_NOISE_STD_MAX,
        p_pitch=WAV_AUG_P_PITCH,
        pitch_steps_min=WAV_AUG_PITCH_MIN,
        pitch_steps_max=WAV_AUG_PITCH_MAX,
        p_stretch=WAV_AUG_P_STRETCH,
        stretch_rate_min=WAV_AUG_STRETCH_MIN,
        stretch_rate_max=WAV_AUG_STRETCH_MAX,
    )

    spec_augmenter = Augmenter(
        enabled=SPEC_AUG_ENABLED,
        p_mask=SPEC_AUG_P_MASK,
        time_mask_max=SPEC_AUG_TIME_MASK_MAX,
        freq_mask_max=SPEC_AUG_FREQ_MASK_MAX,
    )

    ds_builder = NovelDatasetBuilder(
        spec=spec_maker,
        wav_aug=wav_augmenter,
        spec_aug=spec_augmenter,
        seed=SEED,
    )

    input_shape = spec_maker.get_input_shape()
    preprocessing_config = build_preprocessing_config(spec_maker=spec_maker)

    all_eval_results_list: list[dict[str, Any]] = []
    all_eval_results_by_name: dict[str, dict[str, Any]] = {}
    all_training_summaries: dict[str, dict[str, Any]] = {}

    inner_cv_config = get_inner_cv_config()
    primary_selection_metric = get_primary_selection_metric()

    best_params_by_model: dict[str, list[dict[str, Any]]] = {
        model_name: [] for model_name in MODELS_TO_RUN
    }
    nested_search_results_by_model: dict[str, list[dict[str, Any]]] = {
        model_name: [] for model_name in MODELS_TO_RUN
    }

    fold_metrics_by_model: dict[str, list[dict[str, Any]]] = {
        model_name: [] for model_name in MODELS_TO_RUN
    }
    fold_summaries_by_model: dict[str, list[dict[str, Any]]] = {
        model_name: [] for model_name in MODELS_TO_RUN
    }

    _save_json(build_search_summary(), run_dir / "nested_search_config.json")

    # ------------------------------------------------------------------
    # Step 3: outer-fold loop
    # ------------------------------------------------------------------
    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED,
    )

    for fold, (train_val_idx, test_idx) in enumerate(skf.split(X_all_paths, y_all), start=1):
        print(f"\n{'=' * 80}")
        print(f"  OUTER FOLD {fold}/{N_SPLITS}")
        print(f"{'=' * 80}")

        X_train_val_paths = X_all_paths[train_val_idx]
        y_train_val = y_all[train_val_idx]
        X_test_paths = X_all_paths[test_idx]
        y_test_labels = y_all[test_idx]

        # Keep a held-out outer validation split for:
        # 1) early stopping in the final outer-fold training
        # 2) threshold selection before test evaluation
        X_outer_train_paths, X_outer_val_paths, y_outer_train, y_outer_val = train_test_split(
            X_train_val_paths,
            y_train_val,
            test_size=INTERNAL_VAL_SIZE,
            stratify=y_train_val,
            random_state=SEED,
        )

        print(f"  [fold {fold}] Building final outer train/val/test arrays once...")

        train_split = ds_builder.build_split(
            X_outer_train_paths,
            y_outer_train,
            augment=True,
        )
        val_split = ds_builder.build_split(
            X_outer_val_paths,
            y_outer_val,
            augment=False,
        )
        test_split = ds_builder.build_split(
            X_test_paths,
            y_test_labels,
            augment=False,
        )

        print(f"  [fold {fold}] Building inner CV splits from outer-train only...")
        inner_splits = _build_inner_splits(
            ds_builder=ds_builder,
            X_paths=X_outer_train_paths,
            y_labels=y_outer_train,
            inner_cv_config=inner_cv_config,
        )

        # Keep current per-model artifact layout stable for registry compatibility.
        for model_name in MODELS_TO_RUN:
            npz_dir = run_dir / "npz" / model_name / f"fold_{fold}"
            npz_dir.mkdir(parents=True, exist_ok=True)

            ds_builder.save_npz(npz_dir / "train.npz", train_split)
            ds_builder.save_npz(npz_dir / "val.npz", val_split)
            ds_builder.save_npz(npz_dir / "test.npz", test_split)

            ds_builder.save_metadata_csv(npz_dir / "train_metadata.csv", train_split)
            ds_builder.save_metadata_csv(npz_dir / "val_metadata.csv", val_split)
            ds_builder.save_metadata_csv(npz_dir / "test_metadata.csv", test_split)

        if fold == 1:
            ds_builder.save_dataset_manifest(
                manifest_path=run_dir / "dataset_manifest.json",
                train_paths=list(map(Path, X_outer_train_paths)),
                train_labels=list(map(int, y_outer_train)),
                val_paths=list(map(Path, X_outer_val_paths)),
                val_labels=list(map(int, y_outer_val)),
                test_paths=list(map(Path, X_test_paths)),
                test_labels=list(map(int, y_test_labels)),
            )

        # --------------------------------------------------------------
        # Per-model nested search + retrain on this outer fold
        # --------------------------------------------------------------
        for model_idx, model_name in enumerate(MODELS_TO_RUN, start=1):
            print(f"\n{'#' * 80}")
            print(
                f"  OUTER FOLD {fold}/{N_SPLITS} | "
                f"MODEL {model_idx}/{len(MODELS_TO_RUN)}: {model_name.upper()}"
            )
            print(f"{'#' * 80}")

            default_params = _default_model_params()

            if NESTED_SEARCH_ENABLED:
                param_combinations = get_model_param_combinations(model_name)

                search_trainer = NovelTrainer(
                    epochs=SEARCH_EPOCHS,
                    batch_size=BATCH_SIZE,
                    patience=SEARCH_PATIENCE,
                    monitor="val_loss",
                )

                search_dir = run_dir / "nested_search" / model_name / f"outer_fold_{fold}"

                def build_model_fn(params: dict[str, Any], *, _model_name=model_name):
                    merged = {**default_params, **params}
                    return NovelModelFactory(seed=SEED).build_model(
                        model_name=_model_name,
                        input_shape=input_shape,
                        learning_rate=merged["learning_rate"],
                        dropout=merged["dropout"],
                        l2_weight=merged["l2_weight"],
                        dense_units=merged["dense_units"],
                        batch_norm=merged["batch_norm"],
                        freeze_backbone=merged["freeze_backbone"],
                        fine_tune_at=merged["fine_tune_at"],
                    )

                search_result = search_trainer.run_prebuilt_inner_search(
                    model_name=model_name,
                    param_grid=param_combinations,
                    inner_splits=inner_splits,
                    build_model_fn=build_model_fn,
                    score_model_fn=_score_inner_validation_fold,
                    search_dir=search_dir,
                    ranking_metric=primary_selection_metric,
                )

                _save_json(search_result, search_dir / "inner_search_results.json")

                searched_params = search_result.get("best_params") or {}
                best_params = {**default_params, **searched_params}

                nested_search_results_by_model[model_name].append(search_result)
                best_params_by_model[model_name].append(dict(best_params))

            else:
                best_params = dict(default_params)
                best_params_by_model[model_name].append(dict(best_params))

            tf.keras.backend.clear_session()
            gc.collect()
            set_seeds(SEED)

            model = NovelModelFactory(seed=SEED).build_model(
                model_name=model_name,
                input_shape=input_shape,
                learning_rate=best_params["learning_rate"],
                dropout=best_params["dropout"],
                l2_weight=best_params["l2_weight"],
                dense_units=best_params["dense_units"],
                batch_norm=best_params["batch_norm"],
                freeze_backbone=best_params["freeze_backbone"],
                fine_tune_at=best_params["fine_tune_at"],
            )

            trainer = NovelTrainer(
                epochs=EPOCHS,
                batch_size=best_params["batch_size"],
                patience=PATIENCE,
                monitor="val_loss",
            )

            model_dir = run_dir / "models" / model_name / f"fold_{fold}"
            training_summary = trainer.fit(
                model=model,
                X_train=train_split.X,
                y_train=train_split.y,
                X_val=val_split.X,
                y_val=val_split.y,
                model_dir=model_dir,
                history_path=model_dir / "history.csv",
            )
            fold_summaries_by_model[model_name].append(training_summary)

            best_model = tf.keras.models.load_model(str(model_dir / "best_model.keras"))

            eval_dir = run_dir / "evaluation" / model_name / f"fold_{fold}"
            gradcam_dir = run_dir / "gradcam" / model_name / f"fold_{fold}"

            evaluator = NovelEvaluator(
                gradcam_layer_name=GRADCAM_TARGET_LAYER,
                gradcam_per_class=GRADCAM_PER_CLASS,
                gradcam_alpha=GRADCAM_ALPHA,
                specificity_floor=SPECIFICITY_FLOOR,
                aggregation=AGGREGATION_MODE,
            )

            eval_result = evaluator.evaluate_model(
                model=best_model,
                model_name=model_name,
                X_val=val_split.X,
                y_val=val_split.y,
                X_test=test_split.X,
                y_test=test_split.y,
                eval_dir=eval_dir,
                gradcam_dir=gradcam_dir,
                val_metadata=val_split.metadata,
                test_metadata=test_split.metadata,
            )

            if eval_result is None:
                raise RuntimeError(
                    f"evaluate_model() returned None for model '{model_name}' fold {fold}."
                )

            if not isinstance(eval_result, dict):
                raise RuntimeError(
                    f"evaluate_model() returned {type(eval_result)} instead of dict "
                    f"for model '{model_name}' fold {fold}."
                )

            fold_metrics_by_model[model_name].append(eval_result)

            del model, best_model
            gc.collect()

        del train_split, val_split, test_split, inner_splits
        gc.collect()

    # ------------------------------------------------------------------
    # Step 3c: aggregate fold outputs per model
    # ------------------------------------------------------------------
    for model_idx, model_name in enumerate(MODELS_TO_RUN, start=1):
        print(f"\n{'#' * 80}")
        print(f"  AGGREGATING MODEL {model_idx}/{len(MODELS_TO_RUN)}: {model_name.upper()}")
        print(f"{'#' * 80}")

        model_fold_metrics = fold_metrics_by_model[model_name]
        model_fold_summaries = fold_summaries_by_model[model_name]

        agg_eval_result = aggregate_fold_metrics(model_fold_metrics, model_name=model_name)
        all_eval_results_list.append(agg_eval_result)
        all_eval_results_by_name[model_name] = agg_eval_result

        agg_training_summary = {
            "epochs_ran": _mean_numeric([s.get("epochs_ran") for s in model_fold_summaries]),
            "best_epoch": _mean_numeric([s.get("best_epoch") for s in model_fold_summaries]),
            "best_val_accuracy": _mean_numeric([s.get("best_val_accuracy") for s in model_fold_summaries]),
            "final_train_loss": _mean_numeric([s.get("final_train_loss") for s in model_fold_summaries]),
            "final_val_loss": _mean_numeric([s.get("final_val_loss") for s in model_fold_summaries]),
            "final_train_accuracy": _mean_numeric([s.get("final_train_accuracy") for s in model_fold_summaries]),
            "final_val_accuracy": _mean_numeric([s.get("final_val_accuracy") for s in model_fold_summaries]),
            "grid_search_params": {
                "selection_metric": primary_selection_metric,
                "best_params_by_fold": best_params_by_model[model_name],
                "search_results_path": (
                    f"nested_search/{model_name}"
                    if NESTED_SEARCH_ENABLED
                    else None
                ),
            } if NESTED_SEARCH_ENABLED else None,
        }
        all_training_summaries[model_name] = agg_training_summary

        metadata = build_model_metadata(
            model_name=model_name,
            eval_result=agg_eval_result,
            training_summary=agg_training_summary,
            input_shape=input_shape,
            preprocessing_config=preprocessing_config,
            gradcam_layer=GRADCAM_TARGET_LAYER,
        )
        save_model_metadata(
            metadata,
            run_dir / "models" / model_name / "metadata_aggregated.json",
        )


    # ------------------------------------------------------------------
    # Step 4: final full-data refit/export
    # ------------------------------------------------------------------
    print("\n[Step 4] Final full-data refit/export...")

    print("  Building full-data training arrays for serving models...")
    final_train_split = ds_builder.build_split(
        X_all_paths,
        y_all,
        augment=True,
    )

    print("  Building full-data reporting arrays for serving Grad-CAM...")
    final_report_split = ds_builder.build_split(
        X_all_paths,
        y_all,
        augment=False,
    )

    final_refit_summaries: dict[str, dict[str, Any]] = {}

    for model_idx, model_name in enumerate(MODELS_TO_RUN, start=1):
        print(f"\n{'#' * 80}")
        print(f"  FINAL REFIT {model_idx}/{len(MODELS_TO_RUN)}: {model_name.upper()}")
        print(f"{'#' * 80}")

        final_params = _select_final_params(
            params_by_fold=best_params_by_model[model_name],
            fallback_params=_default_model_params(),
        )

        tf.keras.backend.clear_session()
        gc.collect()
        set_seeds(SEED)

        final_model = NovelModelFactory(seed=SEED).build_model(
            model_name=model_name,
            input_shape=input_shape,
            learning_rate=final_params["learning_rate"],
            dropout=final_params["dropout"],
            l2_weight=final_params["l2_weight"],
            dense_units=final_params["dense_units"],
            batch_norm=final_params["batch_norm"],
            freeze_backbone=final_params["freeze_backbone"],
            fine_tune_at=final_params["fine_tune_at"],
        )

        final_model_dir = run_dir / "models" / model_name

        final_trainer = NovelTrainer(
            epochs=EPOCHS,
            batch_size=final_params["batch_size"],
            patience=PATIENCE,
            monitor="val_loss",
        )

        final_refit_summary = final_trainer.fit_final_model(
            model=final_model,
            X_train=final_train_split.X,
            y_train=final_train_split.y,
            model_dir=final_model_dir,
            history_path=final_model_dir / "serving_history.csv",
            verbose=1,
            checkpoint_name="serving_model.keras",
        )
        final_refit_summaries[model_name] = final_refit_summary

        aggregated_result = all_eval_results_by_name[model_name]

        serving_metadata = {
            "model_name": model_name,
            "selected_final_params": final_params,
            "selection_metric": primary_selection_metric if NESTED_SEARCH_ENABLED else None,
            "best_params_by_fold": best_params_by_model[model_name],
            "final_refit_training_summary": final_refit_summary,
            "input_shape": list(input_shape),
            "preprocessing": preprocessing_config,
            "gradcam_target_layer": GRADCAM_TARGET_LAYER,
            "serving_model_path": "serving_model.keras",
        }
        _save_json(serving_metadata, final_model_dir / "serving_metadata.json")

        serving_thresholds = {
            "model_name": model_name,
            "source": "mean_outer_fold_thresholds",
            "selection_metric": primary_selection_metric if NESTED_SEARCH_ENABLED else None,
            "aggregation_mode": aggregated_result.get("aggregation"),
            "evaluation_level": aggregated_result.get("evaluation_level"),
            "thresholds": {
                "default_threshold": aggregated_result["thresholds"].get("default_threshold"),
                "screening_threshold": aggregated_result["thresholds"].get("screening_threshold"),
                "balanced_threshold": aggregated_result["thresholds"].get("balanced_threshold"),
                "selected_threshold": aggregated_result["thresholds"].get("selected_threshold"),
            },
        }
        _save_json(serving_thresholds, final_model_dir / "serving_thresholds.json")

        # --------------------------------------------------------------
        # Final-model Grad-CAM for serving model
        # --------------------------------------------------------------
        serving_model = tf.keras.models.load_model(str(final_model_dir / "serving_model.keras"))

        serving_gradcam_dir = run_dir / "gradcam" / model_name / "serving_model"
        serving_gradcam_paths = generate_gradcam_examples(
            model=serving_model,
            X=final_report_split.X,
            y=final_report_split.y,
            output_dir=serving_gradcam_dir,
            model_name=f"{model_name}_serving",
            target_layer_name=GRADCAM_TARGET_LAYER,
            n_per_class=GRADCAM_PER_CLASS,
            alpha=GRADCAM_ALPHA,
        )

        # --------------------------------------------------------------
        # Serving report
        # --------------------------------------------------------------
        serving_report = {
            "model_name": model_name,
            "serving_model_path": "serving_model.keras",
            "serving_metadata_path": "serving_metadata.json",
            "serving_thresholds_path": "serving_thresholds.json",
            "serving_gradcam_dir": (
                _relative_to_run(run_dir, serving_gradcam_dir)
                if serving_gradcam_dir.exists()
                else None
            ),
            "serving_gradcam_saved": int(len(serving_gradcam_paths)),
            "serving_gradcam_examples": [
                _relative_to_run(run_dir, p) for p in serving_gradcam_paths
            ],
            # These are still the honest metrics to show in the frontend:
            # cross-validated aggregate results, not re-fit-on-all-data metrics.
            "cv_summary": {
                "evaluation_level": aggregated_result.get("evaluation_level"),
                "aggregation_mode": aggregated_result.get("aggregation"),
                "validation_default_metrics": aggregated_result.get("validation", {}).get("default", {}).get("metrics", {}),
                "validation_screening_metrics": aggregated_result.get("validation", {}).get("screening", {}).get("metrics", {}),
                "validation_balanced_metrics": aggregated_result.get("validation", {}).get("balanced", {}).get("metrics", {}),
                "test_default_metrics": aggregated_result.get("test", {}).get("default", {}).get("metrics", {}),
                "test_screening_metrics": aggregated_result.get("test", {}).get("screening", {}).get("metrics", {}),
                "test_balanced_metrics": aggregated_result.get("test", {}).get("balanced", {}).get("metrics", {}),
            },
        }
        _save_json(serving_report, final_model_dir / "serving_report.json")

        all_training_summaries[model_name]["final_refit"] = final_refit_summary
        all_training_summaries[model_name]["selected_final_params"] = final_params
        all_training_summaries[model_name]["serving_thresholds"] = serving_thresholds
        all_training_summaries[model_name]["serving_report"] = {
            "serving_gradcam_saved": int(len(serving_gradcam_paths)),
            "serving_report_path": f"models/{model_name}/serving_report.json",
        }

        del serving_model, final_model
        gc.collect()

    del final_train_split, final_report_split
    gc.collect()

    # ------------------------------------------------------------------
    # Step 5: leaderboard and registry
    # ------------------------------------------------------------------
    print("\n[Step 5] Building final leaderboard and registry...")

    leaderboard_rows = build_leaderboard(all_eval_results_list)
    save_leaderboard(leaderboard_rows, run_dir / "leaderboard.csv")

    registry = build_registry(
        run_id=run_id,
        run_dir=run_dir,
        models_results=all_eval_results_list,
        training_summaries=all_training_summaries,
        preprocessing_config=preprocessing_config,
    )
    save_registry(registry, run_dir / "registry.json")

    end_time = datetime.now()
    dataset_stats = {
        "total_samples": int(len(wav_paths)),
        "pd_total": int((y_all == 1).sum()),
        "control_total": int((y_all == 0).sum()),
        "k_folds": int(N_SPLITS),
    }

    summary = build_run_summary(
        run_id=run_id,
        models_results=all_eval_results_list,
        training_summaries=all_training_summaries,
        dataset_stats=dataset_stats,
        run_config=build_run_config(),
        start_time=start_time,
        end_time=end_time,
    )
    save_run_summary(summary, run_dir / "run_summary.json")

    # ------------------------------------------------------------------
    # Step 6: final report
    # ------------------------------------------------------------------
    print_final_leaderboard(all_eval_results_by_name)

    duration = (end_time - start_time).total_seconds()
    print(f"\n{'=' * 80}")
    print("  PIPELINE 2 RUN COMPLETE")
    print(f"{'=' * 80}")
    print(f"  Run ID:          {run_id}")
    print(f"  Duration:        {_format_duration(duration)}")
    print(f"  Models trained:  {len(MODELS_TO_RUN)}")
    print(f"  Best model:      {registry.get('default_model', 'N/A')}")
    print(f"  Output dir:      {run_dir}")
    print("\n  DONE")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
