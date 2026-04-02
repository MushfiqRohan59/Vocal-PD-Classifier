from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import joblib
import librosa
import numpy as np
import pandas as pd
import tensorflow as tf
import shap

from vocal_pd.pipeline1_classic.frontend_features import (
    build_pipeline1_features_from_metadata,
)
from vocal_pd.pipeline2_novel.GradCAM import gradcam_heatmap, save_gradcam_figure
from vocal_pd.pipeline2_novel.datasets import NovelDatasetBuilder
from vocal_pd.pipeline2_novel.spectrograms import SpectrogramMaker


# ============================================================================
# Dataclasses
# ============================================================================

@dataclass
class LoadedServingModel:
    model_name: str
    model: tf.keras.Model
    thresholds: dict[str, Any]
    metadata: dict[str, Any]
    registry_entry: dict[str, Any]


@dataclass
class LoadedClassicModel:
    model_name: str
    model: Any
    metadata: dict[str, Any]
    registry_entry: dict[str, Any]


# ============================================================================
# Generic helpers
# ============================================================================

def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_path(base_dir: Path, path_value: str | None) -> Path | None:
    if not path_value:
        return None
        
    # 1. Normalize Windows backslashes to Linux forward slashes
    path_str = str(path_value).replace("\\", "/")
    
    # 2. Grab the name of the current run directory (e.g., 'pipeline_1_2026...')
    base_name = base_dir.name
    
    # 3. If the absolute Windows path contains the run directory, 
    # slice off everything before it so we only have the relative part.
    # Example: "C:/.../pipeline_1_xyz/models/LogReg.pkl" -> "models/LogReg.pkl"
    if f"{base_name}/" in path_str:
        rel_part = path_str.split(f"{base_name}/")[-1]
        return base_dir / rel_part
        
    # Fallback for paths that are already relative or valid Linux absolute paths
    p = Path(path_str)
    if p.is_absolute() and p.exists():
        return p
        
    return base_dir / p


def _load_python_model(path: Path) -> Any:
    try:
        return joblib.load(path)
    except Exception:
        pass

    with path.open("rb") as f:
        return pickle.load(f)


# ============================================================================
# Pipeline 2 registry / model loading
# ============================================================================

def load_pipeline2_registry(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    return _read_json(run_dir / "registry.json")


def load_pipeline2_models(run_dir: str | Path) -> dict[str, LoadedServingModel]:
    run_dir = Path(run_dir)
    registry = load_pipeline2_registry(run_dir)

    loaded: dict[str, LoadedServingModel] = {}

    for model_name in registry.get("models_order", []):
        entry = registry.get("models", {}).get(model_name, {})

        serving_model_path = entry.get("serving_model_path")
        if not serving_model_path:
            continue

        model_path = _resolve_path(run_dir, serving_model_path)
        if model_path is None or not model_path.exists():
            continue

        model = tf.keras.models.load_model(model_path)

        serving_thresholds_path = _resolve_path(
            run_dir,
            entry.get("serving_thresholds_path"),
        )
        if serving_thresholds_path is not None and serving_thresholds_path.exists():
            thresholds_payload = _read_json(serving_thresholds_path)
            thresholds = thresholds_payload.get("thresholds", {})
        else:
            thresholds = {
                "default_threshold": entry.get("default_threshold"),
                "screening_threshold": entry.get("screening_threshold"),
                "balanced_threshold": entry.get("balanced_threshold"),
                "selected_threshold": entry.get("selected_threshold"),
            }

        serving_metadata_path = _resolve_path(
            run_dir,
            entry.get("serving_metadata_path"),
        )
        metadata = (
            _read_json(serving_metadata_path)
            if serving_metadata_path is not None and serving_metadata_path.exists()
            else {}
        )

        loaded[model_name] = LoadedServingModel(
            model_name=model_name,
            model=model,
            thresholds=thresholds,
            metadata=metadata,
            registry_entry=entry,
        )

    return loaded


# ============================================================================
# Pipeline 1 registry / model loading
# ============================================================================

def load_pipeline1_registry(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    return _read_json(run_dir / "registry.json")


def load_pipeline1_models(run_dir: str | Path) -> dict[str, LoadedClassicModel]:
    run_dir = Path(run_dir)
    registry = load_pipeline1_registry(run_dir)

    loaded: dict[str, LoadedClassicModel] = {}

    for model_name, entry in registry.get("models", {}).items():
        artifact_path = _resolve_path(run_dir, entry.get("artifact_path"))
        if artifact_path is None or not artifact_path.exists():
            continue

        model = _load_python_model(artifact_path)

        metadata_path = _resolve_path(run_dir, entry.get("metadata_path"))
        metadata = (
            _read_json(metadata_path)
            if metadata_path is not None and metadata_path.exists()
            else {}
        )

        loaded[model_name] = LoadedClassicModel(
            model_name=model_name,
            model=model,
            metadata=metadata,
            registry_entry=entry,
        )

    return loaded


# ============================================================================
# Pipeline 2 prediction helpers
# ============================================================================

def _predict_chunk_probabilities(
    model: tf.keras.Model,
    chunks: np.ndarray,
) -> np.ndarray:
    chunks = np.asarray(chunks, dtype=np.float32)
    outputs = model(tf.convert_to_tensor(chunks), training=False)
    return np.asarray(outputs).reshape(-1).astype(float)


def _aggregate_probabilities(
    probs: np.ndarray,
    aggregation_mode: str = "mean",
) -> float:
    probs = np.asarray(probs, dtype=float).reshape(-1)

    if probs.size == 0:
        raise ValueError("No chunk probabilities were produced.")

    if aggregation_mode == "mean":
        return float(np.mean(probs))
    if aggregation_mode == "max":
        return float(np.max(probs))

    raise ValueError(
        f"Unsupported aggregation_mode='{aggregation_mode}'. "
        "Expected 'mean' or 'max'."
    )


def _resolve_threshold(
    thresholds: dict[str, Any],
    threshold_mode: str,
) -> float:
    key_by_mode = {
        "default": "default_threshold",
        "screening": "screening_threshold",
        "balanced": "balanced_threshold",
        "selected": "selected_threshold",
    }

    if threshold_mode not in key_by_mode:
        raise ValueError(
            f"Unsupported threshold_mode='{threshold_mode}'. "
            "Expected one of: default, screening, balanced, selected."
        )

    value = thresholds.get(key_by_mode[threshold_mode])
    if value is None:
        raise ValueError(f"Threshold '{key_by_mode[threshold_mode]}' is missing.")
    return float(value)


def _build_pipeline2_chunks_from_wav(
    wav_path: str | Path,
    preprocessing_config: dict[str, Any],
    hop_sec: float = 0.5,
) -> np.ndarray:
    wav_path = Path(wav_path)

    spec = SpectrogramMaker(
        sr=int(preprocessing_config["sr"]),
        duration_sec=float(preprocessing_config["duration_sec"]),
        n_mels=int(preprocessing_config["n_mels"]),
        n_fft=int(preprocessing_config["n_fft"]),
        hop_length=int(preprocessing_config["hop_length"]),
        noise_reduction=bool(preprocessing_config.get("noise_reduction", True)),
    )

    y_raw, sr = librosa.load(str(wav_path), sr=spec.sr, mono=True)

    max_abs = float(np.max(np.abs(y_raw))) if len(y_raw) > 0 else 0.0
    if max_abs > 0.0:
        y_raw = y_raw / max_abs

    if getattr(spec, "noise_reduction", False) and hasattr(spec, "_spectral_gate"):
        y_raw = spec._spectral_gate(y_raw)

    chunk_records = NovelDatasetBuilder._slice_waveform_into_chunks(
        waveform=y_raw,
        sr=sr,
        window_sec=spec.duration_sec,
        hop_sec=hop_sec,
    )

    chunk_tensors: list[np.ndarray] = []
    for chunk_info in chunk_records:
        logmel = spec.waveform_to_logmel(chunk_info["waveform"])
        chunk_tensors.append(logmel[..., np.newaxis].astype(np.float32))

    if not chunk_tensors:
        raise ValueError(f"No Pipeline 2 chunks could be generated from '{wav_path}'.")

    return np.stack(chunk_tensors, axis=0).astype(np.float32)


def _save_uploaded_gradcam(
    *,
    model_name: str,
    model: tf.keras.Model,
    chunks: np.ndarray,
    chunk_probabilities: np.ndarray,
    target_layer_name: str,
    output_dir: Path,
    alpha: float = 0.4,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if len(chunk_probabilities) == 0:
        return {
            "saved": False,
            "reason": "No chunk probabilities available.",
        }

    best_idx = int(np.argmax(chunk_probabilities))
    best_chunk = np.asarray(chunks[best_idx], dtype=np.float32)
    best_prob = float(chunk_probabilities[best_idx])

    try:
        heatmap = gradcam_heatmap(
            model=model,
            image=best_chunk,
            target_layer_name=target_layer_name,
        )

        out_path = output_dir / f"{model_name}_uploaded_gradcam_chunk_{best_idx:03d}.png"
        save_gradcam_figure(
            image=best_chunk,
            heatmap=heatmap,
            out_path=out_path,
            title=(
                f"{model_name} | uploaded WAV | chunk={best_idx} | "
                f"prob={best_prob:.3f}"
            ),
            alpha=alpha,
        )

        return {
            "saved": True,
            "chunk_index": best_idx,
            "chunk_probability": best_prob,
            "gradcam_path": str(out_path),
        }

    except Exception as e:
        return {
            "saved": False,
            "reason": str(e),
            "chunk_index": best_idx,
            "chunk_probability": best_prob,
        }


def predict_pipeline2_from_chunks(
    run_dir: str | Path,
    chunks: np.ndarray,
    threshold_mode: str = "selected",
    generate_gradcam: bool = True,
    gradcam_output_dir: str | Path | None = None,
    gradcam_alpha: float = 0.4,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    registry = load_pipeline2_registry(run_dir)
    loaded_models = load_pipeline2_models(run_dir)

    if not loaded_models:
        raise ValueError(f"No serving models found in registry for run_dir='{run_dir}'.")

    chunks = np.asarray(chunks, dtype=np.float32)

    payload: dict[str, Any] = {
        "pipeline": "pipeline2_novel",
        "run_id": registry.get("run_id"),
        "default_model": registry.get("default_model"),
        "frontend_mode": registry.get("frontend_mode"),
        "inference_mode": registry.get("inference_mode"),
        "threshold_mode": threshold_mode,
        "n_chunks": int(len(chunks)),
        "models": {},
    }

    if gradcam_output_dir is None:
        gradcam_output_dir = run_dir / "uploaded_gradcam"
    gradcam_output_dir = Path(gradcam_output_dir)

    for model_name in registry.get("models_order", []):
        loaded = loaded_models.get(model_name)
        if loaded is None:
            continue

        probs = _predict_chunk_probabilities(loaded.model, chunks)
        aggregation_mode = (
            loaded.registry_entry.get("aggregation_mode")
            or registry.get("preprocessing", {}).get("aggregation_mode")
            or "mean"
        )
        aggregated_prob = _aggregate_probabilities(
            probs,
            aggregation_mode=aggregation_mode,
        )

        threshold = _resolve_threshold(
            loaded.thresholds,
            threshold_mode=threshold_mode,
        )
        predicted_label = int(aggregated_prob >= threshold)

        model_payload: dict[str, Any] = {
            "model_name": model_name,
            "chunk_probabilities": [float(x) for x in probs.tolist()],
            "aggregated_probability": float(aggregated_prob),
            "aggregation_mode": aggregation_mode,
            "threshold_mode": threshold_mode,
            "threshold_used": float(threshold),
            "predicted_label": predicted_label,
            "predicted_class": "PD" if predicted_label == 1 else "Control",
        }

        if generate_gradcam:
            gradcam_payload = _save_uploaded_gradcam(
                model_name=model_name,
                model=loaded.model,
                chunks=chunks,
                chunk_probabilities=probs,
                target_layer_name=(
                    loaded.metadata.get("gradcam_target_layer")
                    or loaded.metadata.get("gradcam_layer")
                    or "gradcam_target"
                ),
                output_dir=gradcam_output_dir / model_name,
                alpha=gradcam_alpha,
            )
            model_payload["uploaded_gradcam"] = gradcam_payload

        payload["models"][model_name] = model_payload

    return payload


def predict_pipeline2_wav(
    wav_path: str | Path,
    run_dir: str | Path,
    threshold_mode: str = "selected",
    generate_gradcam: bool = True,
    gradcam_output_dir: str | Path | None = None,
    gradcam_alpha: float = 0.4,
    hop_sec: float = 0.5,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    registry = load_pipeline2_registry(run_dir)
    preprocessing = registry.get("preprocessing", {})

    chunks = _build_pipeline2_chunks_from_wav(
        wav_path=wav_path,
        preprocessing_config=preprocessing,
        hop_sec=hop_sec,
    )

    payload = predict_pipeline2_from_chunks(
        run_dir=run_dir,
        chunks=chunks,
        threshold_mode=threshold_mode,
        generate_gradcam=generate_gradcam,
        gradcam_output_dir=gradcam_output_dir,
        gradcam_alpha=gradcam_alpha,
    )
    payload["input_wav"] = str(wav_path)
    return payload


# ============================================================================
# Pipeline 1 prediction helpers
# ============================================================================

def _predict_classic_score(model: Any, X_row: pd.DataFrame) -> tuple[float, str]:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_row)
        classes = list(getattr(model, "classes_", [0, 1]))
        pos_idx = classes.index(1) if 1 in classes else -1
        return float(proba[0, pos_idx]), "predict_proba"

    if hasattr(model, "decision_function"):
        score = model.decision_function(X_row)
        score = np.asarray(score).reshape(-1)[0]
        return float(score), "decision_function"

    pred = model.predict(X_row)
    return float(np.asarray(pred).reshape(-1)[0]), "predict"


def _build_default_pipeline1_feature_row(
    wav_path: str | Path,
    model_metadata: dict[str, Any],
    *,
    age: float | int | None = None,
    sex: str | None = None,
) -> pd.DataFrame:
    return build_pipeline1_features_from_metadata(
        wav_path=wav_path,
        model_metadata=model_metadata,
        age=age,
        sex=sex,
    )


def predict_pipeline1_wav(
    wav_path: str | Path,
    run_dir: str | Path,
    *,
    age: float | int | None = None,
    sex: str | None = None,
    feature_builder_fn: Callable[..., pd.DataFrame] | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    registry = load_pipeline1_registry(run_dir)
    loaded_models = load_pipeline1_models(run_dir)

    if feature_builder_fn is None:
        feature_builder_fn = _build_default_pipeline1_feature_row

    payload: dict[str, Any] = {
        "pipeline": "pipeline1_classic",
        "run_id": registry.get("run_id"),
        "default_model": registry.get("default_model"),
        "input_wav": str(wav_path),
        "models": {},
    }

    for model_name, loaded in loaded_models.items():
        model_metadata = loaded.metadata or {}
        full_pipeline = loaded.model 

        X_row = feature_builder_fn(
            wav_path,
            model_metadata,
            age=age,
            sex=sex,
        )

        score, score_type = _predict_classic_score(full_pipeline, X_row)

        if score_type == "decision_function":
            threshold_used = 0.0
        else:
            threshold_used = float(
                loaded.registry_entry.get("selected_threshold")
                if loaded.registry_entry.get("selected_threshold") is not None
                else model_metadata.get("selected_threshold", 0.5)
            )

        predicted_label = int(score >= threshold_used)
        
        # --- ROBUST DYNAMIC SHAP FIX ---
        local_shap_features = []
        try:
            classifier = full_pipeline.named_steps.get('clf') or full_pipeline[-1]
            X_transformed = full_pipeline[:-1].transform(X_row)
            
            # Using a slightly more populated background for stability
            background = np.zeros((1, X_transformed.shape[1])) 

            def predict_fn(x):
                # Ensure we return a 2D array of probabilities [P(Control), P(PD)]
                if hasattr(classifier, 'predict_proba'):
                    return classifier.predict_proba(x)
                # Fallback for models that only have decision_function
                return classifier.predict(x).reshape(-1, 1)

            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(X_transformed, silent=True)
            
            # Handle the "PD" class impact specifically (usually index 1)
            # KernelExplainer returns a list of arrays for multi-output
            if isinstance(shap_values, list) and len(shap_values) > 1:
                # Get the first sample's features for the PD class
                vals = np.array(shap_values[1]).flatten()
            else:
                # Binary models might return a single array
                vals = np.array(shap_values).flatten()

            feature_names = X_row.columns.tolist()
            feature_impacts = []
            
            for i in range(len(feature_names)):
                feature_impacts.append({
                    "name": feature_names[i],
                    "value": float(vals[i]) # The explicit cast to float
                })
            
            # Sort by absolute impact and take top 5
            feature_impacts.sort(key=lambda x: abs(x["value"]), reverse=True)
            local_shap_features = feature_impacts[:5]
            
        except Exception as e:
            print(f"[SHAP ERROR] Extraction failed for {model_name}: {e}")
            local_shap_features = []
        # -------------------------------

        payload["models"][model_name] = {
            "model_name": model_name,
            "score": float(score),
            "score_type": score_type,
            "threshold_used": float(threshold_used),
            "predicted_label": predicted_label,
            "predicted_class": "PD" if predicted_label == 1 else "Control",
            "is_default": bool(loaded.registry_entry.get("is_default", False)),
            "local_shap_features": local_shap_features,
            "artifact_path": loaded.registry_entry.get("artifact_path"),
            "metadata_path": loaded.registry_entry.get("metadata_path"),
            "shap_dir": loaded.registry_entry.get("shap_dir"),
            "selected_threshold": model_metadata.get("selected_threshold"),
            "feature_columns": model_metadata.get("feature_columns", []),
        }

    return payload


# ============================================================================
# Combined frontend-facing helpers
# ============================================================================

def predict_uploaded_wav(
    wav_path: str | Path,
    *,
    pipeline2_run_dir: str | Path,
    pipeline1_run_dir: str | Path | None = None,
    pipeline1_feature_builder_fn: Callable[..., pd.DataFrame] | None = None,
    pipeline1_age: float | int | None = None,
    pipeline1_sex: str | None = None,
    threshold_mode: str = "selected",
    generate_pipeline2_gradcam: bool = True,
    pipeline2_gradcam_output_dir: str | Path | None = None,
    pipeline2_gradcam_alpha: float = 0.4,
    pipeline2_hop_sec: float = 0.5,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "input_wav": str(wav_path),
        "threshold_mode": threshold_mode,
    }

    if pipeline1_run_dir is not None:
        payload["pipeline1"] = predict_pipeline1_wav(
            wav_path=wav_path,
            run_dir=pipeline1_run_dir,
            age=pipeline1_age,
            sex=pipeline1_sex,
            feature_builder_fn=pipeline1_feature_builder_fn,
        )

    payload["pipeline2"] = predict_pipeline2_wav(
        wav_path=wav_path,
        run_dir=pipeline2_run_dir,
        threshold_mode=threshold_mode,
        generate_gradcam=generate_pipeline2_gradcam,
        gradcam_output_dir=pipeline2_gradcam_output_dir,
        gradcam_alpha=pipeline2_gradcam_alpha,
        hop_sec=pipeline2_hop_sec,
    )

    return payload


# ============================================================================
# Frontend asset helpers
# ============================================================================

def get_pipeline2_frontend_assets(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    registry = load_pipeline2_registry(run_dir)

    assets: dict[str, Any] = {
        "pipeline": "pipeline2_novel",
        "run_id": registry.get("run_id"),
        "default_model": registry.get("default_model"),
        "frontend_mode": registry.get("frontend_mode"),
        "inference_mode": registry.get("inference_mode"),
        "models_order": registry.get("models_order", []),
        "models": {},
    }

    for model_name, entry in registry.get("models", {}).items():
        assets["models"][model_name] = {
            "model_name": model_name,
            "is_default_model": entry.get("is_default_model"),
            "serving_model_path": entry.get("serving_model_path"),
            "serving_metadata_path": entry.get("serving_metadata_path"),
            "serving_thresholds_path": entry.get("serving_thresholds_path"),
            "metadata_path": entry.get("metadata_path"),
            "evaluation_root": entry.get("evaluation_root"),
            "gradcam_root": entry.get("gradcam_root"),
            "n_folds_found": entry.get("n_folds_found"),
            "fold_artifacts": entry.get("fold_artifacts", []),
            "validation_default_metrics": entry.get("validation_default_metrics"),
            "validation_screening_metrics": entry.get("validation_screening_metrics"),
            "validation_balanced_metrics": entry.get("validation_balanced_metrics"),
            "test_default_metrics": entry.get("test_default_metrics"),
            "test_screening_metrics": entry.get("test_screening_metrics"),
            "test_balanced_metrics": entry.get("test_balanced_metrics"),
            "default_threshold": entry.get("default_threshold"),
            "screening_threshold": entry.get("screening_threshold"),
            "balanced_threshold": entry.get("balanced_threshold"),
            "selected_threshold": entry.get("selected_threshold"),
            "gradcam_saved": entry.get("gradcam_saved"),
        }

    return assets


def get_pipeline1_frontend_assets(run_dir: str | Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    registry = load_pipeline1_registry(run_dir)

    assets: dict[str, Any] = {
        "pipeline": registry.get("pipeline_name", "pipeline1_classic"),
        "run_id": registry.get("run_id"),
        "default_model": registry.get("default_model"),
        "models": {},
    }

    for model_name, entry in registry.get("models", {}).items():
        metadata_path = _resolve_path(run_dir, entry.get("metadata_path"))
        metadata = (
            _read_json(metadata_path)
            if metadata_path is not None and metadata_path.exists()
            else {}
        )

        assets["models"][model_name] = {
            "model_name": model_name,
            "is_default": entry.get("is_default", False),
            "artifact_path": entry.get("artifact_path"),
            "metadata_path": entry.get("metadata_path"),
            "shap_dir": entry.get("shap_dir"),
            "selected_threshold": entry.get("selected_threshold"),
            "score_type": entry.get("score_type"),
            "threshold_metric": entry.get("threshold_metric"),
            "grid_refit_metric": entry.get("grid_refit_metric"),
            "best_params": entry.get("best_params"),
            "nested_mean_metrics": entry.get("nested_mean_metrics"),
            "nested_std_metrics": entry.get("nested_std_metrics"),
            "oof_default_metrics": entry.get("oof_default_metrics"),
            "oof_selected_metrics": entry.get("oof_selected_metrics"),
            "default_threshold": metadata.get("default_threshold"),
            "screening_threshold": metadata.get("screening_threshold"),
            "balanced_threshold": metadata.get("balanced_threshold"),
            "feature_columns": metadata.get("feature_columns", []),
            "metadata": metadata,
            "evaluation_dir": entry.get("evaluation_dir"),
            "metrics_json_path": entry.get("metrics_json_path"),
            "confusion_matrix_default_path": entry.get("confusion_matrix_default_path"),
            "confusion_matrix_screening_path": entry.get("confusion_matrix_screening_path"),
            "confusion_matrix_balanced_path": entry.get("confusion_matrix_balanced_path"),
            "confusion_matrix_selected_path": entry.get("confusion_matrix_selected_path"),
            "top15_feature_correlation_heatmap_path": entry.get("top15_feature_correlation_heatmap_path"),
            "top15_feature_correlation_csv_path": entry.get("top15_feature_correlation_csv_path"),
            "top15_feature_heatmap_path": entry.get("top15_feature_heatmap_path"),
        }

    return assets


def get_combined_frontend_assets(
    *,
    pipeline2_run_dir: str | Path,
    pipeline1_run_dir: str | Path | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "pipeline2": get_pipeline2_frontend_assets(pipeline2_run_dir),
    }

    if pipeline1_run_dir is not None:
        payload["pipeline1"] = get_pipeline1_frontend_assets(pipeline1_run_dir)

    return payload