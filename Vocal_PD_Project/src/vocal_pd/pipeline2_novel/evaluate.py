from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

from .thresholds import (
    compute_all_thresholds,
    compute_metrics_at_threshold,
    print_threshold_table,
)
from .GradCAM import generate_gradcam_examples


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _coerce_metadata_df(metadata: Any) -> pd.DataFrame | None:
    """
    Normalize optional metadata input into a pandas DataFrame.

    Supported inputs
    ----------------
    - None
    - pandas DataFrame
    - an object exposing a `.metadata` attribute, such as NovelDatasetSplit
    """
    if metadata is None:
        return None

    if isinstance(metadata, pd.DataFrame):
        return metadata.reset_index(drop=True).copy()

    if hasattr(metadata, "metadata"):
        meta = getattr(metadata, "metadata")
        if isinstance(meta, pd.DataFrame):
            return meta.reset_index(drop=True).copy()

    raise TypeError(
        "metadata must be None, a pandas DataFrame, or an object exposing "
        "a `.metadata` DataFrame."
    )


def _validate_prediction_lengths(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metadata: pd.DataFrame | None,
) -> None:
    """
    Validate alignment between labels, probabilities, and metadata.
    """
    if len(y_true) != len(y_prob):
        raise ValueError(
            f"y_true and y_prob length mismatch: {len(y_true)} vs {len(y_prob)}"
        )

    if metadata is not None and len(metadata) != len(y_true):
        raise ValueError(
            "metadata must have one row per prediction. "
            f"Got len(metadata)={len(metadata)} and len(y_true)={len(y_true)}."
        )


def _predict_probabilities(model, X: np.ndarray) -> np.ndarray:
    """
    Run a direct forward pass and return 1D probabilities.

    Why this is used
    ----------------
    Using model(..., training=False) is lighter than repeated model.predict(...)
    calls inside loops and helps reduce TensorFlow retracing noise.
    """
    outputs = model(X, training=False)
    outputs = np.asarray(outputs)
    return outputs.reshape(-1).astype(float)


def _aggregate_predictions_to_file_level(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metadata: pd.DataFrame | None,
    aggregation: str = "mean",
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Aggregate chunk predictions back to file level when metadata is available.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if metadata is None or metadata.empty or "file_id" not in metadata.columns:
        fallback_df = pd.DataFrame(
            {
                "file_id": [f"chunk_{i}" for i in range(len(y_true))],
                "sample_id": [f"chunk_{i}" for i in range(len(y_true))],
                "label": y_true.astype(int),
                "probability": y_prob.astype(float),
                "n_chunks": np.ones(len(y_true), dtype=int),
                "aggregation": ["chunk_level_fallback"] * len(y_true),
            }
        )
        return y_true, y_prob, fallback_df

    df = metadata.reset_index(drop=True).copy()
    df["y_true"] = y_true.astype(int)
    df["y_prob"] = y_prob.astype(float)

    if "sample_id" not in df.columns:
        df["sample_id"] = df["file_id"].astype(str)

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
            sample_id=("sample_id", "first"),
            label=("y_true", "first"),
            probability=("y_prob", prob_agg),
            n_chunks=("y_true", "size"),
        )
        .copy()
    )
    grouped["label"] = grouped["label"].astype(int)
    grouped["aggregation"] = aggregation

    return (
        grouped["label"].to_numpy(dtype=int),
        grouped["probability"].to_numpy(dtype=float),
        grouped,
    )


def _build_prediction_table(
    aggregated_df: pd.DataFrame,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    """
    Build a prediction table with outputs at all threshold modes.
    """
    df = aggregated_df.copy()

    default_t = float(thresholds["default_threshold"])
    screening_t = float(thresholds["screening_threshold"])
    balanced_t = float(thresholds["balanced_threshold"])

    df["pred_default"] = (df["probability"] >= default_t).astype(int)
    df["pred_screening"] = (df["probability"] >= screening_t).astype(int)
    df["pred_balanced"] = (df["probability"] >= balanced_t).astype(int)

    return df


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    title: str,
    out_path: Path,
) -> None:
    """
    Save a confusion matrix at the specified threshold.
    """
    y_pred = (np.asarray(y_prob) >= float(threshold)).astype(int)

    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    disp = ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=["Control", "PD"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    disp.ax_.set_title(title)
    disp.ax_.set_xlabel("Predicted label")
    disp.ax_.set_ylabel("True label")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _save_roc_curve_plot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """
    Save an ROC curve plot.
    """
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    RocCurveDisplay.from_predictions(
        y_true,
        y_prob,
        name=title,
        ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _print_confusion_matrix_to_terminal(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    mode_label: str,
) -> None:
    """
    Print a labeled confusion matrix to the terminal.
    """
    y_pred = (np.asarray(y_prob) >= float(threshold)).astype(int)

    cm_df = pd.crosstab(
        pd.Series(y_true, name="True").map({0: "Control", 1: "PD"}),
        pd.Series(y_pred, name="Pred").map({0: "Control", 1: "PD"}),
        rownames=["True"],
        colnames=["Pred"],
        dropna=False,
    ).reindex(index=["Control", "PD"], columns=["Control", "PD"], fill_value=0)

    print(f"\nConfusion matrix ({mode_label})")
    print(
        pd.DataFrame(
            cm_df.to_numpy(),
            index=["True Control", "True PD"],
            columns=["Pred Control", "Pred PD"],
        ).to_string()
    )


# ---------------------------------------------------------------------------
# Leaderboard printing
# ---------------------------------------------------------------------------

def print_final_leaderboard(all_eval_results: dict[str, dict]) -> None:
    """
    Print a compact final leaderboard across all models.
    """
    if not all_eval_results:
        print("\n[INFO] No evaluation results available for leaderboard.")
        return

    rows: list[dict[str, Any]] = []

    for model_name, result in all_eval_results.items():
        test_default = result["test"]["default"]["metrics"]
        test_screening = result["test"]["screening"]["metrics"]
        test_balanced = result["test"]["balanced"]["metrics"]

        rows.append(
            {
                "model_name": model_name,
                "default_threshold": float(result["thresholds"]["default_threshold"]),
                "screening_threshold": float(result["thresholds"]["screening_threshold"]),
                "balanced_threshold": float(result["thresholds"]["balanced_threshold"]),
                "test_default_auc": float(test_default["roc_auc"]),
                "test_default_f1": float(test_default["f1"]),
                "test_screening_f2": float(test_screening["f2"]),
                "test_screening_recall": float(test_screening["recall"]),
                "test_screening_specificity": float(test_screening["specificity"]),
                "test_balanced_f1": float(test_balanced["f1"]),
                "test_balanced_bal_acc": float(test_balanced["balanced_accuracy"]),
            }
        )

    df = pd.DataFrame(rows).sort_values(
        by=["test_screening_f2", "test_default_auc", "test_balanced_f1"],
        ascending=[False, False, False],
        ignore_index=True,
    )

    print("\n" + "=" * 110)
    print("FINAL LEADERBOARD")
    print("=" * 110)
    try:
        print(df.to_string(index=False))
    except Exception:
        print(df)


# ---------------------------------------------------------------------------
# Main evaluator
# ---------------------------------------------------------------------------

@dataclass
class NovelEvaluator:
    """
    Evaluation helper for Pipeline 2 models.
    """

    gradcam_layer_name: str = "gradcam_target"
    gradcam_per_class: int = 3
    gradcam_alpha: float = 0.4
    specificity_floor: float = 0.25
    aggregation: str = "mean"

    def evaluate_model(
        self,
        model,
        model_name: str,
        X_val: np.ndarray,
        y_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        eval_dir: Path,
        gradcam_dir: Path,
        val_metadata: Any = None,
        test_metadata: Any = None,
    ) -> dict[str, Any]:
        """
        Run the full evaluation pipeline for one trained model.
        """
        eval_dir = Path(eval_dir)
        gradcam_dir = Path(gradcam_dir)
        eval_dir.mkdir(parents=True, exist_ok=True)
        gradcam_dir.mkdir(parents=True, exist_ok=True)

        y_val = np.asarray(y_val, dtype=int)
        y_test = np.asarray(y_test, dtype=int)

        val_meta_df = _coerce_metadata_df(val_metadata)
        test_meta_df = _coerce_metadata_df(test_metadata)

        # ------------------------------------------------------------------
        # Prediction step
        # ------------------------------------------------------------------
        print(f"\n  [{model_name}] Generating predictions...")
        val_prob_chunk = _predict_probabilities(model, X_val)
        test_prob_chunk = _predict_probabilities(model, X_test)

        _validate_prediction_lengths(y_val, val_prob_chunk, val_meta_df)
        _validate_prediction_lengths(y_test, test_prob_chunk, test_meta_df)

        # ------------------------------------------------------------------
        # Optional aggregation to file level
        # ------------------------------------------------------------------
        val_y_eval, val_prob_eval, val_eval_df = _aggregate_predictions_to_file_level(
            y_true=y_val,
            y_prob=val_prob_chunk,
            metadata=val_meta_df,
            aggregation=self.aggregation,
        )
        test_y_eval, test_prob_eval, test_eval_df = _aggregate_predictions_to_file_level(
            y_true=y_test,
            y_prob=test_prob_chunk,
            metadata=test_meta_df,
            aggregation=self.aggregation,
        )

        is_aggregated = (
            val_meta_df is not None
            and not val_meta_df.empty
            and "file_id" in val_meta_df.columns
        )

        if is_aggregated:
            print(
                f"  [{model_name}] Aggregated validation predictions to "
                f"{len(val_eval_df)} file-level samples."
            )
            print(
                f"  [{model_name}] Aggregated test predictions to "
                f"{len(test_eval_df)} file-level samples."
            )
        else:
            print(
                f"  [{model_name}] Metadata not provided; evaluation is using "
                f"chunk-level predictions."
            )

        print(
            f"  [{model_name}] Validation count summary: "
            f"{len(y_val)} chunks -> {len(val_y_eval)} "
            f"{'files' if is_aggregated else 'items'}"
        )
        print(
            f"  [{model_name}] Test count summary: "
            f"{len(y_test)} chunks -> {len(test_y_eval)} "
            f"{'files' if is_aggregated else 'items'}"
        )

        # ------------------------------------------------------------------
        # Threshold computation on validation predictions
        # ------------------------------------------------------------------
        print(f"  [{model_name}] Computing thresholds on validation set...")
        val_threshold_results = compute_all_thresholds(
            y_true=val_y_eval,
            y_prob=val_prob_eval,
            specificity_floor=self.specificity_floor,
        )

        default_t = float(val_threshold_results["default"]["threshold"])
        screening_t = float(val_threshold_results["screening"]["threshold"])
        balanced_t = float(val_threshold_results["balanced"]["threshold"])

        print_threshold_table(
            model_name=model_name,
            threshold_results=val_threshold_results,
            dataset_label="VALIDATION",
        )

        # ------------------------------------------------------------------
        # Test evaluation at all threshold modes
        # ------------------------------------------------------------------
        print(f"  [{model_name}] Evaluating test set at all thresholds...")

        test_results = {
            "default": {
                "threshold": default_t,
                "metrics": compute_metrics_at_threshold(
                    test_y_eval, test_prob_eval, default_t
                ),
                "reason": "Standard 0.50 decision boundary",
            },
            "screening": {
                "threshold": screening_t,
                "metrics": compute_metrics_at_threshold(
                    test_y_eval, test_prob_eval, screening_t
                ),
                "reason": val_threshold_results["screening"]["reason"],
            },
            "balanced": {
                "threshold": balanced_t,
                "metrics": compute_metrics_at_threshold(
                    test_y_eval, test_prob_eval, balanced_t
                ),
                "reason": val_threshold_results["balanced"]["reason"],
            },
        }

        print_threshold_table(
            model_name=model_name,
            threshold_results=test_results,
            dataset_label="TEST",
        )

        _print_confusion_matrix_to_terminal(
            test_y_eval,
            test_prob_eval,
            default_t,
            mode_label="default threshold",
        )
        _print_confusion_matrix_to_terminal(
            test_y_eval,
            test_prob_eval,
            screening_t,
            mode_label="screening threshold",
        )
        _print_confusion_matrix_to_terminal(
            test_y_eval,
            test_prob_eval,
            balanced_t,
            mode_label="balanced threshold",
        )

        # ------------------------------------------------------------------
        # Save evaluation plots
        # ------------------------------------------------------------------
        print(f"  [{model_name}] Saving confusion matrix plots...")
        _save_confusion_matrix_plot(
            y_true=test_y_eval,
            y_prob=test_prob_eval,
            threshold=default_t,
            title=f"{model_name} - Confusion Matrix (Default)",
            out_path=eval_dir / "confusion_matrix_default.png",
        )
        _save_confusion_matrix_plot(
            y_true=test_y_eval,
            y_prob=test_prob_eval,
            threshold=screening_t,
            title=f"{model_name} - Confusion Matrix (Screening)",
            out_path=eval_dir / "confusion_matrix_screening.png",
        )
        _save_confusion_matrix_plot(
            y_true=test_y_eval,
            y_prob=test_prob_eval,
            threshold=balanced_t,
            title=f"{model_name} - Confusion Matrix (Balanced)",
            out_path=eval_dir / "confusion_matrix_balanced.png",
        )

        print(f"  [{model_name}] Saving ROC curve...")
        _save_roc_curve_plot(
            y_true=test_y_eval,
            y_prob=test_prob_eval,
            title=f"{model_name} - ROC Curve",
            out_path=eval_dir / "roc_curve.png",
        )

        # ------------------------------------------------------------------
        # Save prediction tables
        # ------------------------------------------------------------------
        thresholds_payload = {
            "default_threshold": default_t,
            "screening_threshold": screening_t,
            "balanced_threshold": balanced_t,
        }

        val_pred_table = _build_prediction_table(
            aggregated_df=val_eval_df,
            thresholds=thresholds_payload,
        )
        test_pred_table = _build_prediction_table(
            aggregated_df=test_eval_df,
            thresholds=thresholds_payload,
        )

        val_pred_table.to_csv(eval_dir / "validation_predictions.csv", index=False)
        test_pred_table.to_csv(eval_dir / "test_predictions.csv", index=False)

        if val_meta_df is not None:
            val_chunk_df = val_meta_df.copy()
            val_chunk_df["label"] = y_val.astype(int)
            val_chunk_df["probability"] = val_prob_chunk.astype(float)
            val_chunk_df.to_csv(eval_dir / "validation_chunk_predictions.csv", index=False)

        if test_meta_df is not None:
            test_chunk_df = test_meta_df.copy()
            test_chunk_df["label"] = y_test.astype(int)
            test_chunk_df["probability"] = test_prob_chunk.astype(float)
            test_chunk_df.to_csv(eval_dir / "test_chunk_predictions.csv", index=False)

        # ------------------------------------------------------------------
        # Grad-CAM generation
        # ------------------------------------------------------------------
        print(f"  [{model_name}] Generating Grad-CAM examples...")
        gradcam_count = 0
        try:
            gradcam_paths = generate_gradcam_examples(
                model=model,
                X=X_test,
                y=y_test,
                output_dir=gradcam_dir,
                model_name=model_name,
                target_layer_name=self.gradcam_layer_name,
                n_per_class=self.gradcam_per_class,
                alpha=self.gradcam_alpha,
            )
            gradcam_count = int(len(gradcam_paths))
            print(
                f"  [{model_name}] Saved {gradcam_count} Grad-CAM figures to {gradcam_dir}"
            )
        except Exception as exc:
            print(f"  [{model_name}] [WARN] Grad-CAM generation failed: {exc}")

        # ------------------------------------------------------------------
        # Structured metrics payload
        # ------------------------------------------------------------------
        metrics_payload = {
            "model_name": model_name,
            "evaluation_level": "file_level" if is_aggregated else "chunk_level",
            "aggregation": self.aggregation if is_aggregated else "none",
            "n_validation_chunks": int(len(y_val)),
            "n_test_chunks": int(len(y_test)),
            "n_validation_items": int(len(val_y_eval)),
            "n_test_items": int(len(test_y_eval)),
            "n_validation_files": int(len(val_y_eval)) if is_aggregated else None,
            "n_test_files": int(len(test_y_eval)) if is_aggregated else None,
            "gradcam_level": "chunk_level",
            "thresholds": {
                "default_threshold": default_t,
                "screening_threshold": screening_t,
                "balanced_threshold": balanced_t,
                "selected_threshold": screening_t,
            },
            "validation": val_threshold_results,
            "test": test_results,
            "gradcam_saved": gradcam_count,
        }

        with (eval_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

        return metrics_payload
