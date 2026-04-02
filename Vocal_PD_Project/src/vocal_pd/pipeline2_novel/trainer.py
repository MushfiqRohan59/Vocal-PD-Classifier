# src/vocal_pd/pipeline2_novel/trainer.py
# ---------------------------------------------------------------------------
# Training wrapper for Pipeline 2 (Novel / Deep Learning).
#
# Encapsulates the Keras model.fit() call with:
#   - ModelCheckpoint (save best model by val_accuracy)
#   - EarlyStopping (restore best weights on plateau)
#   - Training history CSV export
#   - Structured terminal logging (start, progress, summary)
#
# Default hyperparameters:
#   - Epochs: 50 (configurable, grid-search-tunable)
#   - Batch size: 16 (configurable, grid-search-tunable)
#   - Early stopping patience: 7
#   - Monitor: val_accuracy
#
# Early stopping with best-weight restoration prevents overfitting,
# which is important on small datasets (81 samples).
# ---------------------------------------------------------------------------
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import tensorflow as tf

@dataclass
class NestedSearchTrialResult:
    """
    One hyperparameter trial aggregated across inner folds.

    This is intentionally lightweight and JSON/CSV-friendly so that
    run_pipeline_2.py and registry.py can later save or summarize it.
    """

    params: dict[str, Any]
    fold_scores: list[float]
    mean_score: float | None
    std_score: float | None
    mean_best_val_accuracy: float | None
    mean_epochs_ran: float | None


@dataclass
class NovelTrainer:
    """
    Training wrapper for Pipeline 2 Keras models.

    Current responsibilities
    ------------------------
    - train one model on a given train/validation split
    - save best checkpoint
    - export history CSV
    - return a structured training summary

    New nested-search support
    -------------------------
    This trainer can now also evaluate a list of prebuilt inner folds for
    a list of hyperparameter combinations.

    Important design rule
    ---------------------
    The trainer does NOT create inner splits itself. That should remain in
    run_pipeline_2.py / dataset logic so file-level-safe splitting is kept
    under explicit control.
    """

    epochs: int = 50
    batch_size: int = 16
    patience: int = 20
    monitor: str = "val_loss"

    def fit(
        self,
        model: tf.keras.Model,
        X_train,
        y_train,
        X_val,
        y_val,
        model_dir: Path,
        history_path: Optional[Path] = None,
        verbose: int = 1,
        checkpoint_name: str = "best_model.keras",
    ) -> dict[str, Any]:

        """
        Train a model and save the best checkpoint.

        Returns a structured summary that remains backward-compatible with the
        current Pipeline 2 run flow.
        """
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = model_dir / checkpoint_name

        if history_path is None:
            history_path = model_dir / "history.csv"
        history_path = Path(history_path)

        model_name = model.name or "unknown"

        if verbose:
            print(f"\n{'=' * 70}")
            print(f"  TRAINING: {model_name.upper()}")
            print(f"{'=' * 70}")
            print(f"  Train:  X={_shape_str(X_train)}, y={_shape_str(y_train)}")
            print(f"  Val:    X={_shape_str(X_val)}, y={_shape_str(y_val)}")
            print(
                f"  Epochs: {self.epochs} | Batch: {self.batch_size} | "
                f"Patience: {self.patience}"
            )
            print(f"  Monitor: {self.monitor} | Checkpoint: {checkpoint_path}")
            print(f"{'=' * 70}")

        callbacks = self._build_callbacks(
            checkpoint_path=checkpoint_path,
            callback_verbose=1 if verbose else 0,
        )

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=self.epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=verbose,
        )

        hist = history.history if hasattr(history, "history") else {}
        _save_history_csv(hist, history_path)

        summary = self._build_training_summary(
            hist=hist,
            checkpoint_path=checkpoint_path,
            history_path=history_path,
        )

        if verbose:
            print(f"\n{'=' * 70}")
            print(f"  TRAINING SUMMARY: {model_name.upper()}")
            print(f"{'=' * 70}")
            print(f"  Epochs ran:       {summary['epochs_ran']}")

            if summary["final_train_loss"] is not None:
                print(f"  Final train loss: {summary['final_train_loss']:.4f}")
            if summary["final_val_loss"] is not None:
                print(f"  Final val loss:   {summary['final_val_loss']:.4f}")
            if summary["final_train_accuracy"] is not None:
                print(f"  Final train acc:  {summary['final_train_accuracy']:.4f}")
            if summary["final_val_accuracy"] is not None:
                print(f"  Final val acc:    {summary['final_val_accuracy']:.4f}")
            if summary["best_val_accuracy"] is not None:
                print(
                    f"  Best val acc:     {summary['best_val_accuracy']:.4f} "
                    f"(epoch {summary['best_epoch']})"
                )

            print(f"  Checkpoint:       {checkpoint_path}")
            print(f"  History CSV:      {history_path}")
            print(f"{'=' * 70}")

        return summary
    
    def fit_final_model(
        self,
        model: tf.keras.Model,
        X_train,
        y_train,
        model_dir: Path,
        history_path: Optional[Path] = None,
        X_val=None,
        y_val=None,
        verbose: int = 1,
        checkpoint_name: str = "serving_model.keras",
    ) -> dict[str, Any]:
        """
        Final refit helper for deployable model export.

        This is the minimum-change extension for Block 1:
        - trains one final model after CV / nested search
        - optionally uses validation data for early stopping
        - saves a deployable checkpoint name (default: serving_model.keras)

        If validation data is not provided, it falls back to monitoring
        training loss directly.
        """
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)

        checkpoint_path = model_dir / checkpoint_name
        if history_path is None:
            history_path = model_dir / "serving_history.csv"
        history_path = Path(history_path)

        has_validation = X_val is not None and y_val is not None
        effective_monitor = self.monitor if has_validation else "loss"

        model_name = model.name or "unknown"

        if verbose:
            print(f"\n{'=' * 70}")
            print(f"  FINAL REFIT: {model_name.upper()}")
            print(f"{'=' * 70}")
            print(f"  Train:  X={_shape_str(X_train)}, y={_shape_str(y_train)}")
            if has_validation:
                print(f"  Val:    X={_shape_str(X_val)}, y={_shape_str(y_val)}")
            else:
                print("  Val:    None (monitoring training loss)")
            print(
                f"  Epochs: {self.epochs} | Batch: {self.batch_size} | "
                f"Patience: {self.patience}"
            )
            print(f"  Monitor: {effective_monitor} | Checkpoint: {checkpoint_path}")
            print(f"{'=' * 70}")

        callbacks = self._build_callbacks(
            checkpoint_path=checkpoint_path,
            callback_verbose=1 if verbose else 0,
            monitor=effective_monitor,
        )

        fit_kwargs = {
            "x": X_train,
            "y": y_train,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "callbacks": callbacks,
            "verbose": verbose,
        }
        if has_validation:
            fit_kwargs["validation_data"] = (X_val, y_val)

        history = model.fit(**fit_kwargs)

        hist = history.history if hasattr(history, "history") else {}
        _save_history_csv(hist, history_path)

        summary = self._build_training_summary(
            hist=hist,
            checkpoint_path=checkpoint_path,
            history_path=history_path,
        )
        summary.update(
            {
                "is_final_refit": True,
                "used_validation": bool(has_validation),
                "final_model_path": str(checkpoint_path),
                "monitor_used": effective_monitor,
            }
        )

        if verbose:
            print(f"\n{'=' * 70}")
            print(f"  FINAL REFIT SUMMARY: {model_name.upper()}")
            print(f"{'=' * 70}")
            print(f"  Epochs ran:       {summary['epochs_ran']}")
            if summary["final_train_loss"] is not None:
                print(f"  Final train loss: {summary['final_train_loss']:.4f}")
            if summary["final_val_loss"] is not None:
                print(f"  Final val loss:   {summary['final_val_loss']:.4f}")
            if summary["final_train_accuracy"] is not None:
                print(f"  Final train acc:  {summary['final_train_accuracy']:.4f}")
            if summary["final_val_accuracy"] is not None:
                print(f"  Final val acc:    {summary['final_val_accuracy']:.4f}")
            if summary["best_val_accuracy"] is not None:
                print(
                    f"  Best val acc:     {summary['best_val_accuracy']:.4f} "
                    f"(epoch {summary['best_epoch']})"
                )
            print(f"  Final model:      {checkpoint_path}")
            print(f"  History CSV:      {history_path}")
            print(f"{'=' * 70}")

        return summary


    def run_prebuilt_inner_search(
        self,
        *,
        model_name: str,
        param_grid: Sequence[dict[str, Any]],
        inner_splits: Sequence[dict[str, Any]],
        build_model_fn: Callable[[dict[str, Any]], tf.keras.Model],
        score_model_fn: Callable[..., Any],
        search_dir: Path,
        ranking_metric: str = "roc_auc",
    ) -> dict[str, Any]:
        """
        Run nested-search trials over PREBUILT inner folds.

        Parameters
        ----------
        model_name
            Stable model key.
        param_grid
            Sequence of parameter dicts, one dict per trial.
        inner_splits
            Sequence of prebuilt split payloads. Each item must contain:
                - X_train
                - y_train
                - X_val
                - y_val
            and may also contain:
                - val_metadata
                - train_metadata
        build_model_fn
            Callable that accepts one params dict and returns a compiled model.
        score_model_fn
            Callable used to score the trained model on the inner validation
            fold. It should return either:
                - a float score, or
                - a dict containing `ranking_metric`
        search_dir
            Output directory for inner-search artifacts.
        ranking_metric
            Metric used to rank trials. Recommended later default: roc_auc.

        Returns
        -------
        dict
            {
                "model_name": ...,
                "ranking_metric": ...,
                "best_params": ...,
                "best_score": ...,
                "trials": [...],
                "results_csv_path": ...
            }
        """
        search_dir = Path(search_dir)
        search_dir.mkdir(parents=True, exist_ok=True)

        if not param_grid:
            raise ValueError(f"No parameter combinations provided for '{model_name}'.")

        if not inner_splits:
            raise ValueError(f"No inner splits provided for '{model_name}'.")

        print(f"\n{'#' * 80}")
        print(f"  INNER SEARCH: {model_name.upper()}")
        print(f"{'#' * 80}")
        print(f"  Trials: {len(param_grid)}")
        print(f"  Inner folds: {len(inner_splits)}")
        print(f"  Ranking metric: {ranking_metric}")
        print(f"{'#' * 80}")

        trial_results: list[NestedSearchTrialResult] = []
        best_params: dict[str, Any] | None = None
        best_score = float("-inf")

        for trial_idx, params in enumerate(param_grid, start=1):
            print(f"\n  [Trial {trial_idx}/{len(param_grid)}] params={params}")

            fold_scores: list[float] = []
            fold_best_val_accs: list[float] = []
            fold_epochs_ran: list[float] = []

            for inner_idx, split in enumerate(inner_splits, start=1):
                trial_fold_dir = search_dir / f"trial_{trial_idx:03d}" / f"inner_fold_{inner_idx}"
                history_path = trial_fold_dir / "history.csv"

                tf.keras.backend.clear_session()

                model = build_model_fn(params)

                trial_trainer = NovelTrainer(
                    epochs=self.epochs,
                    batch_size=int(params.get("batch_size", self.batch_size)),
                    patience=self.patience,
                    monitor=self.monitor,
                )

                summary = trial_trainer.fit(
                    model=model,
                    X_train=split["X_train"],
                    y_train=split["y_train"],
                    X_val=split["X_val"],
                    y_val=split["y_val"],
                    model_dir=trial_fold_dir,
                    history_path=history_path,
                    verbose=0,
                )

                score_payload = score_model_fn(
                    model=model,
                    X_val=split["X_val"],
                    y_val=split["y_val"],
                    val_metadata=split.get("val_metadata"),
                    train_summary=summary,
                    params=params,
                    model_name=model_name,
                    inner_fold_index=inner_idx,
                    trial_dir=trial_fold_dir,
                )

                if isinstance(score_payload, dict):
                    metric_value = score_payload.get(ranking_metric)
                else:
                    metric_value = score_payload

                metric_value = float(metric_value)

                fold_scores.append(metric_value)

                if summary.get("best_val_accuracy") is not None:
                    fold_best_val_accs.append(float(summary["best_val_accuracy"]))
                if summary.get("epochs_ran") is not None:
                    fold_epochs_ran.append(float(summary["epochs_ran"]))

                print(
                    f"    inner_fold={inner_idx}/{len(inner_splits)} "
                    f"{ranking_metric}={metric_value:.4f}"
                )

                del model

            mean_score = _mean_or_none(fold_scores)
            std_score = _std_or_none(fold_scores)
            mean_best_val_accuracy = _mean_or_none(fold_best_val_accs)
            mean_epochs_ran = _mean_or_none(fold_epochs_ran)

            trial_result = NestedSearchTrialResult(
                params=dict(params),
                fold_scores=list(fold_scores),
                mean_score=mean_score,
                std_score=std_score,
                mean_best_val_accuracy=mean_best_val_accuracy,
                mean_epochs_ran=mean_epochs_ran,
            )
            trial_results.append(trial_result)

            marker = ""
            if mean_score is not None and mean_score > best_score:
                best_score = mean_score
                best_params = dict(params)
                marker = "  *** BEST"

            print(
                f"    mean_{ranking_metric}={mean_score:.4f} "
                f"std={std_score:.4f}{marker}"
                if mean_score is not None and std_score is not None
                else f"    mean_{ranking_metric}=None{marker}"
            )

        sorted_trials = sorted(
            trial_results,
            key=lambda item: item.mean_score if item.mean_score is not None else float("-inf"),
            reverse=True,
        )

        results_csv_path = search_dir / "inner_search_results.csv"
        _save_inner_search_results_csv(
            trials=sorted_trials,
            path=results_csv_path,
            ranking_metric=ranking_metric,
        )

        return {
            "model_name": model_name,
            "ranking_metric": ranking_metric,
            "best_params": best_params,
            "best_score": _safe_float(best_score) if best_params is not None else None,
            "trials": [_trial_result_to_dict(t) for t in sorted_trials],
            "results_csv_path": str(results_csv_path),
        }

    def _build_callbacks(
        self,
        *,
        checkpoint_path: Path,
        callback_verbose: int = 0,
        monitor: str | None = None,
    ) -> list[tf.keras.callbacks.Callback]:
        """
        Build checkpoint and early-stopping callbacks consistently.
        """
        monitor_name = monitor or self.monitor
        monitor_mode = "min" if "loss" in monitor_name else "max"

        return [
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor=monitor_name,
                save_best_only=True,
                mode=monitor_mode,
                verbose=0,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_name,
                patience=self.patience,
                restore_best_weights=True,
                verbose=callback_verbose,
            ),
        ]


    def _build_training_summary(
        self,
        *,
        hist: dict[str, list[Any]],
        checkpoint_path: Path,
        history_path: Path,
    ) -> dict[str, Any]:
        """
        Convert Keras history into the structured summary used elsewhere.
        """
        epochs_ran = len(hist.get("loss", []))

        val_accs = hist.get("val_accuracy", [])
        if val_accs:
            best_val_acc = max(val_accs)
            best_epoch = int(val_accs.index(best_val_acc) + 1)
        else:
            best_val_acc = None
            best_epoch = None

        final_train_loss = _last_or_none(hist, "loss")
        final_val_loss = _last_or_none(hist, "val_loss")
        final_train_acc = _last_or_none(hist, "accuracy")
        final_val_acc = _last_or_none(hist, "val_accuracy")

        return {
            "epochs_ran": epochs_ran,
            "best_epoch": best_epoch,
            "best_val_accuracy": _safe_float(best_val_acc),
            "final_train_loss": _safe_float(final_train_loss),
            "final_val_loss": _safe_float(final_val_loss),
            "final_train_accuracy": _safe_float(final_train_acc),
            "final_val_accuracy": _safe_float(final_val_acc),
            "checkpoint_path": str(checkpoint_path),
            "history_path": str(history_path),
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _shape_str(arr) -> str:
    """Get shape string from an array, or 'N/A' if not available."""
    shape = getattr(arr, "shape", None)
    return str(shape) if shape is not None else "N/A"


def _last_or_none(hist: dict, key: str):
    """Get the last value from a history list, or None if not available."""
    values = hist.get(key, [])
    return values[-1] if values else None


def _safe_float(val) -> float | None:
    """Convert a value to float, or return None if not possible."""
    if val is None:
        return None
    try:
        return round(float(val), 6)
    except (TypeError, ValueError):
        return None

def _mean_or_none(values: Sequence[float]) -> float | None:
    """Return the mean of a non-empty numeric sequence, else None."""
    if not values:
        return None
    return round(float(np.mean(values)), 6)


def _std_or_none(values: Sequence[float]) -> float | None:
    """Return the standard deviation of a non-empty numeric sequence, else None."""
    if not values:
        return None
    return round(float(np.std(values)), 6)


def _trial_result_to_dict(trial: NestedSearchTrialResult) -> dict[str, Any]:
    """Convert a nested-search trial dataclass into a plain dict."""
    return {
        "params": dict(trial.params),
        "fold_scores": list(trial.fold_scores),
        "mean_score": _safe_float(trial.mean_score),
        "std_score": _safe_float(trial.std_score),
        "mean_best_val_accuracy": _safe_float(trial.mean_best_val_accuracy),
        "mean_epochs_ran": _safe_float(trial.mean_epochs_ran),
    }


def _save_inner_search_results_csv(
    trials: Sequence[NestedSearchTrialResult],
    path: Path,
    ranking_metric: str,
) -> None:
    """
    Save nested-search trial summaries to CSV.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for rank, trial in enumerate(trials, start=1):
        row = {
            "rank": rank,
            "mean_score": _safe_float(trial.mean_score),
            "std_score": _safe_float(trial.std_score),
            "mean_best_val_accuracy": _safe_float(trial.mean_best_val_accuracy),
            "mean_epochs_ran": _safe_float(trial.mean_epochs_ran),
            "ranking_metric": ranking_metric,
            "fold_scores": str(list(trial.fold_scores)),
        }
        for key, value in trial.params.items():
            row[f"param__{key}"] = value
        rows.append(row)

    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _save_history_csv(hist: dict, path: Path) -> None:
    """
    Save Keras training history to a CSV file.

    Each row represents one epoch. Columns are the metric names
    (loss, accuracy, val_loss, val_accuracy, etc.).

    Parameters
    ----------
    hist : dict
        The history.history dictionary from Keras model.fit().
    path : Path
        Output CSV file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    if not hist:
        return

    keys = list(hist.keys())
    rows = zip(*[hist[k] for k in keys])

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        writer.writerows(rows)