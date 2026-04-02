from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from .evaluation_plots import (
    print_confusion_matrix_to_terminal,
    save_confusion_matrix_plot,
    save_metrics_json,
    save_top_feature_heatmap,
)
from .grid_config import (
    PRIMARY_REFIT_METRIC,
    SCORING,
    THRESHOLD_SELECTION_METRIC,
    SmallDataCVConfig,
    count_grid_combinations,
    specificity_score_binary,
)


@dataclass
class NestedCVResult:
    """
    Store all nested-CV outputs for one model.
    """

    model_name: str
    score_type: str

    # Thresholds
    default_threshold: float
    screening_threshold: float
    balanced_threshold: float

    # Backward-compatible alias used by the current runner/SHAP flow.
    selected_threshold: float

    # Fold and OOF outputs
    outer_fold_metrics: pd.DataFrame
    oof_predictions: pd.DataFrame

    # OOF metrics by threshold policy
    oof_default_metrics: dict[str, float]
    oof_screening_metrics: dict[str, float]
    oof_balanced_metrics: dict[str, float]

    # Backward-compatible alias
    oof_selected_metrics: dict[str, float]

    leaderboard_row: dict[str, Any]
    fold_best_params: list[dict[str, Any]] = field(default_factory=list)
    fold_best_scores: list[float] = field(default_factory=list)


@dataclass
class FinalModelFit:
    """
    Store the final full-data refit artifacts for one model.
    """

    model_name: str
    fitted_model: Any
    score_type: str
    default_threshold: float
    best_params: dict[str, Any]
    best_score: float
    cv_results_df: pd.DataFrame


class ClassicTrainer:
    """
    Unified trainer for Pipeline 1 classical models.

    Responsibilities:
    - nested CV evaluation
    - OOF threshold selection
    - leaderboard creation
    - final full-data refit
    - model bundle export
    - per-model evaluation artifact export
    """

    def __init__(
        self,
        cv_config: SmallDataCVConfig,
        n_jobs: int = -1,
        verbose: int = 0,
        refit_metric: str = PRIMARY_REFIT_METRIC,
        threshold_metric: str = THRESHOLD_SELECTION_METRIC,
        screening_specificity_floor: float = 0.25,
    ) -> None:
        self.cv_config = cv_config
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.refit_metric = refit_metric
        self.threshold_metric = threshold_metric
        self.screening_specificity_floor = float(screening_specificity_floor)

    # ------------------------------------------------------------------
    # Scoring / threshold helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _default_threshold_for_score_type(score_type: str) -> float:
        """
        Return the default prediction threshold for a score type.
        """
        if score_type == "decision_function":
            return 0.0
        return 0.5

    @staticmethod
    def _infer_score_type(model) -> str:
        """
        Infer how positive-class scores should be obtained.
        """
        if hasattr(model, "predict_proba"):
            return "predict_proba"
        if hasattr(model, "decision_function"):
            return "decision_function"
        raise AttributeError(
            "Model does not support predict_proba or decision_function."
        )

    def _get_model_scores(
        self,
        model,
        X: pd.DataFrame | np.ndarray,
    ) -> tuple[np.ndarray, str]:
        """
        Return positive-class scores and the score type.
        """
        score_type = self._infer_score_type(model)

        if score_type == "predict_proba":
            scores = model.predict_proba(X)[:, 1]
        else:
            scores = model.decision_function(X)

        return np.asarray(scores, dtype=float), score_type

    @staticmethod
    def _apply_threshold(
        y_score: np.ndarray,
        threshold: float,
    ) -> np.ndarray:
        """
        Convert scores into binary predictions using a threshold.
        """
        return (np.asarray(y_score, dtype=float) >= float(threshold)).astype(int)

    @staticmethod
    def _candidate_thresholds_from_scores(
        y_score: np.ndarray,
        default_threshold: float,
    ) -> np.ndarray:
        """
        Build a compact threshold grid from observed scores.

        The set includes:
        - unique score values
        - percentile grid
        - the default threshold

        Including the default threshold ensures it is always considered even if
        it is not part of the observed score values.
        """
        s = np.asarray(y_score, dtype=float)
        s = s[np.isfinite(s)]

        if s.size == 0:
            return np.asarray([default_threshold], dtype=float)

        unique_vals = np.unique(s)
        percentile_grid = np.percentile(s, np.linspace(0, 100, 101))
        thresholds = np.unique(
            np.concatenate(
                [
                    unique_vals,
                    percentile_grid,
                    np.asarray([default_threshold], dtype=float),
                ]
            )
        )
        return thresholds.astype(float)

    @staticmethod
    def _balanced_accuracy_from_metrics(metrics: dict[str, float]) -> float:
        """
        Compute balanced accuracy from recall and specificity.
        """
        recall = float(metrics.get("recall", float("nan")))
        specificity = float(metrics.get("specificity", float("nan")))

        if not np.isfinite(recall) or not np.isfinite(specificity):
            return float("nan")

        return float((recall + specificity) / 2.0)

    @staticmethod
    def _is_degenerate_prediction(y_pred: np.ndarray) -> bool:
        """
        A degenerate prediction vector predicts only one class for all rows.
        """
        y_pred = np.asarray(y_pred, dtype=int)
        unique_vals = np.unique(y_pred)
        return len(unique_vals) < 2

    def _compute_binary_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_score: np.ndarray | None = None,
    ) -> dict[str, float]:
        """
        Compute the metric bundle used in the leaderboard and reports.
        """
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
            "specificity": float(specificity_score_binary(y_true, y_pred)),
        }

        if y_score is not None:
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
            except Exception:
                metrics["roc_auc"] = float("nan")
        else:
            metrics["roc_auc"] = float("nan")

        metrics["balanced_accuracy"] = self._balanced_accuracy_from_metrics(metrics)
        return metrics

    def _select_screening_threshold_from_scores(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        score_type: str,
    ) -> float:
        """
        Select the threshold for exploratory screening.

        Policy:
        - maximize recall
        - subject to specificity >= screening_specificity_floor
        - reject degenerate all-positive/all-negative predictions
        - tie-break by higher F2, then higher specificity, then higher threshold

        If no threshold satisfies the specificity floor, the policy falls back to
        the non-degenerate threshold with highest recall.
        """
        default_threshold = self._default_threshold_for_score_type(score_type)
        candidates = self._candidate_thresholds_from_scores(
            y_score=y_score,
            default_threshold=default_threshold,
        )

        eligible: list[tuple[float, dict[str, float]]] = []
        fallback: list[tuple[float, dict[str, float]]] = []

        for thr in candidates:
            y_pred = self._apply_threshold(y_score, thr)
            if self._is_degenerate_prediction(y_pred):
                continue

            metrics = self._compute_binary_metrics(y_true, y_pred, y_score)
            fallback.append((float(thr), metrics))

            specificity = float(metrics.get("specificity", float("nan")))
            if np.isfinite(specificity) and specificity >= self.screening_specificity_floor:
                eligible.append((float(thr), metrics))

        candidate_pool = eligible if len(eligible) > 0 else fallback
        if len(candidate_pool) == 0:
            return float(default_threshold)

        candidate_pool.sort(
            key=lambda item: (
                float(item[1].get("recall", float("-inf"))),
                float(item[1].get("f2", float("-inf"))),
                float(item[1].get("specificity", float("-inf"))),
                float(item[0]),
            ),
            reverse=True,
        )
        return float(candidate_pool[0][0])

    def _select_balanced_threshold_from_scores(
        self,
        y_true: np.ndarray,
        y_score: np.ndarray,
        score_type: str,
    ) -> float:
        """
        Select the threshold for balanced usage.

        Policy:
        - maximize balanced accuracy
        - reject degenerate all-positive/all-negative predictions
        - tie-break by higher specificity, then higher F1, then higher threshold
        """
        default_threshold = self._default_threshold_for_score_type(score_type)
        candidates = self._candidate_thresholds_from_scores(
            y_score=y_score,
            default_threshold=default_threshold,
        )

        scored_candidates: list[tuple[float, dict[str, float]]] = []

        for thr in candidates:
            y_pred = self._apply_threshold(y_score, thr)
            if self._is_degenerate_prediction(y_pred):
                continue

            metrics = self._compute_binary_metrics(y_true, y_pred, y_score)
            scored_candidates.append((float(thr), metrics))

        if len(scored_candidates) == 0:
            return float(default_threshold)

        scored_candidates.sort(
            key=lambda item: (
                float(item[1].get("balanced_accuracy", float("-inf"))),
                float(item[1].get("specificity", float("-inf"))),
                float(item[1].get("f1", float("-inf"))),
                float(item[0]),
            ),
            reverse=True,
        )
        return float(scored_candidates[0][0])

    # ------------------------------------------------------------------
    # Reporting helpers
    # ------------------------------------------------------------------
    def _print_model_evaluation_summary(self, result: NestedCVResult) -> None:
        """
        Print a concise per-model evaluation block to the terminal.
        """
        row = result.leaderboard_row

        print("-" * 90)
        print(f"EVALUATION SUMMARY -> {result.model_name}")
        print("-" * 90)
        print(f"[INFO] Score type              : {result.score_type}")
        print(f"[INFO] Default threshold       : {result.default_threshold:.4f}")
        print(f"[INFO] Screening threshold     : {result.screening_threshold:.4f}")
        print(f"[INFO] Balanced threshold      : {result.balanced_threshold:.4f}")
        print(f"[INFO] Outer mean ROC-AUC      : {row['outer_mean_roc_auc']:.6f}")
        print(f"[INFO] Outer std ROC-AUC       : {row['outer_std_roc_auc']:.6f}")
        print(f"[INFO] Outer mean accuracy     : {row['outer_mean_accuracy']:.6f}")
        print(f"[INFO] Outer mean precision    : {row['outer_mean_precision']:.6f}")
        print(f"[INFO] Outer mean recall       : {row['outer_mean_recall']:.6f}")
        print(f"[INFO] Outer mean F1           : {row['outer_mean_f1']:.6f}")
        print(f"[INFO] Outer mean F2           : {row['outer_mean_f2']:.6f}")
        print(f"[INFO] Outer mean specificity  : {row['outer_mean_specificity']:.6f}")
        print(f"[INFO] OOF default ROC-AUC     : {row['oof_default_roc_auc']:.6f}")
        print(f"[INFO] OOF default F2          : {row['oof_default_f2']:.6f}")
        print(f"[INFO] OOF screening ROC-AUC   : {row['oof_screening_roc_auc']:.6f}")
        print(f"[INFO] OOF screening F2        : {row['oof_screening_f2']:.6f}")
        print(f"[INFO] OOF screening specificity: {row['oof_screening_specificity']:.6f}")
        print(f"[INFO] OOF balanced ROC-AUC    : {row['oof_balanced_roc_auc']:.6f}")
        print(f"[INFO] OOF balanced F1         : {row['oof_balanced_f1']:.6f}")
        print(f"[INFO] OOF balanced specificity: {row['oof_balanced_specificity']:.6f}")
        print("")

        oof_df = result.oof_predictions
        y_true = oof_df["y_true"].to_numpy(dtype=int)

        print_confusion_matrix_to_terminal(
            y_true=y_true,
            y_pred=oof_df["y_pred_default"].to_numpy(dtype=int),
            header="Confusion matrix (default threshold)",
        )

        print_confusion_matrix_to_terminal(
            y_true=y_true,
            y_pred=oof_df["y_pred_screening"].to_numpy(dtype=int),
            header="Confusion matrix (screening threshold)",
        )

        print_confusion_matrix_to_terminal(
            y_true=y_true,
            y_pred=oof_df["y_pred_balanced"].to_numpy(dtype=int),
            header="Confusion matrix (balanced threshold)",
        )

    # ------------------------------------------------------------------
    # Nested CV
    # ------------------------------------------------------------------
    def _evaluate_single_model(
        self,
        model_name: str,
        model,
        param_grid: list[dict],
        X: pd.DataFrame,
        y: pd.Series,
    ) -> NestedCVResult:
        """
        Run nested CV for one model and build the leaderboard row.
        """
        outer_cv = StratifiedKFold(
            n_splits=self.cv_config.outer_splits,
            shuffle=self.cv_config.shuffle,
            random_state=self.cv_config.random_state,
        )
        inner_cv = StratifiedKFold(
            n_splits=self.cv_config.inner_splits,
            shuffle=self.cv_config.shuffle,
            random_state=self.cv_config.random_state,
        )

        oof_rows: list[dict[str, Any]] = []
        outer_rows: list[dict[str, Any]] = []
        fold_best_params: list[dict[str, Any]] = []
        fold_best_scores: list[float] = []

        for fold_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
            print(f"[FOLD] {model_name} | outer fold {fold_idx}/{self.cv_config.outer_splits}")

            X_train = X.iloc[train_idx]
            y_train = y.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_test = y.iloc[test_idx]

            gs = GridSearchCV(
                estimator=clone(model),
                param_grid=param_grid,
                scoring=SCORING,
                refit=self.refit_metric,
                cv=inner_cv,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                return_train_score=False,
                error_score="raise",
            )
            gs.fit(X_train, y_train)

            best_estimator = gs.best_estimator_
            fold_best_params.append(gs.best_params_)
            fold_best_scores.append(float(gs.best_score_))

            y_score_test, score_type = self._get_model_scores(best_estimator, X_test)
            default_threshold = self._default_threshold_for_score_type(score_type)
            y_pred_default = self._apply_threshold(y_score_test, default_threshold)

            fold_metrics = self._compute_binary_metrics(
                y_true=y_test.to_numpy(dtype=int),
                y_pred=y_pred_default,
                y_score=y_score_test,
            )
            fold_metrics["outer_fold"] = int(fold_idx)
            outer_rows.append(fold_metrics)

            for row_id, y_true_i, y_score_i, y_pred_i in zip(
                X_test.index.tolist(),
                y_test.to_numpy(dtype=int),
                y_score_test,
                y_pred_default,
            ):
                oof_rows.append(
                    {
                        "row_id": row_id,
                        "outer_fold": int(fold_idx),
                        "y_true": int(y_true_i),
                        "y_score": float(y_score_i),
                        "y_pred_default": int(y_pred_i),
                    }
                )

        outer_df = pd.DataFrame(outer_rows)
        oof_df = pd.DataFrame(oof_rows).sort_values("row_id").reset_index(drop=True)

        score_type = str(score_type)
        default_threshold = self._default_threshold_for_score_type(score_type)

        y_true_oof = oof_df["y_true"].to_numpy(dtype=int)
        y_score_oof = oof_df["y_score"].to_numpy(dtype=float)
        y_pred_default_oof = oof_df["y_pred_default"].to_numpy(dtype=int)

        screening_threshold = self._select_screening_threshold_from_scores(
            y_true=y_true_oof,
            y_score=y_score_oof,
            score_type=score_type,
        )
        balanced_threshold = self._select_balanced_threshold_from_scores(
            y_true=y_true_oof,
            y_score=y_score_oof,
            score_type=score_type,
        )

        y_pred_screening_oof = self._apply_threshold(y_score_oof, screening_threshold)
        y_pred_balanced_oof = self._apply_threshold(y_score_oof, balanced_threshold)

        oof_df["y_pred_screening"] = y_pred_screening_oof.astype(int)
        oof_df["y_pred_balanced"] = y_pred_balanced_oof.astype(int)

        # Backward-compatible alias used by the current SHAP selection flow.
        oof_df["y_pred_selected"] = y_pred_screening_oof.astype(int)

        oof_default_metrics = self._compute_binary_metrics(
            y_true=y_true_oof,
            y_pred=y_pred_default_oof,
            y_score=y_score_oof,
        )
        oof_screening_metrics = self._compute_binary_metrics(
            y_true=y_true_oof,
            y_pred=y_pred_screening_oof,
            y_score=y_score_oof,
        )
        oof_balanced_metrics = self._compute_binary_metrics(
            y_true=y_true_oof,
            y_pred=y_pred_balanced_oof,
            y_score=y_score_oof,
        )

        leaderboard_row = {
            "model_name": model_name,
            "score_type": score_type,

            # Thresholds
            "default_threshold": float(default_threshold),
            "screening_threshold": float(screening_threshold),
            "balanced_threshold": float(balanced_threshold),

            # Backward-compatible alias
            "selected_threshold": float(screening_threshold),

            # Outer-fold metrics
            "outer_mean_roc_auc": float(outer_df["roc_auc"].mean()),
            "outer_std_roc_auc": float(outer_df["roc_auc"].std(ddof=0)),
            "outer_mean_accuracy": float(outer_df["accuracy"].mean()),
            "outer_mean_precision": float(outer_df["precision"].mean()),
            "outer_mean_recall": float(outer_df["recall"].mean()),
            "outer_mean_f1": float(outer_df["f1"].mean()),
            "outer_mean_f2": float(outer_df["f2"].mean()),
            "outer_mean_specificity": float(outer_df["specificity"].mean()),

            # OOF default
            "oof_default_accuracy": float(oof_default_metrics["accuracy"]),
            "oof_default_precision": float(oof_default_metrics["precision"]),
            "oof_default_recall": float(oof_default_metrics["recall"]),
            "oof_default_f1": float(oof_default_metrics["f1"]),
            "oof_default_f2": float(oof_default_metrics["f2"]),
            "oof_default_specificity": float(oof_default_metrics["specificity"]),
            "oof_default_roc_auc": float(oof_default_metrics["roc_auc"]),

            # OOF screening
            "oof_screening_accuracy": float(oof_screening_metrics["accuracy"]),
            "oof_screening_precision": float(oof_screening_metrics["precision"]),
            "oof_screening_recall": float(oof_screening_metrics["recall"]),
            "oof_screening_f1": float(oof_screening_metrics["f1"]),
            "oof_screening_f2": float(oof_screening_metrics["f2"]),
            "oof_screening_specificity": float(oof_screening_metrics["specificity"]),
            "oof_screening_roc_auc": float(oof_screening_metrics["roc_auc"]),

            # OOF balanced
            "oof_balanced_accuracy": float(oof_balanced_metrics["accuracy"]),
            "oof_balanced_precision": float(oof_balanced_metrics["precision"]),
            "oof_balanced_recall": float(oof_balanced_metrics["recall"]),
            "oof_balanced_f1": float(oof_balanced_metrics["f1"]),
            "oof_balanced_f2": float(oof_balanced_metrics["f2"]),
            "oof_balanced_specificity": float(oof_balanced_metrics["specificity"]),
            "oof_balanced_roc_auc": float(oof_balanced_metrics["roc_auc"]),
            "oof_balanced_balanced_accuracy": float(oof_balanced_metrics["balanced_accuracy"]),

            # Backward-compatible aliases for existing runner/exports
            "oof_selected_accuracy": float(oof_screening_metrics["accuracy"]),
            "oof_selected_precision": float(oof_screening_metrics["precision"]),
            "oof_selected_recall": float(oof_screening_metrics["recall"]),
            "oof_selected_f1": float(oof_screening_metrics["f1"]),
            "oof_selected_f2": float(oof_screening_metrics["f2"]),
            "oof_selected_specificity": float(oof_screening_metrics["specificity"]),
            "oof_selected_roc_auc": float(oof_screening_metrics["roc_auc"]),

            "ranking_metric": "screening_f2",
            "ranking_value": float(oof_screening_metrics["f2"]),
        }

        result = NestedCVResult(
            model_name=model_name,
            score_type=score_type,
            default_threshold=float(default_threshold),
            screening_threshold=float(screening_threshold),
            balanced_threshold=float(balanced_threshold),
            selected_threshold=float(screening_threshold),
            outer_fold_metrics=outer_df,
            oof_predictions=oof_df,
            oof_default_metrics=oof_default_metrics,
            oof_screening_metrics=oof_screening_metrics,
            oof_balanced_metrics=oof_balanced_metrics,
            oof_selected_metrics=oof_screening_metrics,
            leaderboard_row=leaderboard_row,
            fold_best_params=fold_best_params,
            fold_best_scores=fold_best_scores,
        )

        self._print_model_evaluation_summary(result)
        return result

    def evaluate_all_models(
        self,
        models: dict[str, Any],
        param_grids: dict[str, list[dict]],
        X: pd.DataFrame,
        y: pd.Series,
    ) -> tuple[pd.DataFrame, dict[str, NestedCVResult]]:
        """
        Evaluate all models with nested CV and return the leaderboard plus all
        detailed nested-CV results.
        """
        rows: list[dict[str, Any]] = []
        nested_results: dict[str, NestedCVResult] = {}

        for model_name, model in models.items():
            param_grid = param_grids[model_name]

            print("\n" + "=" * 90)
            print(f"NESTED CV -> {model_name}")
            print("=" * 90)
            print(f"[INFO] Grid combinations: {count_grid_combinations(param_grid)}")
            print(f"[INFO] Outer folds      : {self.cv_config.outer_splits}")
            print(f"[INFO] Inner folds      : {self.cv_config.inner_splits}")
            print(f"[INFO] Refit metric     : {self.refit_metric}")
            print(f"[INFO] Threshold metric : {self.threshold_metric}")
            print(f"[INFO] Screening spec floor: {self.screening_specificity_floor:.2f}")

            result = self._evaluate_single_model(
                model_name=model_name,
                model=model,
                param_grid=param_grid,
                X=X,
                y=y,
            )
            nested_results[model_name] = result
            rows.append(result.leaderboard_row)

        leaderboard_df = pd.DataFrame(rows).sort_values(
            by=["ranking_value", "outer_mean_roc_auc", "model_name"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

        return leaderboard_df, nested_results

    # ------------------------------------------------------------------
    # Final refit
    # ------------------------------------------------------------------
    def fit_all_final_models(
        self,
        models: dict[str, Any],
        param_grids: dict[str, list[dict]],
        X: pd.DataFrame,
        y: pd.Series,
    ) -> dict[str, FinalModelFit]:
        """
        Fit each model on the full dataset using GridSearchCV with the inner CV
        configuration only.
        """
        inner_cv = StratifiedKFold(
            n_splits=self.cv_config.inner_splits,
            shuffle=self.cv_config.shuffle,
            random_state=self.cv_config.random_state,
        )

        final_fits: dict[str, FinalModelFit] = {}

        for model_name, model in models.items():
            param_grid = param_grids[model_name]

            print("\n" + "-" * 90)
            print(f"FINAL FULL-DATA GRID SEARCH -> {model_name}")
            print("-" * 90)
            print(f"[INFO] Grid combinations: {count_grid_combinations(param_grid)}")
            print(f"[INFO] Inner folds      : {self.cv_config.inner_splits}")
            print(f"[INFO] Refit metric     : {self.refit_metric}")

            gs = GridSearchCV(
                estimator=clone(model),
                param_grid=param_grid,
                scoring=SCORING,
                refit=self.refit_metric,
                cv=inner_cv,
                n_jobs=self.n_jobs,
                verbose=self.verbose,
                return_train_score=False,
                error_score="raise",
            )
            gs.fit(X, y)

            best_estimator = gs.best_estimator_
            score_type = self._infer_score_type(best_estimator)
            default_threshold = self._default_threshold_for_score_type(score_type)

            cv_results_df = pd.DataFrame(gs.cv_results_)

            final_fits[model_name] = FinalModelFit(
                model_name=model_name,
                fitted_model=best_estimator,
                score_type=score_type,
                default_threshold=float(default_threshold),
                best_params=gs.best_params_,
                best_score=float(gs.best_score_),
                cv_results_df=cv_results_df,
            )

        return final_fits

    # ------------------------------------------------------------------
    # Persistence / exports
    # ------------------------------------------------------------------
    @staticmethod
    def save_leaderboard(
        leaderboard_df: pd.DataFrame,
        output_root: Path,
        filename: str = "leaderboard.csv",
    ) -> Path:
        """
        Save the leaderboard CSV.
        """
        output_root.mkdir(parents=True, exist_ok=True)
        path = output_root / filename
        leaderboard_df.to_csv(path, index=False)
        return path

    @staticmethod
    def _json_safe(value: Any) -> Any:
        """
        Convert common NumPy / pandas values into JSON-safe Python values.
        """
        if isinstance(value, dict):
            return {str(k): ClassicTrainer._json_safe(v) for k, v in value.items()}
        if isinstance(value, list):
            return [ClassicTrainer._json_safe(v) for v in value]
        if isinstance(value, tuple):
            return [ClassicTrainer._json_safe(v) for v in value]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if pd.isna(value):
            return None
        return value

    def save_model_bundle(
        self,
        output_root: Path,
        nested_result: NestedCVResult,
        final_fit: FinalModelFit,
        feature_columns: list[str],
        use_age: bool,
        use_sex: bool,
        is_default: bool,
        shap_dir: str,
    ) -> dict[str, Any]:
        """
        Save one complete model bundle for frontend/backend use.

        Saved artifacts:
        - fitted model pickle
        - nested OOF predictions
        - outer-fold metrics
        - final CV results
        - metadata JSON
        """
        model_dir = output_root / "models" / nested_result.model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        model_path = model_dir / f"{nested_result.model_name}.pkl"
        oof_predictions_path = model_dir / "oof_predictions.csv"
        outer_metrics_path = model_dir / "outer_fold_metrics.csv"
        cv_results_path = model_dir / "final_cv_results.csv"
        metadata_path = model_dir / "metadata.json"

        with model_path.open("wb") as f:
            pickle.dump(final_fit.fitted_model, f)

        nested_result.oof_predictions.to_csv(oof_predictions_path, index=False)
        nested_result.outer_fold_metrics.to_csv(outer_metrics_path, index=False)
        final_fit.cv_results_df.to_csv(cv_results_path, index=False)

        outer_df = nested_result.outer_fold_metrics.copy()

        nested_mean_metrics = {
            "accuracy": float(outer_df["accuracy"].mean()),
            "precision": float(outer_df["precision"].mean()),
            "recall": float(outer_df["recall"].mean()),
            "f1": float(outer_df["f1"].mean()),
            "f2": float(outer_df["f2"].mean()),
            "specificity": float(outer_df["specificity"].mean()),
            "roc_auc": float(outer_df["roc_auc"].mean()),
        }

        nested_std_metrics = {
            "accuracy": float(outer_df["accuracy"].std(ddof=0)),
            "precision": float(outer_df["precision"].std(ddof=0)),
            "recall": float(outer_df["recall"].std(ddof=0)),
            "f1": float(outer_df["f1"].std(ddof=0)),
            "f2": float(outer_df["f2"].std(ddof=0)),
            "specificity": float(outer_df["specificity"].std(ddof=0)),
            "roc_auc": float(outer_df["roc_auc"].std(ddof=0)),
        }

        metadata = {
            "model_name": nested_result.model_name,
            "is_default": bool(is_default),
            "score_type": nested_result.score_type,

            # Registry-required keys
            "artifact_path": str(model_path.resolve()),
            "best_cv_score_full_data": float(final_fit.best_score),
            "grid_refit_metric": str(self.refit_metric),
            "n_grid_combinations": int(len(final_fit.cv_results_df)),
            "nested_mean_metrics": self._json_safe(nested_mean_metrics),
            "nested_std_metrics": self._json_safe(nested_std_metrics),
            "threshold_metric": str(self.threshold_metric),

            # Thresholds
            "default_threshold": float(nested_result.default_threshold),
            "screening_threshold": float(nested_result.screening_threshold),
            "balanced_threshold": float(nested_result.balanced_threshold),

            # Backward-compatible alias
            "selected_threshold": float(nested_result.selected_threshold),

            # Final search information
            "best_params": self._json_safe(final_fit.best_params),
            "best_cv_score": float(final_fit.best_score),

            # Feature / config info
            "feature_columns": list(feature_columns),
            "use_age": bool(use_age),
            "use_sex": bool(use_sex),

            # Saved file paths
            "model_path": str(model_path.resolve()),
            "oof_predictions_path": str(oof_predictions_path.resolve()),
            "outer_metrics_path": str(outer_metrics_path.resolve()),
            "cv_results_path": str(cv_results_path.resolve()),
            "metadata_path": str(metadata_path.resolve()),
            "shap_dir": str(Path(shap_dir).resolve()),

            # Evaluation summaries
            "oof_default_metrics": self._json_safe(nested_result.oof_default_metrics),
            "oof_screening_metrics": self._json_safe(nested_result.oof_screening_metrics),
            "oof_balanced_metrics": self._json_safe(nested_result.oof_balanced_metrics),

            # Backward-compatible alias
            "oof_selected_metrics": self._json_safe(nested_result.oof_selected_metrics),
            "leaderboard_row": self._json_safe(nested_result.leaderboard_row),
        }

        with metadata_path.open("w", encoding="utf-8") as f:
            json.dump(self._json_safe(metadata), f, indent=2)

        return metadata

    def save_evaluation_artifacts(
        self,
        evaluation_root: Path,
        nested_result: NestedCVResult,
        X_full: pd.DataFrame,
        feature_importance_df: pd.DataFrame,
    ) -> dict[str, str]:
        """
        Save per-model evaluation artifacts:
        - metrics JSON
        - confusion matrix (default threshold)
        - confusion matrix (screening threshold)
        - top-15 feature heatmap

        The existing "selected" output path is kept as the screening threshold
        path for backward compatibility.
        """
        model_eval_dir = evaluation_root / nested_result.model_name
        model_eval_dir.mkdir(parents=True, exist_ok=True)

        oof_df = nested_result.oof_predictions.copy()
        y_true = oof_df["y_true"].to_numpy(dtype=int)
        y_score = oof_df["y_score"].to_numpy(dtype=float)

        cm_default_path = model_eval_dir / "confusion_matrix_default.png"
        cm_screening_path = model_eval_dir / "confusion_matrix_screening.png"
        cm_balanced_path = model_eval_dir / "confusion_matrix_balanced.png"
        heatmap_path = model_eval_dir / "top15_feature_correlation_heatmap.png"
        metrics_json_path = model_eval_dir / "metrics.json"

        save_confusion_matrix_plot(
            y_true=y_true,
            y_pred=oof_df["y_pred_default"].to_numpy(dtype=int),
            output_path=cm_default_path,
            title=f"{nested_result.model_name} - Confusion Matrix (Default Threshold)",
        )

        save_confusion_matrix_plot(
            y_true=y_true,
            y_pred=oof_df["y_pred_screening"].to_numpy(dtype=int),
            output_path=cm_screening_path,
            title=f"{nested_result.model_name} - Confusion Matrix (Screening Threshold)",
        )

        save_confusion_matrix_plot(
            y_true=y_true,
            y_pred=oof_df["y_pred_balanced"].to_numpy(dtype=int),
            output_path=cm_balanced_path,
            title=f"{nested_result.model_name} - Confusion Matrix (Balanced Threshold)",
        )

        save_top_feature_heatmap(
            X_full=X_full,
            feature_importance_df=feature_importance_df,
            output_path=heatmap_path,
            title=f"{nested_result.model_name} - Top 15 Feature Heatmap",
            y_true=y_true,
            y_score=y_score,
            max_features=15,
        )

        metrics_payload = {
            "model_name": nested_result.model_name,
            "score_type": nested_result.score_type,
            "default_threshold": nested_result.default_threshold,
            "screening_threshold": nested_result.screening_threshold,
            "balanced_threshold": nested_result.balanced_threshold,
            "selected_threshold": nested_result.selected_threshold,
            "oof_default_metrics": nested_result.oof_default_metrics,
            "oof_screening_metrics": nested_result.oof_screening_metrics,
            "oof_balanced_metrics": nested_result.oof_balanced_metrics,
            "oof_selected_metrics": nested_result.oof_selected_metrics,
            "leaderboard_row": nested_result.leaderboard_row,
        }
        save_metrics_json(metrics_payload, metrics_json_path)

        return {
            "metrics_json_path": str(metrics_json_path.resolve()),
            "confusion_matrix_default_path": str(cm_default_path.resolve()),
            "confusion_matrix_screening_path": str(cm_screening_path.resolve()),
            "confusion_matrix_balanced_path": str(cm_balanced_path.resolve()),
            "confusion_matrix_selected_path": str(cm_screening_path.resolve()),
            "top15_feature_correlation_heatmap_path": str(heatmap_path.resolve()),
            "top15_feature_correlation_csv_path": str(heatmap_path.with_suffix(".csv").resolve()),
            # Backward-compatible alias
            "top15_feature_heatmap_path": str(heatmap_path.resolve()),
        }