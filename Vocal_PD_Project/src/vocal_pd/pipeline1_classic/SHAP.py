from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


def _to_jsonable(value: Any) -> Any:
    """
    Convert numpy and pandas scalar types into JSON-safe Python types.
    """
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if pd.isna(value):
        return None
    return value


@dataclass
class Pipeline1LocalSHAPExplainer:
    """
    Pipeline 1 SHAP explainer.

    Design goals:
    - local explanations remain the primary output
    - global explanations are kept as supporting output
    - the fitted model artifact is reused directly
    - case selection is driven by out-of-fold prediction tables rather than a
      separate holdout retraining path
    """

    output_root: Path
    background_size: int = 20
    random_state: int = 42
    max_display: int = 15
    kernel_nsamples: int = 100
    global_sample_size: int | None = None

    def explain_model(
        self,
        model_name: str,
        fitted_model,
        X_full: pd.DataFrame,
        oof_case_df: pd.DataFrame,
        *,
        selected_threshold: float | None = None,
        score_type: str | None = None,
    ) -> pd.DataFrame:
        """
        Generate SHAP outputs for one final fitted model.

        Parameters
        ----------
        model_name:
            Stable model key, such as "LogReg" or "XGBoost".

        fitted_model:
            Final full-data-fitted artifact.

        X_full:
            Full feature matrix used to fit the final model.

        oof_case_df:
            Out-of-fold case table from nested CV. Expected columns:
            - row_id
            - y_true
            - y_score
            - y_pred_default and/or y_pred_selected

        selected_threshold:
            Stored operating threshold for the model. This is used only for case
            selection ranking, not for recomputing SHAP values.

        score_type:
            Stored model score type. Examples: "predict_proba",
            "decision_function", or "predict".
        """
        if not isinstance(X_full, pd.DataFrame):
            X_full = pd.DataFrame(X_full)

        case_df = self._prepare_case_df(
            oof_case_df=oof_case_df,
            selected_threshold=selected_threshold,
            score_type=score_type,
        )

        model_dir = self.output_root / model_name
        local_dir = model_dir / "local_cases"
        global_dir = model_dir / "global_support"

        local_dir.mkdir(parents=True, exist_ok=True)
        global_dir.mkdir(parents=True, exist_ok=True)

        case_df.to_csv(model_dir / "oof_case_predictions.csv", index=False)

        selected_case_df = self._select_local_cases(case_df)
        selected_case_df.to_csv(model_dir / "selected_local_cases.csv", index=False)

        with (model_dir / "selected_local_cases.json").open("w", encoding="utf-8") as f:
            json.dump(
                selected_case_df.to_dict(orient="records"),
                f,
                indent=2,
                default=_to_jsonable,
            )

        selected_row_ids = selected_case_df["row_id"].tolist()

        X_background = self._sample_background(
            X=X_full.drop(index=selected_row_ids, errors="ignore")
        )
        if X_background.empty:
            X_background = self._sample_background(X_full)

        X_local_raw = X_full.loc[selected_row_ids].copy()
        X_global_raw = self._sample_global(X=X_full, model_name=model_name)

        (
            shap_values_local,
            shap_values_global,
            expected_value,
            X_local_explain,
            X_global_explain,
        ) = self._compute_shap_values(
            model_name=model_name,
            fitted_model=fitted_model,
            X_background=X_background,
            X_local=X_local_raw,
            X_global=X_global_raw,
        )

        for pos, sample_idx in enumerate(X_local_raw.index):
            case_row = selected_case_df[selected_case_df["row_id"] == sample_idx].iloc[0]
            self._save_local_outputs(
                local_dir=local_dir,
                sample_idx=sample_idx,
                case_row=case_row,
                X_local_display=X_local_explain,
                shap_values_local=shap_values_local,
                expected_value=expected_value,
                position=pos,
            )

        global_importance_df = self._build_global_importance_df(
            feature_names=X_global_explain.columns.tolist(),
            shap_values_global=shap_values_global,
        )

        global_importance_df.to_csv(global_dir / "global_shap_importance.csv", index=False)
        with (global_dir / "global_shap_importance.json").open("w", encoding="utf-8") as f:
            json.dump(
                global_importance_df.to_dict(orient="records"),
                f,
                indent=2,
                default=_to_jsonable,
            )

        self._save_global_bar_plot(
            shap_values=shap_values_global,
            X=X_global_explain,
            save_path=global_dir / "global_shap_bar.png",
        )
        self._save_global_beeswarm_plot(
            shap_values=shap_values_global,
            X=X_global_explain,
            save_path=global_dir / "global_shap_beeswarm.png",
        )

        summary_payload = {
            "model_name": model_name,
            "n_background_rows": int(len(X_background)),
            "n_local_cases": int(len(X_local_explain)),
            "n_global_rows": int(len(X_global_explain)),
            "score_type": score_type,
            "selected_threshold": selected_threshold,
            "top_global_feature": (
                None if global_importance_df.empty else str(global_importance_df.iloc[0]["feature"])
            ),
            "top_global_mean_abs_shap": (
                None if global_importance_df.empty else float(global_importance_df.iloc[0]["mean_abs_shap"])
            ),
        }
        with (model_dir / "shap_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2, default=_to_jsonable)

        print(f"\n[SHAP] {model_name}")
        print(selected_case_df.to_string(index=False))
        print(global_importance_df.head(10).to_string(index=False))
        print(f"[SAVED] {model_dir}")

        return global_importance_df

    # ------------------------------------------------------------------
    # Case preparation and selection
    # ------------------------------------------------------------------
    def _prepare_case_df(
        self,
        oof_case_df: pd.DataFrame,
        *,
        selected_threshold: float | None,
        score_type: str | None,
    ) -> pd.DataFrame:
        """
        Normalize the OOF case table into the exact structure expected by the
        SHAP selection logic.

        The prediction column priority is:
        1) y_pred_selected
        2) y_pred_default

        A confidence margin is also computed because it helps choose informative
        local cases on a tiny dataset.
        """
        if not isinstance(oof_case_df, pd.DataFrame):
            raise TypeError("oof_case_df must be a pandas DataFrame.")

        required = {"row_id", "y_true", "y_score"}
        missing = required.difference(oof_case_df.columns)
        if missing:
            raise KeyError(f"oof_case_df is missing required columns: {sorted(missing)}")

        if "y_pred_selected" in oof_case_df.columns:
            pred_col = "y_pred_selected"
        elif "y_pred_default" in oof_case_df.columns:
            pred_col = "y_pred_default"
        else:
            raise KeyError(
                "oof_case_df must contain either 'y_pred_selected' or 'y_pred_default'."
            )

        case_df = oof_case_df.copy()
        case_df["row_id"] = case_df["row_id"]
        case_df["y_true"] = case_df["y_true"].astype(int)
        case_df["y_pred"] = case_df[pred_col].astype(int)

        if score_type == "decision_function":
            threshold_for_margin = 0.0 if selected_threshold is None else float(selected_threshold)
        else:
            threshold_for_margin = 0.5 if selected_threshold is None else float(selected_threshold)

        case_df["margin_to_threshold"] = np.abs(case_df["y_score"] - threshold_for_margin)
        case_df["case_type"] = case_df.apply(self._label_case_type, axis=1)

        preferred_cols = [
            "row_id",
            "outer_fold",
            "y_true",
            "y_score",
            "y_pred_default",
            "y_pred_selected",
            "y_pred",
            "case_type",
            "margin_to_threshold",
        ]
        available_cols = [c for c in preferred_cols if c in case_df.columns]
        remaining_cols = [c for c in case_df.columns if c not in available_cols]
        return case_df[available_cols + remaining_cols].copy()

    def _label_case_type(self, row: pd.Series) -> str:
        """
        Assign a human-readable case type to one prediction row.
        """
        y_true = int(row["y_true"])
        y_pred = int(row["y_pred"])

        if y_true == 1 and y_pred == 1:
            return "correct_pd"
        if y_true == 0 and y_pred == 0:
            return "correct_control"
        if y_true == 1 and y_pred == 0:
            return "missed_pd"
        return "false_pd"

    def _select_local_cases(self, case_df: pd.DataFrame) -> pd.DataFrame:
        """
        Select a compact set of locally explained cases.

        Selection policy:
        1) one correct PD case with the strongest positive score
        2) one correct control case with the strongest negative score
        3) one misclassified case, preferring a missed PD when available

        This keeps the local explanation set small and clinically useful.
        """
        selected_rows: list[pd.Series] = []
        selected_ids: set[Any] = set()

        def add_first(df: pd.DataFrame) -> None:
            if df.empty:
                return
            row = df.iloc[0]
            row_id = row["row_id"]
            if row_id in selected_ids:
                return
            selected_rows.append(row)
            selected_ids.add(row_id)

        correct_pd = case_df[case_df["case_type"] == "correct_pd"].sort_values(
            by=["y_score", "margin_to_threshold"],
            ascending=[False, False],
        )
        add_first(correct_pd)

        correct_control = case_df[case_df["case_type"] == "correct_control"].sort_values(
            by=["y_score", "margin_to_threshold"],
            ascending=[True, False],
        )
        add_first(correct_control)

        missed_pd = case_df[case_df["case_type"] == "missed_pd"].sort_values(
            by=["y_score", "margin_to_threshold"],
            ascending=[True, False],
        )
        false_pd = case_df[case_df["case_type"] == "false_pd"].sort_values(
            by=["y_score", "margin_to_threshold"],
            ascending=[False, False],
        )

        if not missed_pd.empty:
            add_first(missed_pd)
        elif not false_pd.empty:
            add_first(false_pd)

        if not selected_rows:
            raise ValueError("No rows were available for SHAP local case selection.")

        selected_df = pd.DataFrame(selected_rows).reset_index(drop=True)
        return selected_df

    # ------------------------------------------------------------------
    # Sampling helpers
    # ------------------------------------------------------------------
    def _sample_background(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Sample a compact SHAP background dataset.
        """
        if len(X) <= self.background_size:
            return X.copy()

        return X.sample(
            n=self.background_size,
            random_state=self.random_state,
            replace=False,
        ).copy()

    def _sample_global(self, X: pd.DataFrame, model_name: str) -> pd.DataFrame:
        """
        Sample the global explanation dataset when a cap is configured.

        Limiting the number of rows is especially helpful for KernelExplainer.
        """
        if self.global_sample_size is None or len(X) <= self.global_sample_size:
            return X.copy()

        return X.sample(
            n=self.global_sample_size,
            random_state=self.random_state,
            replace=False,
        ).sort_index()

    # ------------------------------------------------------------------
    # SHAP core
    # ------------------------------------------------------------------
    def _compute_shap_values(
        self,
        model_name: str,
        fitted_model,
        X_background: pd.DataFrame,
        X_local: pd.DataFrame,
        X_global: pd.DataFrame,
    ) -> tuple[np.ndarray, np.ndarray, float, pd.DataFrame, pd.DataFrame]:
        """
        Compute local and global SHAP values for one fitted model.

        Important implementation detail:
        The saved artifact is a sklearn Pipeline. For LinearExplainer and
        TreeExplainer, preprocessing steps are applied manually so the explainer
        receives the transformed design matrix expected by the classifier.

        Returns
        -------
        shap_values_local
        shap_values_global
        expected_value
        X_local_explain
            The exact feature matrix used for local SHAP values and display.
        X_global_explain
            The exact feature matrix used for global SHAP values and plots.
        """
        if model_name == "LogReg":
            if not isinstance(fitted_model, Pipeline):
                raise TypeError("LogReg must be a sklearn Pipeline.")

            steps = fitted_model.named_steps
            imputer = steps["imputer"]
            variance_filter = steps.get("variance")
            scaler = steps.get("scaler")
            clf = steps["clf"]

            Xb = self._transform_linear_or_kernel_input(
                X=X_background,
                imputer=imputer,
                variance_filter=variance_filter,
                scaler=scaler,
            )
            Xl = self._transform_linear_or_kernel_input(
                X=X_local,
                imputer=imputer,
                variance_filter=variance_filter,
                scaler=scaler,
            )
            Xg = self._transform_linear_or_kernel_input(
                X=X_global,
                imputer=imputer,
                variance_filter=variance_filter,
                scaler=scaler,
            )

            explainer = shap.LinearExplainer(clf, Xb)
            shap_local = self._to_2d(explainer.shap_values(Xl))
            shap_global = self._to_2d(explainer.shap_values(Xg))
            expected_value = self._extract_expected_value(explainer.expected_value)
            return shap_local, shap_global, expected_value, Xl, Xg

        if model_name in {"RandomForest", "XGBoost"}:
            if not isinstance(fitted_model, Pipeline):
                raise TypeError(f"{model_name} must be a sklearn Pipeline.")

            steps = fitted_model.named_steps
            imputer = steps["imputer"]
            variance_filter = steps.get("variance")
            clf = steps["clf"]

            Xb = self._transform_tree_input(
                X=X_background,
                imputer=imputer,
                variance_filter=variance_filter,
            )
            Xl = self._transform_tree_input(
                X=X_local,
                imputer=imputer,
                variance_filter=variance_filter,
            )
            Xg = self._transform_tree_input(
                X=X_global,
                imputer=imputer,
                variance_filter=variance_filter,
            )

            explainer = shap.TreeExplainer(clf)
            shap_local = self._to_2d(explainer.shap_values(Xl))
            shap_global = self._to_2d(explainer.shap_values(Xg))
            expected_value = self._extract_expected_value(explainer.expected_value)
            return shap_local, shap_global, expected_value, Xl, Xg

        if model_name == "SVM_RBF":
            if not isinstance(fitted_model, Pipeline):
                raise TypeError("SVM_RBF must be a sklearn Pipeline.")

            feature_names = X_local.columns.tolist()

            def predict_positive(arr: np.ndarray) -> np.ndarray:
                arr_df = pd.DataFrame(arr, columns=feature_names)
                return fitted_model.predict_proba(arr_df)[:, 1]

            explainer = shap.KernelExplainer(
                predict_positive,
                X_background.to_numpy(),
            )

            shap_local = self._to_2d(
                explainer.shap_values(
                    X_local.to_numpy(),
                    nsamples=self.kernel_nsamples,
                )
            )
            shap_global = self._to_2d(
                explainer.shap_values(
                    X_global.to_numpy(),
                    nsamples=self.kernel_nsamples,
                )
            )
            expected_value = self._extract_expected_value(explainer.expected_value)
            return shap_local, shap_global, expected_value, X_local.copy(), X_global.copy()

        raise ValueError(f"Unsupported model_name: {model_name}")

    def _get_post_variance_feature_names(
        self,
        original_feature_names: list[str],
        variance_filter=None,
    ) -> list[str]:
        """
        Resolve the feature names that remain after low-variance filtering.

        When no variance filter is present, the original feature names are returned.
        """
        if variance_filter is None:
            return list(original_feature_names)

        try:
            support = variance_filter.get_support()
            return [
                feature_name
                for feature_name, keep in zip(original_feature_names, support)
                if bool(keep)
            ]
        except Exception:
            return list(original_feature_names)

    def _transform_linear_or_kernel_input(
        self,
        X: pd.DataFrame,
        imputer,
        variance_filter=None,
        scaler=None,
    ) -> pd.DataFrame:
        """
        Apply the fitted preprocessing path used by scaled classical models while
        preserving the correct post-transform feature names.

        Important implementation detail:
        - SimpleImputer can receive the original DataFrame
        - VarianceThreshold and StandardScaler should receive NumPy arrays because
          they were fitted downstream of the imputer inside the sklearn pipeline,
          where feature names are no longer preserved

        This avoids sklearn feature-name warnings and keeps SHAP aligned with the
        trained pipeline:
            imputer -> variance -> scaler
        """
        original_feature_names = list(X.columns)

        Xi_array = imputer.transform(X)

        if variance_filter is not None:
            Xv_array = variance_filter.transform(Xi_array)
            output_feature_names = self._get_post_variance_feature_names(
                original_feature_names=original_feature_names,
                variance_filter=variance_filter,
            )
        else:
            Xv_array = Xi_array
            output_feature_names = original_feature_names

        if scaler is not None:
            Xt_array = scaler.transform(Xv_array)
        else:
            Xt_array = Xv_array

        return pd.DataFrame(
            Xt_array,
            columns=output_feature_names,
            index=X.index,
        )

    def _transform_tree_input(
        self,
        X: pd.DataFrame,
        imputer,
        variance_filter=None,
    ) -> pd.DataFrame:
        """
        Apply the fitted preprocessing path used by tree-based models.

        Trees do not require scaling, but they still expect the same imputed and
        variance-filtered feature matrix used during training.
        """
        original_feature_names = list(X.columns)

        Xi_array = imputer.transform(X)

        if variance_filter is not None:
            Xt_array = variance_filter.transform(Xi_array)
            output_feature_names = self._get_post_variance_feature_names(
                original_feature_names=original_feature_names,
                variance_filter=variance_filter,
            )
        else:
            Xt_array = Xi_array
            output_feature_names = original_feature_names

        return pd.DataFrame(
            Xt_array,
            columns=output_feature_names,
            index=X.index,
        )

    def _to_2d(self, shap_values) -> np.ndarray:
        """
        Normalize SHAP outputs into a 2D array of shape [n_samples, n_features].

        SHAP can return:
        - a list for class-wise outputs
        - a 1D array for a single sample
        - a 3D array in some classifier settings

        The positive class output is selected when a binary class axis exists.
        """
        values = shap_values

        if isinstance(values, list):
            if len(values) >= 2:
                values = values[1]
            else:
                values = values[0]

        values = np.asarray(values)

        if values.ndim == 3 and values.shape[-1] == 2:
            values = values[:, :, 1]

        if values.ndim == 1:
            values = values.reshape(1, -1)

        if values.ndim != 2:
            raise ValueError(f"Expected 2D SHAP values, got shape {values.shape}")

        return values.astype(float)

    def _extract_expected_value(self, expected_value) -> float:
        """
        Extract one scalar base value from SHAP expected_value output.

        When SHAP returns one value per class, the positive-class base value is
        used for consistency with the binary explanations.
        """
        if isinstance(expected_value, list):
            if len(expected_value) >= 2:
                return float(expected_value[1])
            return float(expected_value[0])

        arr = np.asarray(expected_value)
        if arr.ndim == 0:
            return float(arr)

        if arr.size >= 2:
            return float(arr.ravel()[1])

        return float(arr.ravel()[0])

    # ------------------------------------------------------------------
    # Saving helpers
    # ------------------------------------------------------------------
    def _save_local_outputs(
        self,
        local_dir: Path,
        sample_idx,
        case_row: pd.Series,
        X_local_display: pd.DataFrame,
        shap_values_local: np.ndarray,
        expected_value: float,
        position: int,
    ) -> None:
        """
        Save per-case local SHAP tables, JSON, and waterfall plot.

        The displayed feature values must match the exact feature space used to
        compute the SHAP values. This is especially important after low-variance
        filtering because the post-transform feature set may be smaller than the
        raw input feature table.
        """
        case_type = str(case_row["case_type"])
        sample_name = f"row_{sample_idx}_{case_type}"

        local_df = pd.DataFrame(
            {
                "feature": X_local_display.columns,
                "feature_value": X_local_display.iloc[position].values,
                "shap_value": shap_values_local[position],
            }
        )
        local_df["abs_shap"] = local_df["shap_value"].abs()
        local_df = local_df.sort_values("abs_shap", ascending=False, ignore_index=True)

        local_df.to_csv(local_dir / f"{sample_name}_local_shap.csv", index=False)

        local_payload = {
            "row_id": int(case_row["row_id"]),
            "case_type": case_type,
            "y_true": int(case_row["y_true"]),
            "y_pred": int(case_row["y_pred"]),
            "y_score": float(case_row["y_score"]),
            "expected_value": float(expected_value),
            "top_features": local_df.head(self.max_display).to_dict(orient="records"),
        }
        with (local_dir / f"{sample_name}_local_shap.json").open("w", encoding="utf-8") as f:
            json.dump(local_payload, f, indent=2, default=_to_jsonable)

        explanation = shap.Explanation(
            values=shap_values_local[position],
            base_values=expected_value,
            data=X_local_display.iloc[position].to_numpy(),
            feature_names=X_local_display.columns.tolist(),
        )

        plt.figure()
        shap.plots.waterfall(explanation, max_display=self.max_display, show=False)
        plt.tight_layout()
        plt.savefig(
            local_dir / f"{sample_name}_waterfall.png",
            bbox_inches="tight",
            dpi=300,
        )
        plt.close()

    def _build_global_importance_df(
        self,
        feature_names: list[str],
        shap_values_global: np.ndarray,
    ) -> pd.DataFrame:
        """
        Build a ranked global-importance table from SHAP values.
        """
        global_importance_df = pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.abs(shap_values_global).mean(axis=0),
                "mean_shap": shap_values_global.mean(axis=0),
            }
        ).sort_values("mean_abs_shap", ascending=False, ignore_index=True)

        return global_importance_df

    def _save_global_bar_plot(self, shap_values: np.ndarray, X: pd.DataFrame, save_path: Path) -> None:
        """
        Save the global SHAP bar plot.
        """
        plt.figure()
        shap.summary_plot(
            shap_values,
            X,
            plot_type="bar",
            max_display=self.max_display,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close()

    def _save_global_beeswarm_plot(self, shap_values: np.ndarray, X: pd.DataFrame, save_path: Path) -> None:
        """
        Save the global SHAP beeswarm plot.
        """
        plt.figure()
        shap.summary_plot(
            shap_values,
            X,
            max_display=self.max_display,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches="tight", dpi=300)
        plt.close()