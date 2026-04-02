from __future__ import annotations

from dataclasses import dataclass

from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


@dataclass
class ClassicModelFactory:
    """
    Factory for Pipeline 1 classical model pipelines.

    Each pipeline is built to be leakage-safe under nested cross-validation.
    Preprocessing steps are fitted only inside each training fold.

    A low-variance filter is included in every model path so constant or
    near-constant features can be removed without introducing a separate
    feature-selection workflow.
    """
    seed: int = 42
    variance_threshold: float = 0.0

    def _make_scaled_pipeline(self, clf) -> Pipeline:
        """
        Build a pipeline for models that benefit from scaling.

        Order:
        - median imputation
        - low-variance filtering
        - standard scaling
        - classifier
        """
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("variance", VarianceThreshold(threshold=self.variance_threshold)),
                ("scaler", StandardScaler()),
                ("clf", clf),
            ]
        )

    def _make_unscaled_pipeline(self, clf) -> Pipeline:
        """
        Build a pipeline for tree-based models that do not require scaling.

        Order:
        - median imputation
        - low-variance filtering
        - classifier
        """
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("variance", VarianceThreshold(threshold=self.variance_threshold)),
                ("clf", clf),
            ]
        )

    def build_models(self) -> dict[str, Pipeline]:
        """
        Build the full set of classical model pipelines.

        Returned model names are kept stable because they are used by:
        - grid configuration
        - saved artifact metadata
        - registry export
        - frontend/backend lookup
        """
        logreg = LogisticRegression(
            random_state=self.seed,
            max_iter=3000,
        )

        svm_rbf = SVC(
            kernel="rbf",
            probability=True,
            random_state=self.seed,
        )

        random_forest = RandomForestClassifier(
            random_state=self.seed,
            n_estimators=300,
        )

        xgboost = XGBClassifier(
            random_state=self.seed,
            n_estimators=300,
            eval_metric="logloss",
            use_label_encoder=False,
            tree_method="hist",
            verbosity=0,
        )

        return {
            "LogReg": self._make_scaled_pipeline(logreg),
            "SVM_RBF": self._make_scaled_pipeline(svm_rbf),
            "RandomForest": self._make_unscaled_pipeline(random_forest),
            "XGBoost": self._make_unscaled_pipeline(xgboost),
        }