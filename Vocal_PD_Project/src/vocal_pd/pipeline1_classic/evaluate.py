# src/vocal_pd/run_pipeline_1/evaluate.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_score,
    recall_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)
import matplotlib.pyplot as plt


def specificity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    return float(tn / (tn + fp + 1e-12))


@dataclass
class ClassicEvaluator:
    """
    Used by trainer.py and scripts to produce consistent outputs + plots.
    """

    def evaluate(self, model, X, y, plots_dir: Path, title: str) -> dict:
        plots_dir.mkdir(parents=True, exist_ok=True)

        y_pred = model.predict(X)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X)[:, 1]
        else:
            y_prob = y_pred.astype(float)

        # confusion matrix values
        cm = confusion_matrix(y, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        metrics = {
            "accuracy": float(accuracy_score(y, y_pred)),
            "precision": float(precision_score(y, y_pred, zero_division=0)),
            "recall": float(recall_score(y, y_pred, zero_division=0)),
            "f1": float(f1_score(y, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, y_prob)) if len(set(y)) > 1 else float("nan"),
            "specificity": specificity(y.to_numpy(), y_pred),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        }

        # Terminal output (final evaluation summary)
        print("\n" + "=" * 70)
        print("FINAL TEST EVALUATION")
        print("=" * 70)
        print(f"Model: {title}")
        print(f"Accuracy:    {metrics['accuracy']:.4f}")
        print(f"Precision:   {metrics['precision']:.4f}")
        print(f"Recall:      {metrics['recall']:.4f}")
        print(f"F1-score:    {metrics['f1']:.4f}")
        print(f"ROC-AUC:     {metrics['roc_auc']:.4f}")
        print(f"Specificity: {metrics['specificity']:.4f}")
        print(f"Confusion Matrix (TN, FP, FN, TP): {tn}, {fp}, {fn}, {tp}")
        print("=" * 70)

        # Confusion matrix plot
        ConfusionMatrixDisplay.from_predictions(y, y_pred)
        plt.title(f"CM - {title}")
        plt.savefig(plots_dir / f"cm_{title}.png", bbox_inches="tight")
        plt.close()

        # ROC plot
        try:
            RocCurveDisplay.from_predictions(y, y_prob)
            plt.title(f"ROC - {title}")
            plt.savefig(plots_dir / f"roc_{title}.png", bbox_inches="tight")
            plt.close()
        except Exception:
            pass

        return metrics