from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .preprocessing import make_ml_ready


def _normalize_sex(series: pd.Series) -> pd.Series:
    """
    Normalize sex values into a binary numeric representation for diagnostics.

    Mapping:
    - M / MALE -> 1
    - F / FEMALE -> 0
    - unknown -> NaN
    """
    normalized = series.astype(str).str.strip().str.upper()
    return normalized.map(
        {
            "M": 1,
            "MALE": 1,
            "F": 0,
            "FEMALE": 0,
        }
    )


def _safe_corr(a: pd.Series, b: pd.Series | None, method: str = "pearson") -> float:
    """
    Compute correlation safely and return NaN when unavailable.
    """
    try:
        if b is None:
            return float("nan")

        ab = pd.concat([a, b], axis=1).dropna()
        if ab.shape[0] < 3:
            return float("nan")
        if ab.iloc[:, 0].nunique(dropna=True) < 2:
            return float("nan")
        if ab.iloc[:, 1].nunique(dropna=True) < 2:
            return float("nan")
        return float(ab.iloc[:, 0].corr(ab.iloc[:, 1], method=method))
    except Exception:
        return float("nan")


def _iqr_bounds(series: pd.Series) -> tuple[float, float]:
    """
    Compute Tukey IQR outlier bounds.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return float("nan"), float("nan")

    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def build_feature_summary(
    df_raw: pd.DataFrame,
    X: pd.DataFrame,
    y: pd.Series,
) -> pd.DataFrame:
    """
    Build one row per model feature with descriptive statistics and
    associations to key metadata.
    """
    age_series = None
    if "age" in df_raw.columns:
        age_series = pd.to_numeric(df_raw["age"], errors="coerce")

    sex_series = None
    if "sex" in df_raw.columns:
        sex_series = _normalize_sex(df_raw["sex"])

    rows: list[dict] = []
    y_numeric = pd.to_numeric(y, errors="coerce")

    for feature in X.columns:
        s = pd.to_numeric(X[feature], errors="coerce")

        missing_count = int(s.isna().sum())
        missing_fraction = float(missing_count / len(s)) if len(s) > 0 else float("nan")
        non_missing = s.dropna()

        if non_missing.empty:
            rows.append(
                {
                    "feature": feature,
                    "missing_count": missing_count,
                    "missing_fraction": missing_fraction,
                    "n_unique": 0,
                    "mean": float("nan"),
                    "std": float("nan"),
                    "variance": float("nan"),
                    "min": float("nan"),
                    "q1": float("nan"),
                    "median": float("nan"),
                    "q3": float("nan"),
                    "max": float("nan"),
                    "iqr": float("nan"),
                    "pearson_with_label": float("nan"),
                    "spearman_with_label": float("nan"),
                    "corr_with_age": float("nan"),
                    "corr_with_sex": float("nan"),
                    "mean_label_0": float("nan"),
                    "mean_label_1": float("nan"),
                    "mean_sex_0": float("nan"),
                    "mean_sex_1": float("nan"),
                }
            )
            continue

        q1 = float(non_missing.quantile(0.25))
        q3 = float(non_missing.quantile(0.75))

        rows.append(
            {
                "feature": feature,
                "missing_count": missing_count,
                "missing_fraction": missing_fraction,
                "n_unique": int(non_missing.nunique(dropna=True)),
                "mean": float(non_missing.mean()),
                "std": float(non_missing.std(ddof=0)),
                "variance": float(non_missing.var(ddof=0)),
                "min": float(non_missing.min()),
                "q1": q1,
                "median": float(non_missing.median()),
                "q3": q3,
                "max": float(non_missing.max()),
                "iqr": float(q3 - q1),
                "pearson_with_label": _safe_corr(s, y_numeric, method="pearson"),
                "spearman_with_label": _safe_corr(s, y_numeric, method="spearman"),
                "corr_with_age": _safe_corr(s, age_series, method="pearson"),
                "corr_with_sex": _safe_corr(s, sex_series, method="pearson"),
                "mean_label_0": float(s[y_numeric == 0].mean()) if (y_numeric == 0).any() else float("nan"),
                "mean_label_1": float(s[y_numeric == 1].mean()) if (y_numeric == 1).any() else float("nan"),
                "mean_sex_0": float(s[sex_series == 0].mean()) if sex_series is not None and (sex_series == 0).any() else float("nan"),
                "mean_sex_1": float(s[sex_series == 1].mean()) if sex_series is not None and (sex_series == 1).any() else float("nan"),
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df["abs_pearson_with_label"] = summary_df["pearson_with_label"].abs()
    summary_df["abs_spearman_with_label"] = summary_df["spearman_with_label"].abs()

    summary_df = summary_df.sort_values(
        by=["abs_pearson_with_label", "abs_spearman_with_label"],
        ascending=[False, False],
    ).reset_index(drop=True)

    return summary_df


def build_feature_correlation_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a compact correlation-focused table from the full feature summary.
    """
    cols = [
        "feature",
        "pearson_with_label",
        "spearman_with_label",
        "corr_with_age",
        "corr_with_sex",
        "abs_pearson_with_label",
        "abs_spearman_with_label",
    ]
    out = summary_df[cols].copy()
    out = out.sort_values(
        by=["abs_pearson_with_label", "abs_spearman_with_label"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return out


def build_feature_outlier_table(X: pd.DataFrame) -> pd.DataFrame:
    """
    Build one row per feature with IQR-based outlier counts.
    """
    rows: list[dict] = []

    for feature in X.columns:
        s = pd.to_numeric(X[feature], errors="coerce")
        lower, upper = _iqr_bounds(s)

        if not np.isfinite(lower) or not np.isfinite(upper):
            rows.append(
                {
                    "feature": feature,
                    "lower_bound": float("nan"),
                    "upper_bound": float("nan"),
                    "n_outliers_low": 0,
                    "n_outliers_high": 0,
                    "n_outliers_total": 0,
                    "outlier_fraction": float("nan"),
                }
            )
            continue

        low_mask = s < lower
        high_mask = s > upper
        total = int(low_mask.sum() + high_mask.sum())

        rows.append(
            {
                "feature": feature,
                "lower_bound": float(lower),
                "upper_bound": float(upper),
                "n_outliers_low": int(low_mask.sum()),
                "n_outliers_high": int(high_mask.sum()),
                "n_outliers_total": total,
                "outlier_fraction": float(total / len(s)) if len(s) > 0 else float("nan"),
            }
        )

    outlier_df = pd.DataFrame(rows).sort_values(
        by=["n_outliers_total", "outlier_fraction"],
        ascending=[False, False],
    ).reset_index(drop=True)
    return outlier_df


def save_diagnostics(
    input_csv: Path,
    output_dir: Path,
    use_age: bool,
    use_sex: bool,
) -> dict[str, Path]:
    """
    Load a processed dataset, compute diagnostics, and save output tables.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_csv)
    X, y = make_ml_ready(df, use_age=use_age, use_sex=use_sex)

    summary_df = build_feature_summary(df_raw=df, X=X, y=y)
    corr_df = build_feature_correlation_table(summary_df)
    outlier_df = build_feature_outlier_table(X)

    feature_summary_path = output_dir / "feature_summary.csv"
    feature_corr_path = output_dir / "feature_correlations.csv"
    feature_outlier_path = output_dir / "feature_outliers.csv"

    summary_df.to_csv(feature_summary_path, index=False)
    corr_df.to_csv(feature_corr_path, index=False)
    outlier_df.to_csv(feature_outlier_path, index=False)

    print(f"[SAVED] {feature_summary_path}")
    print(f"[SAVED] {feature_corr_path}")
    print(f"[SAVED] {feature_outlier_path}")

    print("\n[TOP] Features by label association")
    print(corr_df.head(15).to_string(index=False))

    print("\n[TOP] Features by outlier count")
    print(outlier_df.head(15).to_string(index=False))

    return {
        "feature_summary": feature_summary_path,
        "feature_correlations": feature_corr_path,
        "feature_outliers": feature_outlier_path,
    }


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the feature diagnostics utility.
    """
    parser = argparse.ArgumentParser(
        description="Generate feature diagnostics for a processed Pipeline 1 dataset."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        required=True,
        help="Processed dataset CSV to inspect.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where diagnostic CSV files will be saved.",
    )
    parser.add_argument(
        "--use-age",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Match the make_ml_ready age setting used during modeling.",
    )
    parser.add_argument(
        "--use-sex",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Match the make_ml_ready sex setting used during modeling.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_diagnostics(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        use_age=args.use_age,
        use_sex=args.use_sex,
    )


if __name__ == "__main__":
    main()