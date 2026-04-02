from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from vocal_pd.data.dataset_index import DatasetIndexBuilder
from vocal_pd.data.metadata_loader import load_demographics_excel, load_mfcc_sheet
from .feature_extractor import AudioFeatureExtractor
from .mfcc_loader import detect_mfcc_columns


@dataclass
class ClassicDatasetBuilder:
    """
    Build the full Pipeline 1 classic dataset by merging:
    - audio index
    - demographics sheet
    - MFCC means sheet
    - MFCC variance sheet
    - LPC_vars sheet
    - extracted acoustic features

    The canonical merge key is: sample_id

    A toggle is included for sex-aware pitch extraction. This affects only
    feature extraction settings and does not force sex to become a model input.
    """
    audio_root: Path
    demographics_xlsx: Path
    mfcc_sheet_name: str
    extractor: AudioFeatureExtractor
    use_sex_aware_pitch_bounds: bool = False

    # MFCC variance integration is enabled by default because the workbook
    # already provides a dedicated MFCC_vars sheet.
    include_mfcc_vars: bool = True
    mfcc_var_sheet_name: str = "MFCC_vars"

    def build(self) -> pd.DataFrame:
        """
        Build the merged dataset used by downstream training.

        Key implementation detail:
        Each upstream source can expose the sample key under different names, so
        every source is normalized to the canonical column 'sample_id' before
        merging.
        """
        index_df = DatasetIndexBuilder(self.audio_root).build()
        index_df = self._standardise_index_keys(index_df)
        self._require_columns(
            df=index_df,
            required=["sample_id", "filepath", "label"],
            df_name="audio index",
        )

        demo_df = load_demographics_excel(self.demographics_xlsx)
        demo_df = self._standardise_demo_keys(demo_df)
        self._require_columns(
            df=demo_df,
            required=["sample_id"],
            df_name="demographics sheet",
        )

        mfcc_mean_df = load_mfcc_sheet(self.demographics_xlsx, self.mfcc_sheet_name)
        mfcc_mean_df = self._standardise_mfcc_keys(mfcc_mean_df)
        self._require_columns(
            df=mfcc_mean_df,
            required=["sample_id"],
            df_name=f"MFCC means sheet '{self.mfcc_sheet_name}'",
        )
        mfcc_mean_cols = detect_mfcc_columns(mfcc_mean_df)

        # The audio index provides the canonical filepath and label for the
        # dataset. Demographics are merged first because age/sex may be used
        # later during feature extraction.
        merged = index_df.merge(demo_df, on="sample_id", how="left")

        # Merge MFCC mean features.
        mfcc_mean_keep = ["sample_id"] + mfcc_mean_cols
        merged = merged.merge(mfcc_mean_df[mfcc_mean_keep], on="sample_id", how="left")
        print(f"[DEBUG] Merged MFCC means: +{len(mfcc_mean_cols)} features")

        # Merge MFCC variance features when enabled.
        if self.include_mfcc_vars:
            mfcc_var_df = self._load_mfcc_variance_sheet()
            merged = merged.merge(mfcc_var_df, on="sample_id", how="left")
            print(f"[DEBUG] Merged MFCC vars: +{mfcc_var_df.shape[1] - 1} features")

        # Merge LPC variance features from the workbook.
        lpcv_df = self._load_lpc_vars_sheet()
        merged = merged.merge(lpcv_df, on="sample_id", how="left")
        print(f"[DEBUG] Merged LPC_vars: +{lpcv_df.shape[1] - 1} features")

        # Extract acoustic features from each waveform. Sex metadata is passed
        # only when the dedicated extraction toggle is enabled.
        feat_rows = []
        for _, row in merged.iterrows():
            sex_value = row.get("sex") if self.use_sex_aware_pitch_bounds else None
            feat_rows.append(
                self.extractor.extract(
                    wav_path=Path(row["filepath"]),
                    sex=sex_value,
                )
            )

        feat_df = pd.DataFrame(feat_rows)

        out = pd.concat(
            [merged.reset_index(drop=True), feat_df.reset_index(drop=True)],
            axis=1,
        )

        target_new_features = [
            "rpde",
            "dfa",
            "ppe",
            "d2",
            "spread1",
            "spread2",
            "gne",
            "mdvp_rap",
            "jitter_abs",
            "mdvp_rpq",
            "mdvp_apq",
            "voiced_duration_sec",
            "voiced_ratio",
            "f0_std",
            "f0_median",
            "f0_iqr",
        ]
        present = [c for c in target_new_features if c in out.columns]
        missing = [c for c in target_new_features if c not in out.columns]

        print(f"[DEBUG] Target new features present ({len(present)}): {present}")
        print(f"[DEBUG] Target new features missing ({len(missing)}): {missing}")
        print(f"[DEBUG] Final merged dataset shape: {out.shape}")
        print(
            "[DEBUG] Sex-aware pitch bounds used during extraction: "
            f"{self.use_sex_aware_pitch_bounds}"
        )
        print(f"[DEBUG] MFCC variance sheet merged: {self.include_mfcc_vars}")

        return out

    @staticmethod
    def _require_columns(df: pd.DataFrame, required: list[str], df_name: str) -> None:
        """
        Validate that a dataframe contains the expected columns after
        standardization.

        Raising an explicit error here makes upstream schema issues easier to
        diagnose than failing later during a merge.
        """
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(
                f"{df_name} is missing required columns after standardization: {missing}. "
                f"Available columns: {list(df.columns)}"
            )

    @staticmethod
    def _normalise_sample_id(series: pd.Series) -> pd.Series:
        """
        Normalize raw sample identifiers into a canonical string key.

        This removes:
        - leading/trailing whitespace
        - '.wav' suffix when present

        The final key is stored as text because workbook sheets and file-derived
        IDs often arrive with mixed numeric/string formatting.
        """
        return (
            series.astype(str)
            .str.strip()
            .str.replace(".wav", "", regex=False)
        )

    @classmethod
    def _standardise_index_keys(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize the audio index dataframe.

        DatasetIndexBuilder is expected to provide filepath and label, but the
        sample identifier column name can vary. This method normalizes it to
        'sample_id'.

        Supported source names include:
        - sample_id
        - Sample ID
        - Sample
        - stem
        - file_stem
        - filename
        - filepath-derived stem fallback
        """
        df = df.copy()
        df.columns = df.columns.astype(str).str.strip()

        if "sample_id" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["sample_id"])
        elif "Sample ID" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["Sample ID"])
        elif "Sample" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["Sample"])
        elif "stem" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["stem"])
        elif "file_stem" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["file_stem"])
        elif "filename" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["filename"])
        elif "filepath" in df.columns:
            df["sample_id"] = df["filepath"].astype(str).map(lambda x: Path(x).stem.strip())

        if "label" not in df.columns and "Label" in df.columns:
            df["label"] = df["Label"]
        if "filepath" not in df.columns and "file_path" in df.columns:
            df["filepath"] = df["file_path"]

        return df

    @classmethod
    def _standardise_demo_keys(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize demographics sheet keys and metadata names.
        """
        df = df.copy()
        df.columns = df.columns.astype(str).str.strip()

        if "Sample ID" in df.columns and "sample_id" not in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["Sample ID"])
        elif "sample_id" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["sample_id"])
        elif "Sample" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["Sample"])

        if "Age" in df.columns and "age" not in df.columns:
            df["age"] = df["Age"]
        if "Sex" in df.columns and "sex" not in df.columns:
            df["sex"] = df["Sex"]

        if "Label" in df.columns and "label_sheet" not in df.columns:
            df["label_sheet"] = df["Label"]
        elif "label" in df.columns and "label_sheet" not in df.columns:
            df["label_sheet"] = df["label"]

        cols_to_drop = [
            c for c in ["Sample ID", "Sample", "Age", "Sex", "Label", "label"]
            if c in df.columns
        ]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop, errors="ignore")

        return df

    @classmethod
    def _standardise_mfcc_keys(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize MFCC sheet keys.
        """
        df = df.copy()
        df.columns = df.columns.astype(str).str.strip()

        if "Sample ID" in df.columns and "sample_id" not in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["Sample ID"])
        elif "sample_id" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["sample_id"])
        elif "Sample" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["Sample"])

        return df

    @classmethod
    def _standardise_generic_sheet_keys(cls, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize keys for workbook feature sheets such as LPC_vars.

        This method:
        - creates canonical sample_id
        - normalizes common metadata names
        - removes duplicate source columns that should not propagate after merge
        """
        df = df.copy()
        df.columns = df.columns.astype(str).str.strip()

        if "sample_id" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["sample_id"])
        elif "Sample ID" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["Sample ID"])
        elif "Sample" in df.columns:
            df["sample_id"] = cls._normalise_sample_id(df["Sample"])

        if "Age" in df.columns and "age" not in df.columns:
            df["age"] = df["Age"]
        if "Sex" in df.columns and "sex" not in df.columns:
            df["sex"] = df["Sex"]

        if "Label" in df.columns and "label_sheet" not in df.columns:
            df["label_sheet"] = df["Label"]
        elif "label" in df.columns and "label_sheet" not in df.columns:
            df["label_sheet"] = df["label"]

        cols_to_drop = [
            c for c in ["Sample ID", "Sample", "Age", "Sex", "Label", "label"]
            if c in df.columns
        ]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop, errors="ignore")

        return df

    def _load_mfcc_variance_sheet(self) -> pd.DataFrame:
        """
        Load MFCC variance sheet and return:
            sample_id + renamed MFCC variance columns

        Example output columns:
            sample_id, MFCC1_var, ..., MFCC10_var
        """
        df = load_mfcc_sheet(self.demographics_xlsx, self.mfcc_var_sheet_name)
        df = self._standardise_mfcc_keys(df)

        if "sample_id" not in df.columns:
            raise KeyError(
                f"MFCC variance sheet '{self.mfcc_var_sheet_name}' missing sample_id "
                f"after standardization. Available columns: {list(df.columns)}"
            )

        mfcc_var_cols = detect_mfcc_columns(df)
        if not mfcc_var_cols:
            raise KeyError(
                f"MFCC variance sheet '{self.mfcc_var_sheet_name}' does not contain "
                "detectable MFCC columns."
            )

        rename_cols = {c: f"{c}_var" for c in mfcc_var_cols}
        out = df[["sample_id"] + mfcc_var_cols].rename(columns=rename_cols)
        return out

    def _load_lpc_vars_sheet(self) -> pd.DataFrame:
        """
        Load the LPC_vars sheet and return:
            sample_id + prefixed LPC variance columns

        Example output columns:
            sample_id, lpcv_lpc1, ..., lpcv_lpc10
        """
        df = pd.read_excel(self.demographics_xlsx, sheet_name="LPC_vars")
        df = self._standardise_generic_sheet_keys(df)

        if "sample_id" not in df.columns:
            raise KeyError(
                "LPC_vars sheet missing sample_id after standardization. "
                f"Available columns: {list(df.columns)}"
            )

        exclude = {
            "sample_id",
            "label",
            "label_sheet",
            "age",
            "sex",
            "Sample",
            "Sample ID",
            "Label",
            "Age",
            "Sex",
        }
        feature_cols = [c for c in df.columns if c not in exclude]

        rename_cols = {c: f"lpcv_{str(c).strip().lower()}" for c in feature_cols}
        out = df[["sample_id"] + feature_cols].rename(columns=rename_cols)

        return out