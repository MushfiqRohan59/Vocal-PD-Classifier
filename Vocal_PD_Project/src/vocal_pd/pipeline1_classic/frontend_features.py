from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import librosa
import numpy as np
import pandas as pd

from .feature_extractor import AudioFeatureExtractor


@dataclass(frozen=True)
class FrontendFeatureConfig:
    """
    Minimal Pipeline 1 frontend feature config for one uploaded WAV.

    This intentionally computes only the feature families your current
    Pipeline 1 training flow needs:
    - acoustic features from AudioFeatureExtractor
    - MFCC means
    - MFCC variances
    - LPC variances
    - optional age / sex fields

    Notes
    -----
    - MFCC/LPC settings here follow the practical small-window setup discussed
      for your project:
        * sr = 8000
        * frame_length = 256 samples  (~32 ms)
        * hop_length = 128 samples    (50% overlap)
        * 10 MFCC coefficients
        * LPC order = 10
    - Features are later aligned to the exact saved `feature_columns` of the
      trained model, so extra computed fields do not hurt.
    """

    target_sr: int = 8000

    # Keep these aligned with your Pipeline 1 extraction choices.
    segment_mode: str = "central_voiced"
    segment_duration_sec: float = 1.5
    silence_top_db: float = 25.0

    # Default / sex-aware pitch bounds for AudioFeatureExtractor
    f0_min: int = 75
    f0_max: int = 500
    male_f0_min: int = 75
    male_f0_max: int = 300
    female_f0_min: int = 100
    female_f0_max: int = 500
    use_sex_aware_pitch_bounds: bool = False

    # Spectral frontend settings for MFCC / LPC
    frame_length: int = 256
    hop_length: int = 128
    n_mfcc: int = 10
    lpc_order: int = 10


def _safe_float(value: Any) -> float | None:
    """
    Convert a value to float when possible; otherwise return None.
    """
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def _encode_sex_feature(sex: str | None) -> float | None:
    """
    Match Pipeline 1 preprocessing sex encoding:
    - M / MALE -> 1
    - F / FEMALE -> 0
    - unknown   -> None
    """
    if sex is None:
        return None

    text = str(sex).strip().upper()
    if text in {"M", "MALE"}:
        return 1.0
    if text in {"F", "FEMALE"}:
        return 0.0
    return None


def _build_audio_feature_extractor(
    cfg: FrontendFeatureConfig,
) -> AudioFeatureExtractor:
    """
    Create the same acoustic feature extractor used in Pipeline 1.
    """
    return AudioFeatureExtractor(
        target_sr=cfg.target_sr,
        f0_min=cfg.f0_min,
        f0_max=cfg.f0_max,
        segment_mode=cfg.segment_mode,
        segment_duration_sec=cfg.segment_duration_sec,
        silence_top_db=cfg.silence_top_db,
        male_f0_min=cfg.male_f0_min,
        male_f0_max=cfg.male_f0_max,
        female_f0_min=cfg.female_f0_min,
        female_f0_max=cfg.female_f0_max,
    )


def _load_analysis_waveform(
    wav_path: str | Path,
    cfg: FrontendFeatureConfig,
    extractor: AudioFeatureExtractor,
) -> tuple[np.ndarray, int]:
    """
    Load the uploaded WAV and select the same analysis segment used by the
    acoustic extractor.
    """
    wav_path = Path(wav_path)
    if not wav_path.exists():
        raise FileNotFoundError(f"WAV file does not exist: {wav_path}")

    y, sr = librosa.load(str(wav_path), sr=cfg.target_sr, mono=True)
    y = np.asarray(y, dtype=np.float32)

    if y.size == 0:
        raise ValueError(f"Loaded WAV is empty: {wav_path}")

    y_seg = extractor._select_analysis_segment(y=y, sr=sr)
    y_seg = np.asarray(y_seg, dtype=np.float32)

    if y_seg.size == 0:
        y_seg = y

    return y_seg, sr


def _ensure_min_length(
    y: np.ndarray,
    frame_length: int,
) -> np.ndarray:
    """
    Pad short waveforms so frame-based feature extraction always works.
    """
    y = np.asarray(y, dtype=np.float32)
    if y.size >= frame_length:
        return y
    return librosa.util.fix_length(y, size=frame_length).astype(np.float32)


def _compute_mfcc_features(
    y: np.ndarray,
    sr: int,
    cfg: FrontendFeatureConfig,
) -> dict[str, float | None]:
    """
    Compute MFCC mean and variance features.

    Output keys:
    - MFCC1 ... MFCC10
    - MFCC1_var ... MFCC10_var
    """
    y = _ensure_min_length(y, cfg.frame_length)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=cfg.n_mfcc,
        n_fft=cfg.frame_length,
        hop_length=cfg.hop_length,
        center=False,
    )

    features: dict[str, float | None] = {}

    for i in range(cfg.n_mfcc):
        coeff = np.asarray(mfcc[i], dtype=float)
        coeff = coeff[np.isfinite(coeff)]

        idx = i + 1
        if coeff.size == 0:
            features[f"MFCC{idx}"] = None
            features[f"MFCC{idx}_var"] = None
        else:
            features[f"MFCC{idx}"] = float(np.mean(coeff))
            features[f"MFCC{idx}_var"] = float(np.var(coeff, ddof=0))

    return features


def _frame_waveform(
    y: np.ndarray,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    """
    Frame a waveform into overlapping analysis windows.

    Returns shape:
        (n_frames, frame_length)
    """
    y = _ensure_min_length(y, frame_length)

    if y.size == frame_length:
        return y.reshape(1, frame_length)

    frames = librosa.util.frame(
        y,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    return np.asarray(frames.T, dtype=np.float32)


def _compute_lpc_var_features(
    y: np.ndarray,
    cfg: FrontendFeatureConfig,
) -> dict[str, float | None]:
    """
    Compute LPC variance features across short-time frames.

    Output keys:
    - lpcv_lpc1 ... lpcv_lpc10

    Assumption
    ----------
    This matches the most likely naming produced by your current
    `ClassicDatasetBuilder` when LPC workbook columns are named LPC1..LPC10.
    """
    frames = _frame_waveform(
        y=y,
        frame_length=cfg.frame_length,
        hop_length=cfg.hop_length,
    )

    window = np.hanning(cfg.frame_length).astype(np.float32)
    coeff_rows: list[np.ndarray] = []

    for frame in frames:
        frame = np.asarray(frame, dtype=np.float32)

        if not np.any(np.isfinite(frame)):
            continue
        if np.max(np.abs(frame)) < 1e-10:
            continue

        try:
            coeffs = librosa.lpc(frame * window, order=cfg.lpc_order)
            coeffs = np.asarray(coeffs, dtype=float)

            # librosa.lpc returns [1, a1, a2, ...]
            coeffs = coeffs[1 : cfg.lpc_order + 1]

            if coeffs.shape[0] != cfg.lpc_order:
                continue
            if not np.all(np.isfinite(coeffs)):
                continue

            coeff_rows.append(coeffs)
        except Exception:
            continue

    features: dict[str, float | None] = {}

    if not coeff_rows:
        for i in range(1, cfg.lpc_order + 1):
            features[f"lpcv_lpc{i}"] = None
        return features

    coeff_matrix = np.vstack(coeff_rows)

    for i in range(cfg.lpc_order):
        features[f"lpcv_lpc{i + 1}"] = float(np.var(coeff_matrix[:, i], ddof=0))

    return features


def build_pipeline1_raw_feature_dict(
    wav_path: str | Path,
    *,
    age: float | int | None = None,
    sex: str | None = None,
    use_age: bool = False,
    use_sex: bool = False,
    cfg: FrontendFeatureConfig | None = None,
) -> dict[str, Any]:
    """
    Build the raw frontend feature dict for one uploaded WAV.

    Included families
    -----------------
    - Pipeline 1 acoustic features from AudioFeatureExtractor
    - MFCC1..MFCC10
    - MFCC1_var..MFCC10_var
    - lpcv_lpc1..lpcv_lpc10
    - optional age / sex
    """
    cfg = cfg or FrontendFeatureConfig()
    wav_path = Path(wav_path)

    extractor = _build_audio_feature_extractor(cfg)

    acoustic_features = extractor.extract(
        wav_path=wav_path,
        sex=sex if cfg.use_sex_aware_pitch_bounds else None,
    )

    y_seg, sr = _load_analysis_waveform(
        wav_path=wav_path,
        cfg=cfg,
        extractor=extractor,
    )

    mfcc_features = _compute_mfcc_features(
        y=y_seg,
        sr=sr,
        cfg=cfg,
    )
    lpc_var_features = _compute_lpc_var_features(
        y=y_seg,
        cfg=cfg,
    )

    raw_features: dict[str, Any] = {}
    raw_features.update(acoustic_features)
    raw_features.update(mfcc_features)
    raw_features.update(lpc_var_features)

    if use_age:
        raw_features["age"] = _safe_float(age)

    if use_sex:
        raw_features["sex"] = _encode_sex_feature(sex)

    return raw_features


def align_feature_dict_to_columns(
    feature_dict: dict[str, Any],
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """
    Align a raw feature dict to the exact model input column order.

    Missing values are left as NaN intentionally because your sklearn
    pipelines are expected to handle them with their internal imputers.
    """
    ordered_cols = [str(col) for col in feature_columns]
    row: dict[str, Any] = {}

    for col in ordered_cols:
        value = feature_dict.get(col, np.nan)
        if value is None:
            value = np.nan
        row[col] = value

    return pd.DataFrame([row], columns=ordered_cols)


def build_pipeline1_features_for_model(
    wav_path: str | Path,
    *,
    feature_columns: Sequence[str],
    use_age: bool = False,
    use_sex: bool = False,
    age: float | int | None = None,
    sex: str | None = None,
    cfg: FrontendFeatureConfig | None = None,
) -> pd.DataFrame:
    """
    Main frontend-facing helper for Pipeline 1.

    This returns a one-row DataFrame whose columns exactly match the trained
    model's saved `feature_columns`.
    """
    raw_features = build_pipeline1_raw_feature_dict(
        wav_path=wav_path,
        age=age,
        sex=sex,
        use_age=use_age,
        use_sex=use_sex,
        cfg=cfg,
    )
    return align_feature_dict_to_columns(
        feature_dict=raw_features,
        feature_columns=feature_columns,
    )


def build_pipeline1_features_from_metadata(
    wav_path: str | Path,
    model_metadata: dict[str, Any],
    *,
    age: float | int | None = None,
    sex: str | None = None,
    cfg: FrontendFeatureConfig | None = None,
) -> pd.DataFrame:
    """
    Convenience wrapper using saved Pipeline 1 model metadata.

    Expected metadata keys
    ----------------------
    - feature_columns
    - use_age
    - use_sex
    """
    feature_columns = model_metadata.get("feature_columns")
    if not feature_columns:
        raise KeyError("model_metadata must contain 'feature_columns'.")

    return build_pipeline1_features_for_model(
        wav_path=wav_path,
        feature_columns=feature_columns,
        use_age=bool(model_metadata.get("use_age", False)),
        use_sex=bool(model_metadata.get("use_sex", False)),
        age=age,
        sex=sex,
        cfg=cfg,
    )


def summarize_feature_alignment(
    feature_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Small debug helper for frontend/backend logging.
    """
    if feature_df.shape[0] != 1:
        raise ValueError("Expected a single-row feature dataframe.")

    row = feature_df.iloc[0]
    missing_cols = [str(c) for c in feature_df.columns if pd.isna(row[c])]
    present_cols = [str(c) for c in feature_df.columns if not pd.isna(row[c])]

    return {
        "n_columns": int(feature_df.shape[1]),
        "n_present": int(len(present_cols)),
        "n_missing": int(len(missing_cols)),
        "present_columns": present_cols,
        "missing_columns": missing_cols,
    }