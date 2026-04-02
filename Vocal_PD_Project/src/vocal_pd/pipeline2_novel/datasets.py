from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence, Tuple, Union

import json
import numpy as np
import pandas as pd
import librosa

from .spectrograms import SpectrogramMaker
from .augmentations import WaveformAugmenter, Augmenter


PathLikeSeq = Union[list[Path], tuple[Path, ...], np.ndarray]
LabelSeq = Union[list[int], tuple[int, ...], np.ndarray]


_METADATA_COLUMNS = [
    "chunk_row_id",
    "filepath",
    "filename",
    "file_id",
    "sample_id",
    "label",
    "chunk_index",
    "start_sample",
    "end_sample",
    "start_sec",
    "end_sec",
    "source_num_samples",
    "chunk_num_samples",
    "was_padded",
    "augment_applied",
]


def _empty_metadata_df() -> pd.DataFrame:
    """
    Create an empty metadata table with the expected schema.
    """
    return pd.DataFrame(columns=_METADATA_COLUMNS)


@dataclass
class NovelDatasetSplit:
    """
    Container for one Pipeline 2 dataset split.

    Attributes
    ----------
    X
        Spectrogram tensor of shape (N, time_frames, n_mels, 1).
    y
        Binary labels of shape (N,).
    metadata
        Per-chunk metadata aligned row-for-row with X and y.

    Why this exists
    ---------------
    Chunk-level models need extra bookkeeping so later evaluation can be
    performed at file or patient level. This object keeps that mapping attached
    to the arrays instead of discarding it during preprocessing.
    """

    X: np.ndarray
    y: np.ndarray
    metadata: pd.DataFrame

    def __post_init__(self) -> None:
        """
        Validate internal alignment between arrays and metadata.
        """
        self.X = np.asarray(self.X, dtype=np.float32)
        self.y = np.asarray(self.y, dtype=np.int64)

        if not isinstance(self.metadata, pd.DataFrame):
            self.metadata = pd.DataFrame(self.metadata)

        if self.metadata.empty:
            self.metadata = _empty_metadata_df()

        missing_cols = [c for c in _METADATA_COLUMNS if c not in self.metadata.columns]
        for col in missing_cols:
            self.metadata[col] = np.nan

        self.metadata = self.metadata[_METADATA_COLUMNS].reset_index(drop=True)

        if len(self.X) != len(self.y):
            raise ValueError(
                f"X and y length mismatch: len(X)={len(self.X)} vs len(y)={len(self.y)}"
            )

        if len(self.metadata) not in (0, len(self.y)):
            raise ValueError(
                "metadata length must be zero or equal to the number of samples. "
                f"Got len(metadata)={len(self.metadata)} and len(y)={len(self.y)}."
            )

        if len(self.metadata) == 0 and len(self.y) > 0:
            self.metadata = _empty_metadata_df().reindex(range(len(self.y))).copy()

        if len(self.metadata) == len(self.y):
            self.metadata["label"] = pd.to_numeric(
                self.metadata["label"], errors="coerce"
            ).fillna(pd.Series(self.y)).astype(int)

    @property
    def file_ids(self) -> np.ndarray:
        """
        Return the file identifier for each chunk.
        """
        return self.metadata["file_id"].astype(str).to_numpy()

    @property
    def sample_ids(self) -> np.ndarray:
        """
        Return the sample identifier for each chunk.

        A separate sample identifier is kept because some datasets may later use
        a patient-level id that differs from the filename stem.
        """
        return self.metadata["sample_id"].astype(str).to_numpy()

    def to_records(self) -> list[dict[str, Any]]:
        """
        Convert metadata to JSON-safe records.
        """
        return self.metadata.to_dict(orient="records")


@dataclass
class NovelDatasetBuilder:
    """
    Build spectrogram arrays and aligned chunk metadata for Pipeline 2.

    Processing order
    ----------------
    1. Load full raw audio.
    2. Normalize amplitude.
    3. Apply spectral-gating denoising when enabled.
    4. Slice the cleaned waveform into sliding windows.
    5. Optionally apply waveform augmentation to training chunks.
    6. Convert each chunk into a log-mel spectrogram.
    7. Optionally apply spectrogram masking to training chunks.
    8. Add the channel dimension expected by Conv2D models.

    Why this class is being expanded
    --------------------------------
    The earlier builder returned only X and y. That was sufficient for chunk-
    level training but not for patient/file-level evaluation. The added metadata
    makes it possible to aggregate chunk predictions back to the original source
    recording later in the pipeline.
    """

    spec: SpectrogramMaker
    wav_aug: WaveformAugmenter
    spec_aug: Augmenter
    seed: int

    def build_split(
        self,
        wav_paths: PathLikeSeq,
        labels: LabelSeq,
        augment: bool = False,
        hop_sec: float = 0.5,
    ) -> NovelDatasetSplit:
        """
        Convert WAV files into a metadata-aware dataset split.

        Parameters
        ----------
        wav_paths
            Paths to source WAV files.
        labels
            One binary label per source WAV file.
        augment
            Enable training-only augmentation.
        hop_sec
            Step size of the sliding window in seconds.

        Returns
        -------
        NovelDatasetSplit
            Spectrograms, labels, and per-chunk metadata.
        """
        wav_list = [Path(p) for p in wav_paths]
        y_list_src = np.asarray(labels, dtype=np.int64)

        if len(wav_list) != len(y_list_src):
            raise ValueError(
                "wav_paths and labels must have the same length. "
                f"Got {len(wav_list)} paths and {len(y_list_src)} labels."
            )

        rng = np.random.default_rng(self.seed)
        spectrograms: list[np.ndarray] = []
        chunk_labels: list[int] = []
        metadata_rows: list[dict[str, Any]] = []

        for src_idx, (wav_path, label) in enumerate(zip(wav_list, y_list_src)):
            try:
                y_raw, sr = librosa.load(wav_path, sr=self.spec.sr)

                # Amplitude normalization keeps waveform scale consistent before
                # denoising and spectrogram conversion.
                max_abs = float(np.max(np.abs(y_raw))) if len(y_raw) > 0 else 0.0
                if max_abs > 0.0:
                    y_raw = y_raw / max_abs

                # Spectral gating is applied to the full source recording before
                # chunking so every chunk is derived from the same cleaned signal.
                if getattr(self.spec, "noise_reduction", False) and hasattr(
                    self.spec, "_spectral_gate"
                ):
                    y_raw = self.spec._spectral_gate(y_raw)

                chunk_records = self._slice_waveform_into_chunks(
                    waveform=y_raw,
                    sr=sr,
                    window_sec=self.spec.duration_sec,
                    hop_sec=hop_sec,
                )

                file_id = self._make_file_id(wav_path)
                sample_id = self._make_sample_id(wav_path)

                for chunk_index, chunk_info in enumerate(chunk_records):
                    chunk = chunk_info["waveform"]

                    augment_applied = False
                    if augment and getattr(self.wav_aug, "enabled", False):
                        chunk = self.wav_aug.apply(chunk, rng)
                        augment_applied = True

                    logmel = self.spec.waveform_to_logmel(chunk)

                    if augment and getattr(self.spec_aug, "enabled", False):
                        logmel = self.spec_aug.apply(logmel, rng)
                        augment_applied = True or augment_applied

                    # Conv2D models expect a channel dimension.
                    logmel = logmel[..., np.newaxis]

                    spectrograms.append(logmel.astype(np.float32))
                    chunk_labels.append(int(label))

                    start_sample = int(chunk_info["start_sample"])
                    end_sample = int(chunk_info["end_sample"])
                    source_num_samples = int(chunk_info["source_num_samples"])
                    chunk_num_samples = int(chunk_info["chunk_num_samples"])
                    was_padded = bool(chunk_info["was_padded"])

                    metadata_rows.append(
                        {
                            "chunk_row_id": len(metadata_rows),
                            "filepath": str(wav_path),
                            "filename": wav_path.name,
                            "file_id": file_id,
                            "sample_id": sample_id,
                            "label": int(label),
                            "chunk_index": int(chunk_index),
                            "start_sample": start_sample,
                            "end_sample": end_sample,
                            "start_sec": float(start_sample / sr),
                            "end_sec": float(end_sample / sr),
                            "source_num_samples": source_num_samples,
                            "chunk_num_samples": chunk_num_samples,
                            "was_padded": was_padded,
                            "augment_applied": bool(augment_applied),
                        }
                    )

            except Exception as exc:
                print(f"  [WARN] Failed to process {wav_path}: {exc}")

        if len(spectrograms) == 0:
            raise ValueError(
                "No spectrogram chunks were generated. "
                "Check file paths, audio loading, and preprocessing settings."
            )

        X = np.stack(spectrograms, axis=0).astype(np.float32)
        y = np.asarray(chunk_labels, dtype=np.int64)
        metadata = pd.DataFrame(metadata_rows, columns=_METADATA_COLUMNS)

        print(
            f"    -> Generated {len(X)} chunks from {len(wav_list)} source files."
        )
        return NovelDatasetSplit(X=X, y=y, metadata=metadata)

    def build_arrays(
        self,
        wav_paths: PathLikeSeq,
        labels: LabelSeq,
        augment: bool = False,
        hop_sec: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Backward-compatible array-only wrapper.

        Why this method stays in place
        ------------------------------
        The current runner still expects `build_arrays(...) -> (X, y)`. Keeping
        this method avoids a break while the later files are updated to consume
        metadata-aware dataset objects.
        """
        split = self.build_split(
            wav_paths=wav_paths,
            labels=labels,
            augment=augment,
            hop_sec=hop_sec,
        )
        return split.X, split.y

    def build_arrays_with_metadata(
        self,
        wav_paths: PathLikeSeq,
        labels: LabelSeq,
        augment: bool = False,
        hop_sec: float = 0.5,
    ) -> NovelDatasetSplit:
        """
        Explicit metadata-aware API for the refactored pipeline.
        """
        return self.build_split(
            wav_paths=wav_paths,
            labels=labels,
            augment=augment,
            hop_sec=hop_sec,
        )

    # ------------------------------------------------------------------
    # Chunking helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _slice_waveform_into_chunks(
        waveform: np.ndarray,
        sr: int,
        window_sec: float,
        hop_sec: float,
    ) -> list[dict[str, Any]]:
        """
        Slice one waveform into fixed-length overlapping chunks.

        A tail-aligned final chunk is added when the hop schedule would
        otherwise discard the end of the recording.
        """
        window_samples = int(round(window_sec * sr))
        hop_samples = max(1, int(round(hop_sec * sr)))
        total_samples = int(len(waveform))

        if total_samples <= 0:
            padded = np.zeros(window_samples, dtype=np.float32)
            return [
                {
                    "waveform": padded,
                    "start_sample": 0,
                    "end_sample": 0,
                    "source_num_samples": 0,
                    "chunk_num_samples": window_samples,
                    "was_padded": True,
                }
            ]

        if total_samples < window_samples:
            padded = librosa.util.fix_length(waveform, size=window_samples)
            return [
                {
                    "waveform": padded.astype(np.float32),
                    "start_sample": 0,
                    "end_sample": total_samples,
                    "source_num_samples": total_samples,
                    "chunk_num_samples": window_samples,
                    "was_padded": True,
                }
            ]

        starts = list(range(0, total_samples - window_samples + 1, hop_samples))
        last_possible_start = total_samples - window_samples
        if starts[-1] != last_possible_start:
            starts.append(last_possible_start)

        starts = sorted(set(int(s) for s in starts))

        chunks: list[dict[str, Any]] = []
        for start_sample in starts:
            end_sample = start_sample + window_samples
            chunk = waveform[start_sample:end_sample]

            was_padded = len(chunk) < window_samples
            if was_padded:
                chunk = librosa.util.fix_length(chunk, size=window_samples)

            chunks.append(
                {
                    "waveform": np.asarray(chunk, dtype=np.float32),
                    "start_sample": int(start_sample),
                    "end_sample": int(min(end_sample, total_samples)),
                    "source_num_samples": total_samples,
                    "chunk_num_samples": window_samples,
                    "was_padded": bool(was_padded),
                }
            )

        return chunks

    @staticmethod
    def _make_file_id(wav_path: Path) -> str:
        """
        Build a stable file identifier from the source path.

        Why filename stem is used
        -------------------------
        The current dataset appears to be one label per WAV recording, so the
        filename stem is a stable recording-level identifier. This can be
        replaced later if a separate patient-id mapping is introduced.
        """
        return wav_path.stem

    @staticmethod
    def _make_sample_id(wav_path: Path) -> str:
        """
        Build a stable sample identifier from the source path.

        For the current dataset, the sample identifier is kept identical to the
        file identifier.
        """
        return wav_path.stem

    # ------------------------------------------------------------------
    # NPZ persistence
    # ------------------------------------------------------------------

    @staticmethod
    def save_npz(
        path: Path,
        X_or_split: Union[np.ndarray, NovelDatasetSplit],
        y: np.ndarray | None = None,
        metadata: pd.DataFrame | None = None,
    ) -> None:
        """
        Save arrays to compressed NPZ with optional chunk metadata.

        Backward compatibility
        ----------------------
        The old signature `save_npz(path, X, y)` still works. A full
        `NovelDatasetSplit` can now also be passed directly.
        """
        path.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(X_or_split, NovelDatasetSplit):
            split = X_or_split
        else:
            if y is None:
                raise ValueError("y must be provided when X_or_split is a raw ndarray.")
            split = NovelDatasetSplit(
                X=np.asarray(X_or_split, dtype=np.float32),
                y=np.asarray(y, dtype=np.int64),
                metadata=_coerce_metadata_df(metadata, expected_len=len(y)),
            )

        payload: dict[str, Any] = {
            "X": split.X.astype(np.float32),
            "y": split.y.astype(np.int64),
        }

        for col in _METADATA_COLUMNS:
            col_values = split.metadata[col].to_numpy()
            if col_values.dtype == object:
                col_values = col_values.astype(str)
            payload[f"meta__{col}"] = col_values

        np.savez_compressed(path, **payload)

    @staticmethod
    def load_npz(
        path: Path,
        return_split: bool = False,
    ) -> Union[Tuple[np.ndarray, np.ndarray], NovelDatasetSplit]:
        """
        Load arrays from cached NPZ.

        Parameters
        ----------
        path
            NPZ file path.
        return_split
            Return a metadata-aware `NovelDatasetSplit` when True. The old
            `(X, y)` tuple is returned when False.
        """
        with np.load(path, allow_pickle=False) as data:
            X = np.asarray(data["X"], dtype=np.float32)
            y = np.asarray(data["y"], dtype=np.int64)

            meta_cols = sorted(
                [key for key in data.files if key.startswith("meta__")]
            )

            if len(meta_cols) > 0:
                metadata_dict = {
                    key.replace("meta__", "", 1): data[key] for key in meta_cols
                }
                metadata = pd.DataFrame(metadata_dict)
            else:
                metadata = _empty_metadata_df().reindex(range(len(y))).copy()

        split = NovelDatasetSplit(X=X, y=y, metadata=metadata)

        if return_split:
            return split
        return split.X, split.y

    @staticmethod
    def save_metadata_csv(path: Path, split: NovelDatasetSplit) -> None:
        """
        Save chunk metadata to CSV for inspection and downstream aggregation.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        split.metadata.to_csv(path, index=False)

    # ------------------------------------------------------------------
    # Dataset manifest
    # ------------------------------------------------------------------

    @staticmethod
    def save_dataset_manifest(
        manifest_path: Path,
        train_paths: list[Path],
        train_labels: list[int],
        val_paths: list[Path],
        val_labels: list[int],
        test_paths: list[Path],
        test_labels: list[int],
    ) -> None:
        """
        Save a split manifest recording which source files belong to each split.

        Why this is kept
        ----------------
        The manifest remains useful for auditability even after chunk-level
        metadata is added, because it records the source-file split before
        chunking and augmentation.
        """
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        def _entries(
            paths: Sequence[Path],
            labels: Sequence[int],
            split_name: str,
        ) -> list[dict[str, Any]]:
            records: list[dict[str, Any]] = []
            for p, lbl in zip(paths, labels):
                p = Path(p)
                records.append(
                    {
                        "split": split_name,
                        "filepath": str(p),
                        "filename": p.name,
                        "file_id": p.stem,
                        "sample_id": p.stem,
                        "label": int(lbl),
                    }
                )
            return records

        manifest_records: list[dict[str, Any]] = []
        manifest_records.extend(_entries(train_paths, train_labels, "train"))
        manifest_records.extend(_entries(val_paths, val_labels, "val"))
        manifest_records.extend(_entries(test_paths, test_labels, "test"))

        payload = {
            "n_train_files": int(len(train_paths)),
            "n_val_files": int(len(val_paths)),
            "n_test_files": int(len(test_paths)),
            "entries": manifest_records,
        }

        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    # ------------------------------------------------------------------
    # Summary helpers
    # ------------------------------------------------------------------

    @staticmethod
    def summarize_split(split: NovelDatasetSplit) -> dict[str, Any]:
        """
        Build a compact summary for terminal logging or JSON export.
        """
        label_counts = (
            split.metadata["label"].value_counts(dropna=False).sort_index().to_dict()
            if len(split.metadata) > 0
            else pd.Series(split.y).value_counts(dropna=False).sort_index().to_dict()
        )

        return {
            "n_chunks": int(len(split.y)),
            "n_unique_files": int(split.metadata["file_id"].nunique()),
            "n_unique_samples": int(split.metadata["sample_id"].nunique()),
            "label_counts": {str(k): int(v) for k, v in label_counts.items()},
            "x_shape": list(split.X.shape),
        }


def _coerce_metadata_df(
    metadata: pd.DataFrame | None,
    expected_len: int,
) -> pd.DataFrame:
    """
    Normalize optional metadata input into the expected schema.
    """
    if metadata is None:
        return _empty_metadata_df().reindex(range(expected_len)).copy()

    if not isinstance(metadata, pd.DataFrame):
        metadata = pd.DataFrame(metadata)

    for col in _METADATA_COLUMNS:
        if col not in metadata.columns:
            metadata[col] = np.nan

    metadata = metadata[_METADATA_COLUMNS].reset_index(drop=True)

    if len(metadata) != expected_len:
        raise ValueError(
            "metadata must have one row per sample. "
            f"Got len(metadata)={len(metadata)} and expected_len={expected_len}."
        )

    return metadata


# ---------------------------------------------------------------------------
# Dataset discovery helpers
# ---------------------------------------------------------------------------

def infer_label_from_path(wav_path: Path) -> int:
    """
    Infer binary label from folder naming conventions.

    Returns
    -------
    int
        0 for control / healthy, 1 for PD.

    Supported patterns
    ------------------
    Folder names such as:
    - HC, HC_AH, healthy, control
    - PD, PD_AH, parkinson
    """
    text = str(wav_path).replace("\\", "/").lower()

    control_markers = ["hc", "healthy", "control"]
    pd_markers = ["pd", "parkinson"]

    has_control = any(marker in text for marker in control_markers)
    has_pd = any(marker in text for marker in pd_markers)

    if has_control and not has_pd:
        return 0
    if has_pd and not has_control:
        return 1

    raise ValueError(
        f"Could not infer label from path: {wav_path}. "
        "Expected a control marker (HC/healthy/control) or PD marker (PD/parkinson)."
    )


def collect_wavs(data_root: Path) -> tuple[list[Path], list[int]]:
    """
    Recursively collect WAV files and infer labels from their paths.
    """
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"data_root does not exist: {data_root}")

    wav_paths = sorted(data_root.rglob("*.wav"))
    if len(wav_paths) == 0:
        raise FileNotFoundError(f"No WAV files were found under: {data_root}")

    labels = [infer_label_from_path(p) for p in wav_paths]
    return wav_paths, labels


def print_split_stats(name: str, labels: Sequence[int]) -> None:
    """
    Print split size and class counts for terminal inspection.
    """
    y = np.asarray(labels, dtype=np.int64)
    n_total = int(len(y))
    n_control = int(np.sum(y == 0))
    n_pd = int(np.sum(y == 1))

    print(
        f"  [{name}] n={n_total} | Control={n_control} | PD={n_pd}"
    )