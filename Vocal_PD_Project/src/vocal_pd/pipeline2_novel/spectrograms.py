# src/vocal_pd/pipeline2_novel/spectrograms.py
# ---------------------------------------------------------------------------
# Spectrogram generation for Pipeline 2 (Novel / Deep Learning).
#
# Converts raw WAV audio into log-mel spectrograms suitable for direct input
# to CNN and CNN+RNN models. Preprocessing pipeline:
#
#   1. Load WAV at native 8 kHz (Dataset 1 telephone recordings)
#   2. Normalize amplitude to [-1, 1]
#   3. Fix length to exactly `duration_sec` seconds (pad/truncate)
#   4. Spectral-gating noise reduction
#   --- waveform augmentation happens here (external) ---
#   5. Compute mel spectrogram → log-mel (dB scale)
#   6. Min-max normalize to [0, 1]
#
# The pipeline is split into two phases to support waveform augmentation:
#   Phase A: load_and_prepare_waveform() → clean 1D waveform
#   Phase B: waveform_to_logmel() → normalized (time_frames, n_mels) array
#   Convenience: wav_to_logmel() → runs both phases (no augmentation)
#
# Output shape: (n_time_frames, n_mels) — fed as (n_time_frames, n_mels, 1)
# to the deep learning models.
#
# Default parameters (n_fft=1024, hop_length=615, n_mels=128, sr=8000,
# duration=3.0s) produce shape (40, 128), suitable for CNN+RNN architectures.
#
# Reference: Quamar et al. (2025) — Bioengineering 12(10):1052
# ---------------------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

import numpy as np
import librosa


@dataclass
class SpectrogramMaker:
    """
    Converts WAV files to log-mel spectrograms with optional noise reduction.

    Parameters
    ----------
    sr : int
        Target sampling rate. Default 8000 Hz.
    duration_sec : float
        Fixed audio duration in seconds. Default 3.0 s.
    n_mels : int
        Number of mel filter banks. Default 128.
    n_fft : int
        FFT window size in samples. Default 1024 (~128 ms at 8 kHz).
    hop_length : int
        Hop size in samples. Default 615 produces exactly 40 time frames
        for a 3-second clip at 8 kHz.
    noise_reduction : bool
        Apply spectral-gating noise reduction before mel computation.
        Enabled by default for telephone-quality recordings.
    noise_frames : int
        Number of initial frames used to estimate noise floor. Default 10.
    noise_threshold_k : float
        Multiplier for noise threshold. Default 1.5.
    noise_attenuation : float
        Gain applied to below-threshold frequency bins. Default 0.1.
    """

    sr: int = 8000
    duration_sec: float = 3.0
    n_mels: int = 128
    n_fft: int = 1024
    hop_length: int = 615
    noise_reduction: bool = True
    noise_frames: int = 10
    noise_threshold_k: float = 1.5
    noise_attenuation: float = 0.1

    # Computed after __init__
    _target_len: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._target_len = int(self.sr * self.duration_sec)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_input_shape(self) -> Tuple[int, int, int]:
        """
        Returns the expected model input shape (time_frames, n_mels, 1).
        """
        n_time_frames = self._compute_n_time_frames()
        return (n_time_frames, self.n_mels, 1)

    def wav_to_logmel(self, wav_path: Path) -> np.ndarray:
        """
        Full preprocessing pipeline: WAV → log-mel spectrogram.

        Convenience method that runs both phases without augmentation.
        For the augmentation pipeline, use load_and_prepare_waveform()
        followed by waveform_to_logmel() with augmentation in between.

        Returns
        -------
        np.ndarray
            Log-mel spectrogram of shape (n_time_frames, n_mels), float32,
            normalized to [0, 1].
        """
        waveform = self.load_and_prepare_waveform(wav_path)
        return self.waveform_to_logmel(waveform)

    def load_and_prepare_waveform(self, wav_path: Path) -> np.ndarray:
        """
        Phase A: Load and preprocess a WAV file into a clean waveform.

        Steps:
            1. Load and resample to target SR
            2. Normalize amplitude to [-1, 1]
            3. Pad or truncate to fixed duration
            4. (Optional) Spectral-gating noise reduction

        The returned waveform is ready for either:
          - Direct spectrogram conversion via waveform_to_logmel()
          - Waveform augmentation (noise, pitch, stretch) followed by
            waveform_to_logmel()

        Parameters
        ----------
        wav_path : Path
            Path to the .wav file.

        Returns
        -------
        np.ndarray
            Clean waveform, 1D float32 array in [-1, 1], exactly
            `_target_len` samples long.
        """
        # Step 1: Load audio at target sample rate (mono)
        y, _ = librosa.load(str(wav_path), sr=self.sr, mono=True)

        # Step 2: Normalize amplitude to [-1, 1]
        y = self._normalize_amplitude(y)

        # Step 3: Fix length to exactly duration_sec seconds
        y = self._fix_length(y)

        # Step 4: Noise reduction via spectral gating
        if self.noise_reduction:
            y = self._spectral_gate(y)

        return y

    def waveform_to_logmel(self, waveform: np.ndarray) -> np.ndarray:
        """
        Phase B: Convert a (possibly augmented) waveform to log-mel spectrogram.

        Augmentation pipeline usage:
            1. spec.load_and_prepare_waveform(path) → clean waveform
            2. wav_aug.apply(waveform) → augmented waveform
            3. spec.waveform_to_logmel(augmented) → log-mel  (this method)

        For augmented waveforms, the length may have changed due to time
        stretching. This method re-pads/truncates to the target length
        before computing the spectrogram to ensure consistent output shape.

        Parameters
        ----------
        waveform : np.ndarray
            1D float32 audio array. May be any length (re-fixed internally).

        Returns
        -------
        np.ndarray
            Log-mel spectrogram of shape (n_time_frames, n_mels), float32,
            normalized to [0, 1].
        """
        # Re-fix length in case augmentation (time stretch) changed it
        y = self._fix_length(waveform)

        # Re-normalize in case augmentation changed amplitude range
        y = self._normalize_amplitude(y)

        return self._waveform_to_logmel(y)

    def wav_to_display_image(self, wav_path: Path) -> np.ndarray:
        """
        Generate a displayable RGB image of the log-mel spectrogram.
        Used for Grad-CAM overlay visualization.
        """
        log_mel = self.wav_to_logmel(wav_path)
        return self.logmel_to_display_image(log_mel)

    @staticmethod
    def logmel_to_display_image(log_mel: np.ndarray) -> np.ndarray:
        """
        Convert a log-mel spectrogram array to a displayable RGB image.
        Applies min-max normalization and magma colormap.
        """
        import matplotlib.cm as cm

        x = log_mel.copy()
        x_min, x_max = x.min(), x.max()
        x = (x - x_min) / (x_max - x_min + 1e-9)

        colormap = cm.get_cmap("magma")
        rgb = colormap(x)[:, :, :3]
        rgb = (rgb * 255).astype(np.uint8)
        return rgb

    # ------------------------------------------------------------------
    # Internal: waveform → log-mel conversion
    # ------------------------------------------------------------------

    def _waveform_to_logmel(self, y: np.ndarray) -> np.ndarray:
        """
        Internal: convert a fixed-length waveform to normalized log-mel.
        Shared by both wav_to_logmel() and waveform_to_logmel().
        """
        # Mel spectrogram → log-dB scale
        S = librosa.feature.melspectrogram(
            y=y,
            sr=self.sr,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
        log_S = librosa.power_to_db(S, ref=np.max)

        # Min-max normalize to [0, 1]
        # librosa.power_to_db outputs values in roughly [-80, 0] dB.
        # Raw negative dB values cause ReLU activations to output zeros.
        # Normalizing to [0, 1] ensures neural-network-friendly range.
        s_min = log_S.min()
        s_max = log_S.max()
        log_S = (log_S - s_min) / (s_max - s_min + 1e-9)

        # Transpose: (n_mels, n_frames) → (n_frames, n_mels)
        # Aligns time on axis 0 for sequential models (LSTM/GRU).
        log_S = log_S.T

        return log_S.astype(np.float32)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_amplitude(y: np.ndarray) -> np.ndarray:
        """Normalize waveform amplitude to [-1, 1]."""
        peak = np.max(np.abs(y))
        if peak > 0:
            y = y / peak
        return y.astype(np.float32)

    def _fix_length(self, y: np.ndarray) -> np.ndarray:
        """Pad (zero) or truncate waveform to exactly `_target_len` samples."""
        if len(y) < self._target_len:
            y = np.pad(y, (0, self._target_len - len(y)))
        else:
            y = y[: self._target_len]
        return y.astype(np.float32)

    def _spectral_gate(self, y: np.ndarray) -> np.ndarray:
        """
        Spectral-gating noise reduction.

        Standard spectral gating adapted for speech preprocessing:
        estimate noise from initial silent frames, threshold per-frequency
        bin, attenuate below-threshold bins while preserving speech.
        """
        stft_matrix = librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length)
        magnitude = np.abs(stft_matrix)
        phase = np.angle(stft_matrix)

        n_frames_available = magnitude.shape[1]
        n_noise = min(self.noise_frames, n_frames_available)

        if n_noise < 1:
            return y

        noise_power = np.mean(magnitude[:, :n_noise] ** 2, axis=1)
        threshold = self.noise_threshold_k * noise_power

        gain = np.where(
            magnitude ** 2 > threshold[:, np.newaxis],
            1.0,
            self.noise_attenuation,
        )

        denoised_stft = gain * magnitude * np.exp(1j * phase)

        y_denoised = librosa.istft(
            denoised_stft,
            hop_length=self.hop_length,
            length=len(y),
        )

        peak = np.max(np.abs(y_denoised))
        if peak > 0:
            y_denoised = y_denoised / peak

        return y_denoised.astype(np.float32)

    def _compute_n_time_frames(self) -> int:
        """Compute expected number of time frames from configured parameters."""
        return 1 + self._target_len // self.hop_length