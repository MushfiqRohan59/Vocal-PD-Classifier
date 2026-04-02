# src/vocal_pd/pipeline2_novel/augmentations.py
# ---------------------------------------------------------------------------
# Augmentation for Pipeline 2 (Novel / Deep Learning).
#
# Two augmentation stages, applied at different points in the pipeline:
#
#   1. WaveformAugmenter — applied to raw audio BEFORE spectrogram conversion
#      - Additive Gaussian noise (simulates recording variation)
#      - Pitch shifting (simulates vocal frequency variation)
#      - Time stretching (simulates speaking rate variation)
#      These create genuinely new training samples by altering the audio
#      signal itself, which is critical for small datasets (81 samples).
#
#   2. Augmenter (SpecAugment) — applied to spectrograms AFTER conversion
#      - Time masking (zero out contiguous time-frame bands)
#      - Frequency masking (zero out contiguous mel-frequency bands)
#      SpecAugment provides additional regularization during training.
#
# Both augmenters have a master `enabled` toggle (default: True for
# WaveformAugmenter, False for SpecAugment). When disabled, apply()
# returns the input unchanged.
#
# Reference for waveform augmentation approach:
#   Quamar et al. (2025) Sections 4.12.1 and 4.12.3 describe using
#   "background noise, pitch shifting, and time stretching" to prevent
#   overfitting in CNN+BiLSTM and CNN+GRU architectures.
# ---------------------------------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import librosa


# ===========================================================================
# WAVEFORM AUGMENTER — applied to raw audio before spectrogram conversion
# ===========================================================================

@dataclass
class WaveformAugmenter:
    """
    Waveform-level augmentation applied to raw audio signals.

    Each augmentation is applied independently with its own probability.
    Multiple augmentations can stack on the same sample.

    Parameters
    ----------
    enabled : bool
        Master toggle. When False, apply() returns input unchanged.
        Default True — waveform augmentation is critical for small datasets.
    sr : int
        Sample rate of the audio. Needed for pitch shifting. Default 8000.

    p_noise : float
        Probability of adding Gaussian noise. Default 0.5.
    noise_std_min : float
        Minimum standard deviation of noise. Default 0.002.
    noise_std_max : float
        Maximum standard deviation of noise. Default 0.015.
        Range chosen to add subtle variation without overwhelming speech.

    p_pitch : float
        Probability of pitch shifting. Default 0.5.
    pitch_steps_min : float
        Minimum pitch shift in semitones. Default -2.0.
    pitch_steps_max : float
        Maximum pitch shift in semitones. Default 2.0.
        ±2 semitones covers natural vocal variation without distortion.

    p_stretch : float
        Probability of time stretching. Default 0.5.
    stretch_rate_min : float
        Minimum stretch rate. Default 0.85 (slower).
    stretch_rate_max : float
        Maximum stretch rate. Default 1.15 (faster).
        ±15% covers natural speaking rate variation.
    """

    enabled: bool = True
    sr: int = 8000

    # Additive Gaussian noise
    p_noise: float = 0.5
    noise_std_min: float = 0.002
    noise_std_max: float = 0.015

    # Pitch shifting (semitones)
    p_pitch: float = 0.5
    pitch_steps_min: float = -2.0
    pitch_steps_max: float = 2.0

    # Time stretching (rate factor)
    p_stretch: float = 0.5
    stretch_rate_min: float = 0.85
    stretch_rate_max: float = 1.15

    def apply(
        self,
        waveform: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Apply waveform augmentations to a single audio signal.

        Each augmentation is applied independently with its own probability.
        The order is: time stretch → pitch shift → noise addition.
        Time stretch is applied first because it changes signal length
        (re-fixed downstream by SpectrogramMaker.waveform_to_logmel).

        Parameters
        ----------
        waveform : np.ndarray
            1D float32 audio array, typically in [-1, 1].
        rng : np.random.Generator
            Numpy random generator for reproducibility.

        Returns
        -------
        np.ndarray
            Augmented (or unchanged) waveform, 1D float32.
        """
        if not self.enabled:
            return waveform

        y = waveform.copy()

        # 1. Time stretching — changes signal length
        #    Applied first; downstream waveform_to_logmel() re-fixes length
        if rng.random() < self.p_stretch:
            rate = rng.uniform(self.stretch_rate_min, self.stretch_rate_max)
            y = librosa.effects.time_stretch(y, rate=rate)

        # 2. Pitch shifting — changes frequency content
        if rng.random() < self.p_pitch:
            n_steps = rng.uniform(self.pitch_steps_min, self.pitch_steps_max)
            y = librosa.effects.pitch_shift(y, sr=self.sr, n_steps=n_steps)

        # 3. Additive Gaussian noise — simulates recording variation
        if rng.random() < self.p_noise:
            std = rng.uniform(self.noise_std_min, self.noise_std_max)
            noise = rng.normal(0.0, std, size=y.shape).astype(np.float32)
            y = y + noise

        return y.astype(np.float32)


# ===========================================================================
# SPECAUGMENT — applied to spectrograms after conversion
# ===========================================================================

@dataclass
class Augmenter:
    """
    SpecAugment-style augmentation on native log-mel spectrograms.

    Operates on arrays of shape (time_frames, n_mels) — axis 0 is time,
    axis 1 is frequency. All masking uses zero-fill.

    Parameters
    ----------
    enabled : bool
        Master toggle. When False, apply() returns input unchanged.
        Default False — SpecAugment is supplementary to waveform augmentation.
    p_mask : float
        Probability of applying any masking on a given sample. Default 0.5.
    n_time_masks : int
        Number of independent time masks per sample. Default 1.
    time_mask_max : int
        Maximum width (in time frames) of each time mask. Default 8.
    n_freq_masks : int
        Number of independent frequency masks per sample. Default 1.
    freq_mask_max : int
        Maximum height (in mel bins) of each frequency mask. Default 10.
    """

    enabled: bool = False
    p_mask: float = 0.5
    n_time_masks: int = 1
    time_mask_max: int = 8
    n_freq_masks: int = 1
    freq_mask_max: int = 10

    def apply(
        self,
        spectrogram: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Apply SpecAugment masking to a single log-mel spectrogram.

        Parameters
        ----------
        spectrogram : np.ndarray
            Log-mel spectrogram of shape (time_frames, n_mels), float32.
        rng : np.random.Generator
            Numpy random generator for reproducibility.

        Returns
        -------
        np.ndarray
            Augmented (or unchanged) spectrogram, same shape, float32.
        """
        if not self.enabled:
            return spectrogram

        if rng.random() >= self.p_mask:
            return spectrogram

        out = spectrogram.copy().astype(np.float32)

        for _ in range(self.n_time_masks):
            self._apply_time_mask(out, rng)

        for _ in range(self.n_freq_masks):
            self._apply_freq_mask(out, rng)

        return out

    def _apply_time_mask(self, spec: np.ndarray, rng: np.random.Generator) -> None:
        """Zero out a random contiguous band of time frames."""
        n_time, _ = spec.shape
        if self.time_mask_max <= 0 or n_time <= 1:
            return
        t = int(rng.integers(1, self.time_mask_max + 1))
        t = min(t, n_time)
        t0 = int(rng.integers(0, max(1, n_time - t + 1)))
        spec[t0 : t0 + t, :] = 0.0

    def _apply_freq_mask(self, spec: np.ndarray, rng: np.random.Generator) -> None:
        """Zero out a random contiguous band of frequency bins."""
        _, n_mels = spec.shape
        if self.freq_mask_max <= 0 or n_mels <= 1:
            return
        f = int(rng.integers(1, self.freq_mask_max + 1))
        f = min(f, n_mels)
        f0 = int(rng.integers(0, max(1, n_mels - f + 1)))
        spec[:, f0 : f0 + f] = 0.0