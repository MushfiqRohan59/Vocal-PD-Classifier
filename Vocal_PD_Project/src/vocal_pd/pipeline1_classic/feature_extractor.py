from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import parselmouth


@dataclass
class AudioFeatureExtractor:
    """
    Extract non-MFCC acoustic features from a WAV recording.

    This extractor is tuned for sustained-vowel analysis and keeps the classical
    Pipeline 1 feature family intact while improving the acoustic front-end in
    three ways:

    1. It can analyze a fixed central voiced segment instead of the full file.
    2. It can use sex-aware pitch bounds when sex metadata is available.
    3. It prefers Praat cross-correlation pitch analysis for voice features.
    """
    target_sr: int
    f0_min: int
    f0_max: int

    # Segment handling
    segment_mode: str = "central_voiced"   # allowed: "full", "central_voiced"
    segment_duration_sec: float = 1.5
    silence_top_db: float = 25.0

    # Optional sex-aware pitch bounds
    male_f0_min: int = 75
    male_f0_max: int = 300
    female_f0_min: int = 100
    female_f0_max: int = 500

    def _safe_praat_float(self, call_obj, command: str, *args) -> float:
        """
        Safely call a Praat/Parselmouth command and return float or NaN.
        """
        try:
            value = parselmouth.praat.call(call_obj, command, *args)
            return float(value)
        except Exception:
            return float("nan")

    def _normalize_sex(self, sex: str | None) -> str | None:
        """
        Normalize sex metadata into a compact representation.

        Supported outputs:
        - "M"
        - "F"
        - None
        """
        if sex is None:
            return None

        value = str(sex).strip().upper()
        if value in {"M", "MALE"}:
            return "M"
        if value in {"F", "FEMALE"}:
            return "F"
        return None

    def _resolve_pitch_bounds(self, sex: str | None) -> tuple[int, int]:
        """
        Resolve pitch bounds for one recording.

        A sex-aware pitch range is useful for mixed-sex sustained-vowel datasets
        because it reduces octave errors for lower-pitched voices while still
        preserving adequate headroom for higher-pitched voices.

        When sex metadata is unavailable, the instance-level default bounds are
        used.
        """
        normalized = self._normalize_sex(sex)

        if normalized == "M":
            return self.male_f0_min, self.male_f0_max
        if normalized == "F":
            return self.female_f0_min, self.female_f0_max

        return self.f0_min, self.f0_max

    def _select_analysis_segment(self, y: np.ndarray, sr: int) -> np.ndarray:
        """
        Select the waveform segment used for feature extraction.

        Modes:
        - "full":
            use the complete waveform
        - "central_voiced":
            trim leading/trailing low-energy regions, then keep a fixed-length
            segment from the center of the trimmed vowel

        A central voiced segment is preferred for sustained-vowel analysis
        because onset and offset regions often contain unstable phonation or
        silence that can distort perturbation features.
        """
        y = np.asarray(y, dtype=float)
        if y.size == 0:
            return y

        if self.segment_mode == "full":
            return y

        if self.segment_mode != "central_voiced":
            raise ValueError(
                f"Unsupported segment_mode='{self.segment_mode}'. "
                f"Allowed values: 'full', 'central_voiced'"
            )

        trimmed, _ = librosa.effects.trim(y, top_db=self.silence_top_db)

        if trimmed.size == 0:
            trimmed = y

        target_len = int(round(float(self.segment_duration_sec) * sr))
        if target_len <= 0:
            return trimmed

        if trimmed.size <= target_len:
            return trimmed

        center = trimmed.size // 2
        start = max(0, center - (target_len // 2))
        end = start + target_len

        if end > trimmed.size:
            end = trimmed.size
            start = end - target_len

        return trimmed[start:end]

    def _build_pitch_object(self, sound: parselmouth.Sound, f0_min: int, f0_max: int):
        """
        Build the Praat pitch object.

        Cross-correlation pitch analysis is preferred for voice analysis because
        it is more consistent with perturbation-style feature extraction.
        A fallback to the standard pitch path is kept for compatibility.
        """
        try:
            return sound.to_pitch_cc(pitch_floor=f0_min, pitch_ceiling=f0_max)
        except Exception:
            return sound.to_pitch(pitch_floor=f0_min, pitch_ceiling=f0_max)

    def _build_point_process(
        self,
        sound: parselmouth.Sound,
        pitch,
        f0_min: int,
        f0_max: int,
    ):
        """
        Build the point process used for jitter and shimmer extraction.

        The preferred path uses the already-computed pitch object so the pitch
        and point-process stages stay aligned. A fallback is kept for broader
        Praat/Parselmouth compatibility.
        """
        try:
            return parselmouth.praat.call([sound, pitch], "To PointProcess (cc)")
        except Exception:
            return parselmouth.praat.call(
                sound,
                "To PointProcess (periodic, cc)",
                f0_min,
                f0_max,
            )

    def _compute_jitter_family(self, point_process) -> dict:
        """
        Compute jitter-related features from the Praat point process.
        """
        period_floor = 0.0001
        period_ceiling = 0.02
        max_period_factor = 1.3

        jitter_abs = self._safe_praat_float(
            point_process,
            "Get jitter (local, absolute)",
            0, 0, period_floor, period_ceiling, max_period_factor,
        )

        mdvp_rap = self._safe_praat_float(
            point_process,
            "Get jitter (rap)",
            0, 0, period_floor, period_ceiling, max_period_factor,
        )

        mdvp_rpq = self._safe_praat_float(
            point_process,
            "Get jitter (ppq5)",
            0, 0, period_floor, period_ceiling, max_period_factor,
        )

        return {
            "jitter_abs": jitter_abs,
            "mdvp_rap": mdvp_rap,
            "mdvp_rpq": mdvp_rpq,
        }

    def _compute_shimmer_family(self, sound, point_process) -> dict:
        """
        Compute shimmer-related features from the sound and point process.
        """
        period_floor = 0.0001
        period_ceiling = 0.02
        max_period_factor = 1.3
        max_amplitude_factor = 1.6

        mdvp_apq = self._safe_praat_float(
            [sound, point_process],
            "Get shimmer (apq11)",
            0, 0, period_floor, period_ceiling, max_period_factor, max_amplitude_factor,
        )

        return {
            "mdvp_apq": mdvp_apq,
        }

    def _compute_gne(self, sound) -> float:
        """
        Compute Glottal-to-Noise Excitation when supported by the installed Praat
        version. Return NaN when unavailable.
        """
        try:
            gne_obj = parselmouth.praat.call(
                sound,
                "To Harmonicity (gne)",
                500,
                4500,
                1000,
                80,
            )
            gne_val = parselmouth.praat.call(gne_obj, "Get mean", 0, 0)
            return float(gne_val)
        except Exception:
            return float("nan")

    def _compute_dfa(self, y: np.ndarray) -> float:
        """
        Compute a practical DFA scaling exponent from the waveform.
        """
        try:
            x = np.asarray(y, dtype=float)
            x = x[np.isfinite(x)]
            if x.size < 32:
                return float("nan")

            x = x - np.mean(x)
            y_int = np.cumsum(x)

            n = y_int.size
            min_scale = 4
            max_scale = max(min(n // 4, 512), min_scale + 1)
            if max_scale <= min_scale:
                return float("nan")

            scales = np.unique(
                np.logspace(np.log10(min_scale), np.log10(max_scale), num=8).astype(int)
            )
            scales = scales[scales >= min_scale]

            flucts = []
            valid_scales = []

            for s in scales:
                n_segments = n // s
                if n_segments < 2:
                    continue

                y_cut = y_int[: n_segments * s]
                segments = y_cut.reshape(n_segments, s)

                t = np.arange(s, dtype=float)
                rms_list = []

                for seg in segments:
                    coeffs = np.polyfit(t, seg, 1)
                    trend = coeffs[0] * t + coeffs[1]
                    resid = seg - trend
                    rms = np.sqrt(np.mean(resid ** 2))
                    if np.isfinite(rms) and rms > 0:
                        rms_list.append(rms)

                if len(rms_list) == 0:
                    continue

                F_s = float(np.sqrt(np.mean(np.square(rms_list))))
                if np.isfinite(F_s) and F_s > 0:
                    valid_scales.append(s)
                    flucts.append(F_s)

            if len(valid_scales) < 2:
                return float("nan")

            log_s = np.log10(np.asarray(valid_scales, dtype=float))
            log_f = np.log10(np.asarray(flucts, dtype=float))

            slope, _ = np.polyfit(log_s, log_f, 1)
            return float(slope)

        except Exception:
            return float("nan")

    def _compute_ppe(self, f0_hz: np.ndarray, n_bins: int = 20) -> float:
        """
        Compute a practical pitch entropy feature from the voiced F0 contour.
        """
        try:
            f0 = np.asarray(f0_hz, dtype=float)
            f0 = f0[np.isfinite(f0)]
            f0 = f0[f0 > 0]

            if f0.size < 8:
                return float("nan")

            log_f0 = np.log(f0)
            log_f0_centered = log_f0 - np.mean(log_f0)

            if np.nanstd(log_f0_centered) < 1e-12:
                return 0.0

            hist, _ = np.histogram(log_f0_centered, bins=n_bins, density=False)
            total = hist.sum()
            if total <= 0:
                return float("nan")

            p = hist.astype(float) / float(total)
            p = p[p > 0]
            if p.size == 0:
                return float("nan")

            entropy = -np.sum(p * np.log2(p))
            max_entropy = np.log2(n_bins) if n_bins > 1 else 1.0
            ppe = float(entropy / max_entropy) if max_entropy > 0 else float("nan")
            return ppe

        except Exception:
            return float("nan")

    def _compute_pitch_spreads(self, f0_hz: np.ndarray) -> dict:
        """
        Compute pitch spread features from the voiced F0 contour.
        """
        try:
            f0 = np.asarray(f0_hz, dtype=float)
            f0 = f0[np.isfinite(f0)]
            f0 = f0[f0 > 0]

            if f0.size < 8:
                return {
                    "spread1": float("nan"),
                    "spread2": float("nan"),
                }

            log_f0 = np.log(f0)
            log_f0_centered = log_f0 - np.mean(log_f0)

            spread1 = float(np.std(log_f0_centered, ddof=0))
            q1 = float(np.percentile(log_f0_centered, 25))
            q3 = float(np.percentile(log_f0_centered, 75))
            spread2 = float(q3 - q1)

            if not np.isfinite(spread1):
                spread1 = float("nan")
            if not np.isfinite(spread2):
                spread2 = float("nan")

            return {
                "spread1": spread1,
                "spread2": spread2,
            }

        except Exception:
            return {
                "spread1": float("nan"),
                "spread2": float("nan"),
            }

    def _compute_pitch_variability(self, f0_hz: np.ndarray) -> dict:
        """
        Compute simple descriptive variability statistics from the voiced F0
        contour.

        These are inexpensive additions that increase temporal summary
        information without introducing a new feature family.
        """
        try:
            f0 = np.asarray(f0_hz, dtype=float)
            f0 = f0[np.isfinite(f0)]
            f0 = f0[f0 > 0]

            if f0.size < 8:
                return {
                    "f0_std": float("nan"),
                    "f0_median": float("nan"),
                    "f0_iqr": float("nan"),
                }

            f0_std = float(np.std(f0, ddof=0))
            f0_median = float(np.median(f0))
            f0_iqr = float(np.percentile(f0, 75) - np.percentile(f0, 25))

            return {
                "f0_std": f0_std,
                "f0_median": f0_median,
                "f0_iqr": f0_iqr,
            }

        except Exception:
            return {
                "f0_std": float("nan"),
                "f0_median": float("nan"),
                "f0_iqr": float("nan"),
            }

    def _compute_rpde(self, f0_hz: np.ndarray, max_lag: int = 30, n_bins: int = 20) -> float:
        """
        Compute a practical RPDE-style feature from the voiced F0 contour.
        """
        try:
            f0 = np.asarray(f0_hz, dtype=float)
            f0 = f0[np.isfinite(f0)]
            f0 = f0[f0 > 0]

            if f0.size < 16:
                return float("nan")

            x = np.log(f0)
            x = x - np.mean(x)

            sd = float(np.std(x))
            if not np.isfinite(sd):
                return float("nan")
            if sd < 1e-12:
                return 0.0

            x = x / sd
            n = x.size

            max_lag_eff = int(min(max_lag, max(2, n // 3)))
            if max_lag_eff < 2:
                return float("nan")

            tol = 0.25
            lag_counts = []
            candidate_lags = range(1, max_lag_eff + 1)

            for lag in candidate_lags:
                diffs = np.abs(x[lag:] - x[:-lag])
                if diffs.size == 0:
                    lag_counts.append(0)
                    continue

                cnt = int(np.sum(diffs <= tol))
                lag_counts.append(cnt)

            lag_counts = np.asarray(lag_counts, dtype=float)

            if np.all(lag_counts <= 0):
                return float("nan")

            if lag_counts.size > n_bins:
                edges = np.linspace(0, lag_counts.size, n_bins + 1, dtype=int)
                binned = []
                for i in range(n_bins):
                    a, b = edges[i], edges[i + 1]
                    if b <= a:
                        continue
                    binned.append(np.sum(lag_counts[a:b]))
                hist = np.asarray(binned, dtype=float)
            else:
                hist = lag_counts.copy()

            total = float(np.sum(hist))
            if total <= 0:
                return float("nan")

            p = hist / total
            p = p[p > 0]
            if p.size == 0:
                return float("nan")

            entropy = -np.sum(p * np.log2(p))
            max_entropy = np.log2(len(hist)) if len(hist) > 1 else 1.0

            rpde = float(entropy / max_entropy) if max_entropy > 0 else float("nan")
            return rpde

        except Exception:
            return float("nan")

    def _compute_d2(self, f0_hz: np.ndarray, max_points: int = 150) -> float:
        """
        Compute a practical D2-style feature from the voiced F0 contour.
        """
        try:
            f0 = np.asarray(f0_hz, dtype=float)
            f0 = f0[np.isfinite(f0)]
            f0 = f0[f0 > 0]

            if f0.size < 20:
                return float("nan")

            x = np.log(f0)
            x = x - np.mean(x)
            sd = float(np.std(x))
            if not np.isfinite(sd) or sd < 1e-12:
                return 0.0
            x = x / sd

            if x.size > max_points:
                idx = np.linspace(0, x.size - 1, max_points).astype(int)
                x = x[idx]

            n = x.size
            if n < 20:
                return float("nan")

            dists = []
            for i in range(n - 1):
                di = np.abs(x[i + 1:] - x[i])
                dists.append(di)

            d = np.concatenate(dists)
            d = d[np.isfinite(d)]
            d = d[d > 0]

            if d.size < 50:
                return float("nan")

            r_min = np.percentile(d, 10)
            r_max = np.percentile(d, 60)
            if not (np.isfinite(r_min) and np.isfinite(r_max)) or r_max <= r_min:
                return float("nan")

            rs = np.logspace(np.log10(r_min), np.log10(r_max), num=8)
            C = np.array([(d < r).mean() for r in rs], dtype=float)

            mask = (C > 0) & np.isfinite(C)
            if mask.sum() < 2:
                return float("nan")

            log_r = np.log(rs[mask])
            log_C = np.log(C[mask])

            slope, _ = np.polyfit(log_r, log_C, 1)
            return float(slope)

        except Exception:
            return float("nan")

    def extract(self, wav_path: Path, sex: str | None = None) -> dict:
        """
        Extract the full handcrafted feature bundle for one WAV file.

        Parameters
        ----------
        wav_path:
            Path to the waveform file.

        sex:
            Optional sex metadata used only to select pitch-analysis bounds.
            This does not force sex to become a model feature.
        """
        y, sr = librosa.load(str(wav_path), sr=self.target_sr, mono=True)
        y_seg = self._select_analysis_segment(y=y, sr=sr)

        if y_seg.size == 0:
            y_seg = y

        f0_min, f0_max = self._resolve_pitch_bounds(sex=sex)
        sound = parselmouth.Sound(y_seg, sampling_frequency=sr)

        pitch = self._build_pitch_object(sound=sound, f0_min=f0_min, f0_max=f0_max)
        f0 = np.asarray(pitch.selected_array["frequency"], dtype=float)
        f0 = f0[np.isfinite(f0)]
        f0 = f0[f0 > 0]

        f0_mean = float(np.mean(f0)) if f0.size else 0.0
        flo_hz = float(np.min(f0)) if f0.size else 0.0
        fhi_hz = float(np.max(f0)) if f0.size else 0.0

        pitch_variability = self._compute_pitch_variability(f0)
        ppe = self._compute_ppe(f0)
        spreads = self._compute_pitch_spreads(f0)
        rpde = self._compute_rpde(f0)
        d2 = self._compute_d2(f0)

        pp = self._build_point_process(
            sound=sound,
            pitch=pitch,
            f0_min=f0_min,
            f0_max=f0_max,
        )

        jitter_local = self._safe_praat_float(
            pp,
            "Get jitter (local)",
            0, 0, 0.0001, 0.02, 1.3,
        )
        shimmer_local = self._safe_praat_float(
            [sound, pp],
            "Get shimmer (local)",
            0, 0, 0.0001, 0.02, 1.3, 1.6,
        )

        jitter_family = self._compute_jitter_family(pp)
        shimmer_family = self._compute_shimmer_family(sound, pp)

        harmonicity = parselmouth.praat.call(
            sound,
            "To Harmonicity (cc)",
            0.01,
            f0_min,
            0.1,
            1.0,
        )
        hnr = self._safe_praat_float(harmonicity, "Get mean", 0, 0)

        gne = self._compute_gne(sound)

        rms_mean = float(librosa.feature.rms(y=y_seg).mean()) if y_seg.size else float("nan")
        zcr_mean = float(librosa.feature.zero_crossing_rate(y_seg).mean()) if y_seg.size else float("nan")

        dfa = self._compute_dfa(y_seg)

        voiced_duration_sec = float(len(y_seg) / sr) if sr > 0 else float("nan")
        voiced_ratio = float(len(y_seg) / len(y)) if len(y) > 0 else float("nan")

        return {
            "jitter_local": jitter_local,
            "shimmer_local": shimmer_local,
            "hnr": hnr,
            "f0_mean": f0_mean,
            "f0_std": pitch_variability["f0_std"],
            "f0_median": pitch_variability["f0_median"],
            "f0_iqr": pitch_variability["f0_iqr"],
            "rms_mean": rms_mean,
            "zcr_mean": zcr_mean,
            "flo_hz": flo_hz,
            "fhi_hz": fhi_hz,
            "jitter_abs": jitter_family["jitter_abs"],
            "mdvp_rap": jitter_family["mdvp_rap"],
            "mdvp_rpq": jitter_family["mdvp_rpq"],
            "gne": gne,
            "dfa": dfa,
            "ppe": ppe,
            "spread1": spreads["spread1"],
            "spread2": spreads["spread2"],
            "rpde": rpde,
            "d2": d2,
            "mdvp_apq": shimmer_family["mdvp_apq"],
            "voiced_duration_sec": voiced_duration_sec,
            "voiced_ratio": voiced_ratio,
        }