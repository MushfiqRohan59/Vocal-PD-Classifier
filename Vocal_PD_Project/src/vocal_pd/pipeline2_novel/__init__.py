# src/vocal_pd/pipeline2_novel/__init__.py
# ---------------------------------------------------------------------------
# Pipeline 2 (Novel / Deep Learning) — public API exports.
#
# This module provides spectrogram-based deep learning models for
# binary PD classification from voice recordings. Implements the
# methodology from Quamar et al. (2025) — Bioengineering 12(10):1052.
#
# Primary components:
#   SpectrogramMaker   — WAV → log-mel spectrogram (with noise reduction)
#   WaveformAugmenter  — Audio-domain augmentation (noise, pitch, time stretch)
#   SpectrogramAugmenter — Optional SpecAugment masking (disabled by default)
#   NovelDatasetBuilder — Orchestrates preprocessing into model-ready arrays
#   NovelModelFactory  — Builds CNN+BiLSTM, CNN+GRU, Simple CNN models
#   NovelTrainer       — Training loop with checkpointing + early stopping
#   NovelEvaluator     — 3-threshold evaluation with plots + Grad-CAM
#
# Data helpers (used by the run script):
#   collect_wavs         — Discover WAV files and infer labels
#   infer_label_from_path — PD/Control label from folder structure
#   print_split_stats    — Terminal logging of split distributions
#
# Threshold computation:
#   compute_all_thresholds — Default + screening + balanced thresholds
#
# Registry / metadata (frontend integration):
#   build_registry, save_registry
#   build_model_metadata, save_model_metadata
#   build_leaderboard, save_leaderboard
#   build_run_summary, save_run_summary
#   save_run_config
# ---------------------------------------------------------------------------

from .spectrograms import SpectrogramMaker
from .augmentations import WaveformAugmenter, Augmenter
from .datasets import (
    NovelDatasetBuilder,
    collect_wavs,
    infer_label_from_path,
    print_split_stats,
)
from .models import NovelModelFactory
from .trainer import NovelTrainer
from .evaluate import NovelEvaluator, print_final_leaderboard
from .thresholds import (
    compute_all_thresholds,
    compute_metrics_at_threshold,
    print_threshold_table,
)
from .registry import (
    build_registry,
    save_registry,
    build_model_metadata,
    save_model_metadata,
    build_leaderboard,
    save_leaderboard,
    build_run_summary,
    save_run_summary,
    save_run_config,
)

__all__ = [
    # Core pipeline components
    "SpectrogramMaker",
    "WaveformAugmenter",
    "Augmenter",
    "NovelDatasetBuilder",
    "NovelModelFactory",
    "NovelTrainer",
    "NovelEvaluator",

    # Data helpers
    "collect_wavs",
    "infer_label_from_path",
    "print_split_stats",

    # Evaluation
    "print_final_leaderboard",
    "compute_all_thresholds",
    "compute_metrics_at_threshold",
    "print_threshold_table",

    # Registry / metadata
    "build_registry",
    "save_registry",
    "build_model_metadata",
    "save_model_metadata",
    "build_leaderboard",
    "save_leaderboard",
    "build_run_summary",
    "save_run_summary",
    "save_run_config",
]