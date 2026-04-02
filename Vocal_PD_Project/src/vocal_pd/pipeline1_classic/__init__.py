"""
Pipeline 1 classic package exports.

This module exposes the main building blocks used by the unified Pipeline 1
workflow:
- dataset construction
- preprocessing
- model factory
- grid-search configuration
- training
- threshold selection
- SHAP generation
- registry export
"""

from .dataset_builder import ClassicDatasetBuilder
from .feature_extractor import AudioFeatureExtractor
from .grid_config import (
    PARAM_GRIDS,
    POS_LABEL,
    PRIMARY_REFIT_METRIC,
    SCORING,
    SMALL_DATA_CV,
    THRESHOLD_SELECTION_METRIC,
    SmallDataCVConfig,
    count_grid_combinations,
    get_param_grid,
    specificity_score_binary,
)
from .models import ClassicModelFactory
from .preprocessing import make_ml_ready
from .registry import (
    ModelRegistryEntry,
    PipelineRegistry,
    build_pipeline_registry,
    build_registry_entry,
    load_pipeline_registry,
    save_pipeline_registry,
    validate_registry_paths,
)
from .SHAP import Pipeline1LocalSHAPExplainer
from .thresholding import (
    apply_model_threshold,
    evaluate_model_with_threshold,
    evaluate_predictions,
    get_candidate_thresholds,
    get_positive_class_scores,
    predict_with_threshold,
    select_best_threshold_for_model,
    select_best_threshold_from_scores,
    threshold_sweep_from_scores,
)
from .trainer import ClassicTrainer, FinalModelFit, NestedCVResult

__all__ = [
    "AudioFeatureExtractor",
    "ClassicDatasetBuilder",
    "ClassicModelFactory",
    "ClassicTrainer",
    "FinalModelFit",
    "ModelRegistryEntry",
    "NestedCVResult",
    "PARAM_GRIDS",
    "POS_LABEL",
    "PRIMARY_REFIT_METRIC",
    "Pipeline1LocalSHAPExplainer",
    "PipelineRegistry",
    "SCORING",
    "SMALL_DATA_CV",
    "SmallDataCVConfig",
    "THRESHOLD_SELECTION_METRIC",
    "apply_model_threshold",
    "build_pipeline_registry",
    "build_registry_entry",
    "count_grid_combinations",
    "evaluate_model_with_threshold",
    "evaluate_predictions",
    "get_candidate_thresholds",
    "get_param_grid",
    "get_positive_class_scores",
    "load_pipeline_registry",
    "make_ml_ready",
    "predict_with_threshold",
    "save_pipeline_registry",
    "select_best_threshold_for_model",
    "select_best_threshold_from_scores",
    "specificity_score_binary",
    "threshold_sweep_from_scores",
    "validate_registry_paths",
]