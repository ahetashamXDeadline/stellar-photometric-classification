"""Photometric celestial object classification utilities (SDSS17)."""

from src.config import (
    CLASS_NAMES,
    ENGINEERED_FEATURES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    PHOTOMETRIC_BANDS,
    SEED,
)
from src.features import build_feature_record, drop_leakage_columns, engineer_color_indices
from src.models import (
    build_decision_tree,
    build_mlp_deep,
    build_mlp_wide,
    build_random_forest,
    build_xgboost,
)

__all__ = [
    "CLASS_NAMES",
    "ENGINEERED_FEATURES",
    "FEATURE_COLUMNS",
    "LEAKAGE_COLUMNS",
    "PHOTOMETRIC_BANDS",
    "SEED",
    "build_decision_tree",
    "build_feature_record",
    "build_mlp_deep",
    "build_mlp_wide",
    "build_random_forest",
    "build_xgboost",
    "drop_leakage_columns",
    "engineer_color_indices",
]
