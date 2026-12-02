"""Shared constants, feature definitions, and split parameters."""

from __future__ import annotations

SEED: int = 42
TEST_SIZE: float = 0.2

# Alphabetical order produced by sklearn.preprocessing.LabelEncoder
CLASS_NAMES: tuple[str, ...] = ("GALAXY", "QSO", "STAR")

PHOTOMETRIC_BANDS: tuple[str, ...] = ("u", "g", "r", "i", "z")
ENGINEERED_FEATURES: tuple[str, ...] = ("u_g", "g_r", "r_i", "i_z")

FEATURE_COLUMNS: tuple[str, ...] = (
    "u",
    "g",
    "r",
    "i",
    "z",
    "redshift",
    "u_g",
    "g_r",
    "r_i",
    "i_z",
)

# Survey metadata and coordinate columns excluded to prevent data leakage
LEAKAGE_COLUMNS: tuple[str, ...] = (
    "obj_ID",
    "alpha",
    "delta",
    "run_ID",
    "rerun_ID",
    "cam_col",
    "field_ID",
    "spec_obj_ID",
    "plate",
    "MJD",
    "fiber_ID",
)

KAGGLE_DATASET_SLUG: str = "fedesoriano/stellar-classification-dataset-sdss17"
