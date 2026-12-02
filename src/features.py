"""Photometric feature engineering and leakage-prevention helpers."""

from __future__ import annotations

from typing import Any, Mapping

from src.config import FEATURE_COLUMNS, LEAKAGE_COLUMNS


def engineer_color_indices(record: Mapping[str, float]) -> dict[str, float]:
    """Compute SDSS astrophysical color indices from raw photometric bands."""
    return {
        "u_g": float(record["u"]) - float(record["g"]),
        "g_r": float(record["g"]) - float(record["r"]),
        "r_i": float(record["r"]) - float(record["i"]),
        "i_z": float(record["i"]) - float(record["z"]),
    }


def drop_leakage_columns(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``record`` without SDSS survey/telescope identifiers."""
    excluded = set(LEAKAGE_COLUMNS)
    return {key: val for key, val in record.items() if key not in excluded}


def build_feature_record(record: Mapping[str, Any]) -> dict[str, float]:
    """Produce the clean 10-feature dictionary from a raw SDSS observation."""
    cleaned = drop_leakage_columns(record)
    colors = engineer_color_indices(cleaned)
    merged = {**cleaned, **colors}
    return {col: float(merged[col]) for col in FEATURE_COLUMNS}


def prepare_dataframe(df: Any) -> Any:
    """Apply leakage removal, color-index engineering, and label encoding to a DataFrame."""
    import numpy as np
    from sklearn.preprocessing import LabelEncoder

    work = df.replace("?", np.nan).dropna().copy()
    work["u_g"] = work["u"] - work["g"]
    work["g_r"] = work["g"] - work["r"]
    work["r_i"] = work["r"] - work["i"]
    work["i_z"] = work["i"] - work["z"]

    features = work[list(FEATURE_COLUMNS)].copy()
    encoder = LabelEncoder()
    target = encoder.fit_transform(work["class"])
    return features, target, encoder
