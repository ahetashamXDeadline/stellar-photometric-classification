"""Tests for SDSS17 photometric feature engineering and leakage prevention."""

from __future__ import annotations

import unittest

from src.config import FEATURE_COLUMNS, LEAKAGE_COLUMNS
from src.features import build_feature_record, drop_leakage_columns, engineer_color_indices


class FeatureEngineeringTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sample = {
            "obj_ID": 1.237661e18,
            "alpha": 135.6891,
            "delta": 32.4946,
            "u": 23.87882,
            "g": 22.27530,
            "r": 20.39501,
            "i": 19.16573,
            "z": 18.79371,
            "run_ID": 3606,
            "rerun_ID": 301,
            "cam_col": 2,
            "field_ID": 79,
            "spec_obj_ID": 6.543777e18,
            "redshift": 0.634794,
            "plate": 5812,
            "MJD": 56354,
            "fiber_ID": 171,
            "class": "GALAXY",
        }

    def test_engineer_color_indices_computes_adjacent_band_differences(self) -> None:
        colors = engineer_color_indices(self.sample)
        self.assertAlmostEqual(colors["u_g"], 23.87882 - 22.27530, places=6)
        self.assertAlmostEqual(colors["g_r"], 22.27530 - 20.39501, places=6)
        self.assertAlmostEqual(colors["r_i"], 20.39501 - 19.16573, places=6)
        self.assertAlmostEqual(colors["i_z"], 19.16573 - 18.79371, places=6)

    def test_drop_leakage_columns_removes_survey_identifiers(self) -> None:
        cleaned = drop_leakage_columns(self.sample)
        for col in LEAKAGE_COLUMNS:
            self.assertNotIn(col, cleaned)
        for band in ("u", "g", "r", "i", "z", "redshift"):
            self.assertIn(band, cleaned)

    def test_build_feature_record_matches_expected_10_features(self) -> None:
        features = build_feature_record(self.sample)
        self.assertEqual(tuple(features.keys()), FEATURE_COLUMNS)
        self.assertEqual(len(features), 10)
        self.assertAlmostEqual(features["redshift"], 0.634794, places=6)


if __name__ == "__main__":
    unittest.main()
