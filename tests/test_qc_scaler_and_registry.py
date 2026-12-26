"""Unit tests for QC reporting, scaler fitting/transforming, and experiment registry."""

import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from models.experiment_registry import ExperimentRegistry, compute_file_sha256
from preprocessing.apply_transform import OceanDataTransformer
from preprocessing.canonical_grid import CANONICAL_DEPTHS, CANONICAL_FEATURES
from preprocessing.fit_transform import fit_surface_normalization, fit_target_normalization
from preprocessing.quality_control import check_monotonicity, generate_qc_reports, run_quality_control


class TestQualityControlScalerAndRegistry(unittest.TestCase):
    """Covers untested preprocessing QC, scaler fit/apply round-trips, and registry safety."""

    def test_check_monotonicity_edge_cases(self):
        self.assertTrue(check_monotonicity(np.array([5.0, 10.0, 15.0])))
        self.assertTrue(check_monotonicity(np.array([15.0, 10.0, 5.0])))
        self.assertFalse(check_monotonicity(np.array([5.0, 5.0, 10.0])))
        self.assertFalse(check_monotonicity(np.array([5.0])))
        self.assertFalse(check_monotonicity(np.array([])))
        self.assertFalse(check_monotonicity(np.array([5.0, np.nan, 10.0])))

    def test_run_quality_control_detects_fill_range_and_land_leak(self):
        lats = np.array([10.0, 10.25, 10.5])
        lons = np.array([60.0, 60.25, 60.5])
        land_mask = np.array(
            [
                [False, True, True],
                [True, True, True],
                [True, True, True],
            ],
            dtype=bool,
        )

        clean = np.full((3, 3), 28.0, dtype=np.float32)
        clean[0, 0] = np.nan
        da_clean = xr.DataArray(clean, coords={"latitude": lats, "longitude": lons}, dims=["latitude", "longitude"])
        res_clean = run_quality_control("OSTIA", da_clean, "sst", "degC", land_mask=land_mask)
        self.assertEqual(res_clean["overall_status"], "PASS")
        self.assertIsInstance(res_clean["lat_monotonic"], bool)
        self.assertIsInstance(res_clean["total_points"], int)

        # Unmasked fill value + physical range violation + non-NaN land pixel
        bad = clean.copy()
        bad[0, 0] = -999.0
        da_bad = xr.DataArray(bad, coords={"latitude": lats, "longitude": lons}, dims=["latitude", "longitude"])
        res_bad = run_quality_control("OSTIA", da_bad, "sst", "degC", land_mask=land_mask)
        self.assertEqual(res_bad["overall_status"], "FAIL")
        self.assertTrue(res_bad["fill_values_detected"])
        self.assertFalse(res_bad["range_valid"])
        self.assertFalse(res_bad["land_ocean_consistent"])

    def test_generate_qc_reports_handles_populated_and_empty_inputs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            df_empty = generate_qc_reports([], out_dir=tmp_dir)
            self.assertEqual(len(df_empty), 0)
            self.assertTrue(os.path.exists(os.path.join(tmp_dir, "data_quality_report.csv")))
            with open(os.path.join(tmp_dir, "data_quality_report.md"), "r", encoding="utf-8") as f:
                self.assertIn("_No variables evaluated._", f.read())

            sample = run_quality_control("SSS", np.array([34.0, 35.0], dtype=np.float32), "sss", "psu")
            df_full = generate_qc_reports([sample], out_dir=tmp_dir)
            self.assertEqual(len(df_full), 1)
            with open(os.path.join(tmp_dir, "data_quality_report.md"), "r", encoding="utf-8") as f:
                md_text = f.read()
                self.assertIn("Passed Variables**: 1", md_text)
                self.assertIn("5°N–30°N", md_text)

    def test_fit_and_apply_normalization_round_trip_and_split_isolation(self):
        times = pd.date_range("2020-01-01", periods=4, freq="D")
        lats = np.array([10.0, 10.25])
        lons = np.array([60.0, 60.25])

        # Train (days 0..1) has valid sst values [10.0, 12.0] (mean=11.0, std=1.0); Val/Test (days 2..3) has sst=1000 (must not leak)
        surf_vals = np.zeros((4, 2, 2, len(CANONICAL_FEATURES)), dtype=np.float32)
        surf_vals[:2, 0, 1, 0] = 10.0
        surf_vals[:2, 1, 1, 0] = 12.0
        surf_vals[2:, :, :, 0] = 1000.0
        surf_vals[:, 0, 0, :] = np.nan  # Land point stays NaN
        surf_vals[:, 1, 0, 0] = np.nan  # Second masked point for exact [10, 12] stats

        ds_surf = xr.Dataset(
            {"surface_features": (["time", "latitude", "longitude", "feature"], surf_vals)},
            coords={"time": times, "latitude": lats, "longitude": lons, "feature": CANONICAL_FEATURES},
        )

        targ_vals = np.full((4, len(CANONICAL_DEPTHS), 2, 2), 20.0, dtype=np.float32)
        targ_vals[:2, 0, 1, 1] = np.array([24.0, 28.0])
        targ_vals[2:, 0, 1, 1] = 999.0
        targ_vals[:, :, 0, 0] = np.nan

        ds_targ = xr.Dataset(
            {"thetao": (["time", "depth", "latitude", "longitude"], targ_vals)},
            coords={"time": times, "depth": CANONICAL_DEPTHS, "latitude": lats, "longitude": lons},
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            cwd_orig = os.getcwd()
            try:
                os.chdir(tmp_dir)
                # Bare filename works without FileNotFoundError
                stats_surf = fit_surface_normalization(
                    ds_surf,
                    train_time_slice=slice("2020-01-01", "2020-01-02"),
                    output_path="bare_stats.json",
                )
                self.assertEqual(stats_surf["num_train_days"], 2)
                self.assertAlmostEqual(stats_surf["surface_features"]["sst"]["mean"], 11.0, places=5)
                self.assertAlmostEqual(stats_surf["surface_features"]["sst"]["std"], 1.0, places=5)
                # Constant feature (sss=0.0) falls back to std=1.0
                self.assertEqual(stats_surf["surface_features"]["sss"]["std"], 1.0)

                nested_path = os.path.join("nested", "stats.json")
                fit_surface_normalization(ds_surf, train_time_slice=slice("2020-01-01", "2020-01-02"), output_path=nested_path)
                fit_target_normalization(ds_targ, train_time_slice=slice("2020-01-01", "2020-01-02"), stats_path=nested_path)

                transformer = OceanDataTransformer(stats_path=nested_path)
                norm_surf_ds = transformer.transform_surface(ds_surf)
                self.assertTrue(np.isnan(norm_surf_ds["surface_features"].values[0, 0, 0, 0]))
                self.assertAlmostEqual(float(norm_surf_ds["surface_features"].values[0, 1, 1, 0]), 1.0, places=5)

                norm_targ_ds = transformer.transform_target(ds_targ)
                recovered = transformer.inverse_transform_target(norm_targ_ds["thetao"].values)
                self.assertTrue(np.isnan(recovered[0, 0, 0, 0]))
                np.testing.assert_allclose(recovered[:, :, 1, 1], targ_vals[:, :, 1, 1], rtol=1e-5, atol=1e-5)

                # Empty time slice raises ValueError cleanly
                with self.assertRaises(ValueError):
                    fit_surface_normalization(ds_surf, train_time_slice=slice("2025-01-01", "2025-01-02"), output_path=nested_path)
            finally:
                os.chdir(cwd_orig)

    def test_experiment_registry_checksum_and_same_second_collision_safety(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            scaler_file = os.path.join(tmp_dir, "scaler.json")
            with open(scaler_file, "w", encoding="utf-8") as f:
                json.dump({"mean": 0.0}, f)

            reg = ExperimentRegistry(registry_dir=os.path.join(tmp_dir, "registry"))
            rec1 = reg.log_experiment_run(
                model_id="B8",
                model_config={"hidden": 64},
                split_metadata={"train_days": 253},
                scaler_path=scaler_file,
                metrics_summary={"rmse": 0.98},
                notes="first run",
            )
            rec2 = reg.log_experiment_run(
                model_id="B8",
                model_config={"hidden": 128},
                split_metadata={"train_days": 253},
                scaler_path=scaler_file,
                metrics_summary={"rmse": 0.97},
                notes="second run",
            )

            self.assertNotEqual(rec1["run_id"], rec2["run_id"])
            self.assertEqual(rec1["normalization_artifact"]["sha256"], compute_file_sha256(scaler_file))
            listed = reg.list_experiments()
            self.assertEqual(len(listed), 2)
            self.assertEqual({r["notes"] for r in listed}, {"first run", "second run"})


if __name__ == "__main__":
    unittest.main()
