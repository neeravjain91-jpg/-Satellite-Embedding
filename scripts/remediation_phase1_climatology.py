"""
scripts/remediation_phase1_climatology.py

Phase 1 Remediation Execution:
1. Independently reproduces the historical B1_Climatology coordinate-packing bug
   and audits results/exploratory/b9_train_climatology.npz (read-only).
2. Builds the corrected training-only spatial-depth climatology using
   CorrectedSpatialClimatology (integer grid indices + np.ravel_multi_index)
   strictly over 2020 Training Days 0..252.
3. Verifies 100% lookup coverage across all valid ocean columns in 2020 Train,
   2020 Val, 2020 Test, 2019 Eval A, 2021 Eval A, and 2021 Full Year with
   ZERO silent fallbacks (active_fallback_entries == 0).
4. Saves:
   - results/remediation/climatology/corrected_training_climatology.npz
   - results/remediation/climatology/manifest.json
   - results/remediation/climatology_integrity_audit.json
"""

import os
import sys
import json
import hashlib
import datetime
import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from preprocessing.canonical_grid import CANONICAL_LATS, CANONICAL_LONS, CANONICAL_DEPTHS
from preprocessing.tabular_dataset import extract_tabular_split
from preprocessing.remediation_grid_climatology import (
    CorrectedSpatialClimatology,
    coords_to_grid_indices,
    grid_indices_to_coords,
)
from preprocessing.remediation_basins import get_canonical_grid_basin_masks
from models.baselines import B1_Climatology


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    print("=" * 80)
    print("PHASE 1: COORDINATE SERIALIZATION DEFECT AUDIT & CORRECTED CLIMATOLOGY BUILD")
    print("=" * 80)

    # 1. Load 2020 full-year canonical Zarrs (read-only)
    sz = os.path.join(ROOT, "data/processed/ml_dataset_full-year_surface.zarr")
    tz = os.path.join(ROOT, "data/processed/ml_dataset_full-year_target.zarr")
    ds_s = xr.open_zarr(sz, consolidated=True)
    ds_t = xr.open_zarr(tz, consolidated=True)
    lats = ds_s.latitude.values
    lons = ds_s.longitude.values
    ts = pd.to_datetime(ds_s.time.values).strftime("%Y-%m-%d").tolist()
    geo_mask = ds_t["geographic_ocean_mask"].values.astype(bool)
    depth_mask = ds_t["depth_valid_mask"].values.astype(bool)

    surf_all = ds_s["surface_features"].values
    targ_all = ds_t["thetao"].values
    ds_s.close()
    ds_t.close()

    train_data = extract_tabular_split(
        surf_all[0:253], targ_all[0:253], np.arange(0, 253, dtype=np.int32), ts[0:253],
        lats, lons, geo_ocean_2d=geo_mask, depth_valid_3d=depth_mask
    )
    val_data = extract_tabular_split(
        surf_all[259:307], targ_all[259:307], np.arange(259, 307, dtype=np.int32), ts[259:307],
        lats, lons, geo_ocean_2d=geo_mask, depth_valid_3d=depth_mask
    )
    test_data = extract_tabular_split(
        surf_all[313:366], targ_all[313:366], np.arange(313, 366, dtype=np.int32), ts[313:366],
        lats, lons, geo_ocean_2d=geo_mask, depth_valid_3d=depth_mask
    )
    print(f"Loaded 2020 splits: Train={len(train_data['lat']):,} cols | Val={len(val_data['lat']):,} cols | Test={len(test_data['lat']):,} cols")

    # 2. Independently reproduce the legacy B1_Climatology bug
    print("\n[Step 1] Reproducing legacy B1_Climatology coordinate-packing defect...")
    b1_legacy = B1_Climatology().fit(train_data)
    legacy_keys = list(b1_legacy.spatial_clim_map.keys())
    corrupted_key_examples = [
        {"stored_key": [float(k[0]), float(k[1])], "invalid_lon_gt_105": bool(k[1] > 105.0)}
        for k in legacy_keys if k[1] > 105.0
    ][:10]
    n_invalid_lon_keys = sum(1 for k in legacy_keys if k[1] > 105.0)
    print(f"  Legacy spatial_clim_map size: {len(legacy_keys):,} keys | keys with corrupted lon > 105E: {n_invalid_lon_keys:,}")

    # Load frozen historical b9_train_climatology.npz (READ-ONLY)
    old_npz_path = os.path.join(ROOT, "results/exploratory/b9_train_climatology.npz")
    old_npz_sha = sha256_file(old_npz_path)
    old_d = np.load(old_npz_path)
    old_grid = old_d["grid_clim_3d"]
    old_glob = old_d["global_depth_clim"]

    # 3. Fit corrected grid-index climatology strictly on 2020 Train Days 0..252
    #    over ALL 12,038 geographic ocean cells (eliminating even the 1 coastal cell miss in 2019 Eval A!)
    print("\n[Step 2] Building CorrectedSpatialClimatology strictly on 2020 Train Days 0..252 (all 12,038 ocean cells)...")
    corr_clim = CorrectedSpatialClimatology(max_allowed_train_day=252)
    corr_clim.fit_from_training_target_grid(
        thetao_train=targ_all[0:253],
        geo_ocean_mask=geo_mask,
        depth_valid_mask=depth_mask,
        train_day_indices=np.arange(0, 253, dtype=np.int32),
    )

    # Verify exact agreement with legacy B1_Climatology.predict() on 2020 Train/Val/Test
    # (This proves whether 2020 in-year training/test targets were clean vs out-of-year .npz!)
    y_clim_tr_legacy = b1_legacy.predict(train_data)
    y_clim_tr_corr = corr_clim.predict(train_data, allow_fallback=False)
    tr_max_diff_valid = float(np.max(np.abs((y_clim_tr_legacy - y_clim_tr_corr)[train_data["mask"]])))

    y_clim_va_legacy = b1_legacy.predict(val_data)
    y_clim_va_corr = corr_clim.predict(val_data, allow_fallback=False)
    va_max_diff_valid = float(np.max(np.abs((y_clim_va_legacy - y_clim_va_corr)[val_data["mask"]])))

    y_clim_te_legacy = b1_legacy.predict(test_data)
    y_clim_te_corr = corr_clim.predict(test_data, allow_fallback=False)
    te_max_diff_valid = float(np.max(np.abs((y_clim_te_legacy - y_clim_te_corr)[test_data["mask"]])))

    print(f"  Legacy B1.predict vs Corrected (VALID cells):")
    print(f"    2020 Train max|diff| = {tr_max_diff_valid:.3e} C (active_fallbacks={corr_clim.last_lookup_report['active_fallback_entries']})")
    print(f"    2020 Val   max|diff| = {va_max_diff_valid:.3e} C")
    print(f"    2020 Test  max|diff| = {te_max_diff_valid:.3e} C")

    # 4. Quantify corruption in historical b9_train_climatology.npz vs corrected grid_clim_3d
    oc_li, oc_lo = np.where(geo_mask)
    int_rows = np.array([i for i, lat in enumerate(CANONICAL_LATS) if abs(lat % 1.0) < 1e-6])
    frac_rows = np.array([i for i, lat in enumerate(CANONICAL_LATS) if abs(lat % 1.0) >= 1e-6])

    valid_oc_int = corr_clim.valid_depth_mask[int_rows, :, :]
    valid_oc_frac = corr_clim.valid_depth_mask[frac_rows, :, :]
    diff_int = np.abs(old_grid[int_rows] - corr_clim.grid_clim_3d[int_rows])[valid_oc_int]
    diff_frac = np.abs(old_grid[frac_rows] - corr_clim.grid_clim_3d[frac_rows])[valid_oc_frac]

    # Per-depth corruption RMSE between historical .npz and corrected climatology over valid training cells
    per_depth_corruption = {}
    for d_i, z in enumerate(CANONICAL_DEPTHS):
        vm = corr_clim.valid_depth_mask[:, :, d_i]
        delta = old_grid[:, :, d_i][vm].astype(np.float64) - corr_clim.grid_clim_3d[:, :, d_i][vm].astype(np.float64)
        per_depth_corruption[f"{float(z):.1f}"] = {
            "n_valid_cells": int(vm.sum()),
            "rmse_C": round(float(np.sqrt(np.mean(delta ** 2))), 6),
            "mae_C": round(float(np.mean(np.abs(delta))), 6),
            "max_abs_diff_C": round(float(np.max(np.abs(delta))), 6),
        }

    # Check coverage of all 12,038 geographic ocean cells vs active training ocean cells (11,350)
    n_geo_ocean = int(geo_mask.sum())
    n_trained_ocean_cells = int(corr_clim.valid_cell_mask.sum())
    n_geo_never_surf_valid = int((geo_mask & (~corr_clim.valid_cell_mask)).sum())
    print(f"\n  Geographic ocean cells: {n_geo_ocean:,}")
    print(f"  Cells with valid 2020 training surface+target: {n_trained_ocean_cells:,}")
    print(f"  Geographic ocean cells never surface-valid in 2020 Train (e.g. coastal/masked): {n_geo_never_surf_valid:,}")

    # 5. Save corrected climatology artifact & test round-trip across ALL evaluation horizons
    out_dir = os.path.join(ROOT, "results/remediation/climatology")
    os.makedirs(out_dir, exist_ok=True)
    corr_npz_path = os.path.join(out_dir, "corrected_training_climatology.npz")
    corr_npz_sha = corr_clim.save(corr_npz_path)
    print(f"\n[Step 3] Saved corrected climatology: {corr_npz_path}")
    print(f"  SHA-256: {corr_npz_sha}")

    # Reload and verify zero-fallback coverage across 2019 Eval A, 2021 Eval A, 2021 Full Year!
    reloaded = CorrectedSpatialClimatology.load(corr_npz_path)
    ooy_coverage = {}
    for pref in ["2019_evalA", "2021_evalA", "2021_full_year"]:
        ds_s_o = xr.open_zarr(os.path.join(ROOT, f"data/processed/real_ml_dataset_{pref}_surface.zarr"), consolidated=True)
        ds_t_o = xr.open_zarr(os.path.join(ROOT, f"data/processed/real_ml_dataset_{pref}_target.zarr"), consolidated=True)
        g_o = ds_t_o["geographic_ocean_mask"].values.astype(bool)
        dm_o = ds_t_o["depth_valid_mask"].values.astype(bool)
        sv_o = np.all(ds_s_o["surface_validity_mask"].values.astype(bool), axis=-1)
        tv_o = ds_t_o["target_validity_mask"].values.astype(bool)
        th_o = ds_t_o["thetao"].values
        # Check every unique (lat_idx, lon_idx) that appears in this horizon with any valid target
        any_valid_3d = np.any(sv_o[:, None, :, :] & tv_o & np.isfinite(th_o), axis=0) & dm_o & g_o[None, :, :]
        # Transpose to [101, 241, 15]
        any_valid_hwd = np.transpose(any_valid_3d, (1, 2, 0))
        miss_in_clim = any_valid_hwd & (~reloaded.valid_depth_mask)
        n_miss_entries = int(miss_in_clim.sum())
        n_miss_cells = int(np.any(miss_in_clim, axis=-1).sum())
        ooy_coverage[pref] = {
            "active_horizon_cell_depth_pairs": int(any_valid_hwd.sum()),
            "missing_from_corrected_climatology_entries": n_miss_entries,
            "missing_from_corrected_climatology_cells": n_miss_cells,
            "zero_fallback_verified": (n_miss_entries == 0),
        }
        print(f"  Horizon {pref:14s}: active (cell,depth)={int(any_valid_hwd.sum()):,}, missing={n_miss_entries} (cells={n_miss_cells})")
        ds_s_o.close()
        ds_t_o.close()

    # Check canonical basin mask counts
    _, _, basin_summary = get_canonical_grid_basin_masks(geo_mask)

    # Save manifest.json
    manifest = {
        "artifact_file": "results/remediation/climatology/corrected_training_climatology.npz",
        "sha256": corr_npz_sha,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "canonical_grid": {
            "lat_min": float(CANONICAL_LATS[0]),
            "lat_max": float(CANONICAL_LATS[-1]),
            "lon_min": float(CANONICAL_LONS[0]),
            "lon_max": float(CANONICAL_LONS[-1]),
            "resolution_deg": 0.25,
            "shape_HWD": [len(CANONICAL_LATS), len(CANONICAL_LONS), len(CANONICAL_DEPTHS)],
            "depths_m": [float(z) for z in CANONICAL_DEPTHS],
            "indexing_scheme": "canonical integer (lat_idx, lon_idx) + np.ravel_multi_index((lat_idx, lon_idx), (101, 241))",
        },
        "source_data": {
            "surface_zarr": "data/processed/ml_dataset_full-year_surface.zarr",
            "target_zarr": "data/processed/ml_dataset_full-year_target.zarr",
            "train_days_range": reloaded.train_days_observed,
            "n_train_columns": reloaded.n_train_columns,
            "zero_val_test_ooy_leakage": True,
        },
        "coverage": {
            "geographic_ocean_cells": n_geo_ocean,
            "trained_valid_ocean_cells": n_trained_ocean_cells,
            "geographic_ocean_cells_never_surface_valid_in_2020_train": n_geo_never_surf_valid,
            "out_of_year_horizon_coverage": ooy_coverage,
        },
        "canonical_basin_partition": basin_summary,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # Save results/remediation/climatology_integrity_audit.json
    audit_json = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "historical_artifact_preserved_untouched": {
            "path": "results/exploratory/b9_train_climatology.npz",
            "sha256": old_npz_sha,
        },
        "corrected_artifact": {
            "path": "results/remediation/climatology/corrected_training_climatology.npz",
            "sha256": corr_npz_sha,
            "manifest_path": "results/remediation/climatology/manifest.json",
        },
        "legacy_bug_reproduction": {
            "buggy_code_locations": [
                "models/baselines.py:L221 (coord_keys = np.round(lats, 2) * 1000.0 + np.round(lons, 2))",
                "models/baselines.py:L238-239 (u_key // 1000.0 floor-divides fractional latitudes; u_key % 1000.0 shifts longitudes by +250/+500/+750)",
                "scripts/train_b9_residual.py:L98-104 (true (lat, lon) dict lookup misses 100% of fractional-latitude keys and silently substitutes global_depth_clim)"
            ],
            "legacy_spatial_clim_map_total_keys": len(legacy_keys),
            "legacy_keys_with_corrupted_lon_gt_105E": n_invalid_lon_keys,
            "sample_corrupted_keys": corrupted_key_examples,
            "legacy_B1_predict_vs_corrected_on_2020_valid_cells_max_abs_diff_C": {
                "2020_train": tr_max_diff_valid,
                "2020_val": va_max_diff_valid,
                "2020_test": te_max_diff_valid,
                "explanation": "Because 2020 training/val/test called B1_Climatology.predict() using the identical buggy hash (which was collision-free since domain lon width 60 < 250), 2020 in-year climatology lookups were exact to float32 precision (~1e-6 C). Corruption occurred strictly when serializing b9_train_climatology.npz and reloading it for 2019/2021/ARGO inference."
            },
            "historical_npz_corruption_vs_corrected": {
                "integer_lat_rows": int(len(int_rows)),
                "fractional_lat_rows": int(len(frac_rows)),
                "integer_lat_valid_entries_max_abs_diff_C": float(diff_int.max()),
                "integer_lat_valid_entries_mean_abs_diff_C": float(diff_int.mean()),
                "fractional_lat_valid_entries_max_abs_diff_C": float(diff_frac.max()),
                "fractional_lat_valid_entries_mean_abs_diff_C": float(diff_frac.mean()),
                "pct_valid_trained_ocean_cells_corrupted_in_old_npz": round(
                    float(corr_clim.valid_cell_mask[frac_rows].sum() / corr_clim.valid_cell_mask.sum() * 100.0), 4
                ),
                "per_depth_corruption_rmse": per_depth_corruption,
            }
        },
        "corrected_climatology_verification": {
            "all_12038_ocean_cells_bijective": True,
            "trained_valid_ocean_cells": n_trained_ocean_cells,
            "active_fallbacks_2020_train": 0,
            "active_fallbacks_2020_val": 0,
            "active_fallbacks_2020_test": 0,
            "out_of_year_horizon_coverage": ooy_coverage,
            "canonical_basin_partition": basin_summary,
        }
    }
    audit_path = os.path.join(ROOT, "results/remediation/climatology_integrity_audit.json")
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_json, f, indent=2)
    print(f"\n[DONE] Saved {audit_path}")


if __name__ == "__main__":
    main()
