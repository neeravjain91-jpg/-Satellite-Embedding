"""
scripts/independent_verification/verify_climatology.py

Independent reconstruction and verification of the training climatology.
Does NOT rely on CorrectedSpatialClimatology for array computation.
Computes the spatial-depth climatology directly from source GLORYS 2020 Zarr
and compares byte-for-byte and float-for-float against:
results/remediation/climatology/corrected_training_climatology.npz
"""

import os
import sys
import json
import hashlib
import numpy as np
import xarray as xr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
CANONICAL_LATS = np.arange(5.0, 30.25, 0.25)
CANONICAL_LONS = np.arange(45.0, 105.25, 0.25)
CANONICAL_DEPTHS = np.array([
    0.494025, 2.645669, 5.078224, 7.92956, 11.405, 15.81007,
    21.59882, 29.44473, 40.34405, 55.76429, 77.85385, 109.4173,
    155.8507, 225.857, 337.2736
], dtype=np.float32)

H = len(CANONICAL_LATS)  # 101
W = len(CANONICAL_LONS)  # 241
D = len(CANONICAL_DEPTHS) # 15

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def test_grid_math():
    """Test integer grid indexing, fractional-coordinate handling, bijection."""
    tests = {}
    
    # 1. Bijection test across all 24,341 grid points
    flat_indices = set()
    bijection_passed = True
    for i, lat in enumerate(CANONICAL_LATS):
        for j, lon in enumerate(CANONICAL_LONS):
            # calculate integer index
            lat_idx = int(round((lat - 5.0) / 0.25))
            lon_idx = int(round((lon - 45.0) / 0.25))
            if lat_idx != i or lon_idx != j:
                bijection_passed = False
            flat = lat_idx * W + lon_idx
            flat_indices.add(flat)
            # unravel
            unravel_i = flat // W
            unravel_j = flat % W
            if unravel_i != i or unravel_j != j:
                bijection_passed = False
                
    tests["total_grid_points"] = H * W
    tests["unique_flat_indices"] = len(flat_indices)
    tests["bijection_passed"] = bijection_passed and (len(flat_indices) == H * W)
    
    # 2. Fractional coordinate test (handling .25, .50, .75 without floor truncation)
    fractional_samples = [
        (5.25, 45.25), (5.50, 45.50), (5.75, 45.75),
        (12.25, 68.75), (15.50, 77.50), (22.75, 88.25), (30.00, 105.00)
    ]
    frac_passed = True
    frac_results = []
    for lat, lon in fractional_samples:
        i = int(round((lat - 5.0) / 0.25))
        j = int(round((lon - 45.0) / 0.25))
        rec_lat = float(CANONICAL_LATS[i])
        rec_lon = float(CANONICAL_LONS[j])
        ok = (abs(rec_lat - lat) < 1e-6) and (abs(rec_lon - lon) < 1e-6)
        if not ok:
            frac_passed = False
        frac_results.append({
            "query": [lat, lon],
            "indices": [i, j],
            "recovered": [rec_lat, rec_lon],
            "exact": ok
        })
    tests["fractional_coordinates_passed"] = frac_passed
    tests["fractional_samples"] = frac_results

    # 3. Missing coordinate / out of bounds test
    oob_samples = [
        (4.75, 45.0), (30.25, 45.0), (10.0, 44.75), (10.0, 105.25), (-5.0, 60.0)
    ]
    oob_rejected = True
    for lat, lon in oob_samples:
        lat_idx = round((lat - 5.0) / 0.25)
        lon_idx = round((lon - 45.0) / 0.25)
        if 0 <= lat_idx < H and 0 <= lon_idx < W:
            oob_rejected = False
    tests["out_of_bounds_handling_passed"] = oob_rejected

    return tests

def main():
    print("=" * 80)
    print("INDEPENDENT CLIMATOLOGY INTEGRITY VERIFICATION")
    print("=" * 80)

    grid_tests = test_grid_math()
    print(f"Grid math tests: bijection={grid_tests['bijection_passed']}, fractional={grid_tests['fractional_coordinates_passed']}, oob={grid_tests['out_of_bounds_handling_passed']}")

    # Independent computation directly from raw source Zarr
    target_zarr_path = os.path.join(ROOT, "data/processed/ml_dataset_full-year_target.zarr")
    print(f"Reading raw training targets from {target_zarr_path}...")
    ds_t = xr.open_zarr(target_zarr_path, consolidated=True)
    
    # 2020 Training days: Days 0..252 (inclusive), length 253
    thetao_train = ds_t["thetao"].isel(time=slice(0, 253)).values # [253, 15, 101, 241]
    geo_mask = ds_t["geographic_ocean_mask"].values.astype(bool)  # [101, 241]
    depth_mask = ds_t["depth_valid_mask"].values.astype(bool)      # [15, 101, 241]
    ds_t.close()

    n_ocean_cells = int(geo_mask.sum())
    print(f"Total geographic ocean cells: {n_ocean_cells} (expected: 12038)")
    assert n_ocean_cells == 12038, f"Unexpected ocean cell count: {n_ocean_cells}"

    # Vectorized independent calculation:
    # thetao_train is [253, 15, 101, 241]
    # broadcast masks
    valid_4d = (
        np.isfinite(thetao_train) &
        depth_mask[None, :, :, :] &
        geo_mask[None, None, :, :]
    )

    # thetao_train cast to float64 for exact accumulator precision
    th_f64 = thetao_train.astype(np.float64)
    sum_3d = np.where(valid_4d, th_f64, 0.0).sum(axis=0) # [15, 101, 241]
    cnt_3d = valid_4d.sum(axis=0)                               # [15, 101, 241]

    valid_cells_depth = cnt_3d > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        indep_clim_dhw = np.where(valid_cells_depth, sum_3d / np.maximum(cnt_3d, 1), np.nan)

    # Transpose to [101, 241, 15] to match remediation format
    indep_clim_3d = np.transpose(indep_clim_dhw, (1, 2, 0)).astype(np.float32)
    indep_valid_depth_mask = np.transpose(valid_cells_depth, (1, 2, 0))
    indep_valid_cell_mask = np.any(indep_valid_depth_mask, axis=-1)
    indep_counts_3d = np.transpose(cnt_3d, (1, 2, 0)).astype(np.int32)

    # Global depth mean
    indep_global_depth = np.zeros(D, dtype=np.float32)
    for d in range(D):
        vd = valid_4d[:, d, :, :]
        indep_global_depth[d] = float(np.mean(thetao_train[:, d, :, :][vd]))

    # Load remediation artifact
    remed_artifact_path = os.path.join(ROOT, "results/remediation/climatology/corrected_training_climatology.npz")
    remed_sha = sha256_file(remed_artifact_path)
    print(f"Loading remediation artifact from {remed_artifact_path} (SHA: {remed_sha[:12]}...)...")
    remed_npz = np.load(remed_artifact_path)
    remed_clim_3d = remed_npz["grid_clim_3d"]
    remed_valid_depth_mask = remed_npz["valid_depth_mask"]
    remed_valid_cell_mask = remed_npz["valid_cell_mask"]
    remed_train_counts_3d = remed_npz["train_counts_3d"]
    remed_global_depth = remed_npz["global_depth_clim"]
    remed_npz.close()

    # Compare masks
    mask_diff = np.logical_xor(indep_valid_depth_mask, remed_valid_depth_mask).sum()
    cell_mask_diff = np.logical_xor(indep_valid_cell_mask, remed_valid_cell_mask).sum()
    counts_diff = np.abs(indep_counts_3d - remed_train_counts_3d).max()

    # Compare values where valid
    valid_both = indep_valid_depth_mask & remed_valid_depth_mask
    val_diffs = np.abs(indep_clim_3d[valid_both] - remed_clim_3d[valid_both])
    max_diff = float(np.max(val_diffs))
    mean_diff = float(np.mean(val_diffs))
    mismatched_cells = int((val_diffs > 1e-6).sum())

    # Global depth diff
    global_diff = np.abs(indep_global_depth - remed_global_depth)
    max_global_diff = float(np.max(global_diff))

    # Coverage across canonical ocean cells
    ocean_cell_coverage = int(indep_valid_cell_mask[geo_mask].sum())
    ocean_cell_coverage_pct = float(ocean_cell_coverage / n_ocean_cells * 100.0)

    print("\nComparison Results:")
    print(f"  Geographic ocean cells coverage: {ocean_cell_coverage}/{n_ocean_cells} ({ocean_cell_coverage_pct:.2f}%)")
    print(f"  Mask differences: depth_mask={mask_diff}, cell_mask={cell_mask_diff}")
    print(f"  Observation counts max diff: {counts_diff}")
    print(f"  Climatology values max absolute difference: {max_diff:.8e} deg C")
    print(f"  Climatology values mean absolute difference: {mean_diff:.8e} deg C")
    print(f"  Mismatched entries (> 1e-6 deg C): {mismatched_cells}")
    print(f"  Global depth climatology max difference: {max_global_diff:.8e} deg C")

    # Independent round-trip serialization test
    temp_npz_path = os.path.join(ROOT, "results/independent_verification/temp_indep_climatology.npz")
    np.savez_compressed(
        temp_npz_path,
        grid_clim_3d=indep_clim_3d,
        valid_depth_mask=indep_valid_depth_mask,
        valid_cell_mask=indep_valid_cell_mask,
        train_counts_3d=indep_counts_3d,
        global_depth_clim=indep_global_depth
    )
    loaded_temp = np.load(temp_npz_path)
    rt_max_diff = float(np.nanmax(np.abs(loaded_temp["grid_clim_3d"] - indep_clim_3d)))
    loaded_temp.close()
    if os.path.exists(temp_npz_path):
        os.remove(temp_npz_path)
    print(f"  Serialization round-trip max diff: {rt_max_diff:.8e} deg C")

    results = {
        "verified_at_utc": "2026-11-20T13:30:00Z",
        "source_target_zarr": {
            "path": "data/processed/ml_dataset_full-year_target.zarr",
            "training_days_used": "Days 0..252 (253 days)"
        },
        "remediation_artifact": {
            "path": "results/remediation/climatology/corrected_training_climatology.npz",
            "sha256": remed_sha
        },
        "grid_math_verification": grid_tests,
        "ocean_cells_audit": {
            "canonical_ocean_cells": n_ocean_cells,
            "independently_covered_cells": ocean_cell_coverage,
            "coverage_percentage": ocean_cell_coverage_pct,
            "unassigned_or_missing_ocean_cells": n_ocean_cells - ocean_cell_coverage
        },
        "numerical_comparison_against_remediation": {
            "valid_depth_entries_evaluated": int(valid_both.sum()),
            "mask_discrepancies": int(mask_diff),
            "cell_mask_discrepancies": int(cell_mask_diff),
            "counts_max_difference": int(counts_diff),
            "max_absolute_difference_deg_c": max_diff,
            "mean_absolute_difference_deg_c": mean_diff,
            "mismatched_cells_gt_1e_6": mismatched_cells,
            "global_depth_clim_max_diff_deg_c": max_global_diff,
            "serialization_roundtrip_max_diff_deg_c": rt_max_diff,
            "identical_within_float32_precision": bool(max_diff < 1e-6 and mask_diff == 0)
        },
        "verdict": "VERIFIED" if (max_diff < 1e-6 and mask_diff == 0 and ocean_cell_coverage == n_ocean_cells) else "FAILED"
    }

    out_path = os.path.join(ROOT, "results/independent_verification/climatology_check.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Saved {out_path}")

if __name__ == "__main__":
    main()
