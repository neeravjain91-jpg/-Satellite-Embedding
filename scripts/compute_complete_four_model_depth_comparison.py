"""
scripts/compute_complete_four_model_depth_comparison.py
Computes authoritative 15-depth stratified metrics (RMSE, MAE, Bias, sample counts)
for all four candidate models (Certified B8, Exploratory B10, Locked Hybrid D1, Exploratory B11)
across all four evaluation horizons:
1. 2020 Frozen Test Partition (53 days: 9 Nov to 31 Dec 2020)
2. 2019 Evaluation A (252 calendar-matched days: 1 Jan to 9 Sep 2019)
3. 2021 Evaluation A (252 calendar-matched days: 1 Jan to 9 Sep 2021)
4. 2021 Evaluation B (365 full-year days: 1 Jan to 31 Dec 2021)

Saves machine-readable deliverable to results/exploratory/complete_four_model_depth_comparison.json
"""

import os
import sys
import json
import time
import hashlib
import numpy as np
import pandas as pd
import xarray as xr

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_DEPTHS, CANONICAL_LATS, CANONICAL_LONS
from preprocessing.tabular_dataset import load_tabular_dataset


def sha256_file(filepath: str) -> str:
    if not os.path.exists(filepath):
        return None
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


# Strata indices (0-indexed across 15 canonical depths: [0, 5, 10, 20, 30, 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000])
# Surface: 0m to 30m (indices 0, 1, 2, 3, 4 -> 5 levels)
# Thermocline: 50m to 200m (indices 5, 6, 7, 8, 9, 10 -> 6 levels)
# Deep Ocean: 300m to 1000m (indices 11, 12, 13, 14 -> 4 levels)
SURFACE_INDICES = list(range(0, 5))      # [0, 1, 2, 3, 4] -> 0m, 5m, 10m, 20m, 30m
THERMOCLINE_INDICES = list(range(5, 11)) # [5, 6, 7, 8, 9, 10] -> 50m, 75m, 100m, 125m, 150m, 200m
DEEP_INDICES = list(range(11, 15))       # [11, 12, 13, 14] -> 300m, 500m, 700m, 1000m


def evaluate_model_metrics(y_true, y_pred, mask, lats, lons):
    """
    Computes exact, reproducible metrics for a single model against ground truth target.
    All calculations strictly use identical valid target masks.
    """
    n_depths = 15
    per_depth = []
    
    for d in range(n_depths):
        m_d = mask[:, d]
        n_valid = int(np.sum(m_d))
        if n_valid > 0:
            diff = y_pred[m_d, d] - y_true[m_d, d]
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            mae = float(np.mean(np.abs(diff)))
            bias = float(np.mean(diff))
        else:
            rmse, mae, bias = 0.0, 0.0, 0.0
            
        per_depth.append({
            "depth_index": d,
            "depth_m": float(CANONICAL_DEPTHS[d]),
            "valid_target_count": n_valid,
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "bias": round(bias, 4)
        })

    # Overall depth unweighted
    depth_rmses = [p["rmse"] for p in per_depth]
    depth_maes = [p["mae"] for p in per_depth]
    depth_biases = [p["bias"] for p in per_depth]

    overall_unweighted_rmse = float(np.mean(depth_rmses))
    overall_unweighted_mae = float(np.mean(depth_maes))
    overall_unweighted_bias = float(np.mean(depth_biases))

    # Pooled metrics across all valid 3D points
    diff_all = y_pred[mask] - y_true[mask]
    pooled_rmse = float(np.sqrt(np.mean(diff_all ** 2)))
    pooled_mae = float(np.mean(np.abs(diff_all)))
    pooled_bias = float(np.mean(diff_all))
    total_valid_targets = int(np.sum(mask))

    # Layer aggregates
    # 1. Surface (0..30m)
    surf_mask = mask[:, SURFACE_INDICES]
    surf_diff = y_pred[:, SURFACE_INDICES][surf_mask] - y_true[:, SURFACE_INDICES][surf_mask]
    surface_rmse = float(np.sqrt(np.mean(surf_diff ** 2))) if len(surf_diff) > 0 else 0.0
    surface_mae = float(np.mean(np.abs(surf_diff))) if len(surf_diff) > 0 else 0.0
    surface_bias = float(np.mean(surf_diff)) if len(surf_diff) > 0 else 0.0

    # 2. Thermocline (50..200m)
    therm_mask = mask[:, THERMOCLINE_INDICES]
    therm_diff = y_pred[:, THERMOCLINE_INDICES][therm_mask] - y_true[:, THERMOCLINE_INDICES][therm_mask]
    thermocline_rmse = float(np.sqrt(np.mean(therm_diff ** 2))) if len(therm_diff) > 0 else 0.0
    thermocline_mae = float(np.mean(np.abs(therm_diff))) if len(therm_diff) > 0 else 0.0
    thermocline_bias = float(np.mean(therm_diff)) if len(therm_diff) > 0 else 0.0

    # 3. Deep ocean (300..1000m)
    deep_mask = mask[:, DEEP_INDICES]
    deep_diff = y_pred[:, DEEP_INDICES][deep_mask] - y_true[:, DEEP_INDICES][deep_mask]
    deep_rmse = float(np.sqrt(np.mean(deep_diff ** 2))) if len(deep_diff) > 0 else 0.0
    deep_mae = float(np.mean(np.abs(deep_diff))) if len(deep_diff) > 0 else 0.0
    deep_bias = float(np.mean(deep_diff)) if len(deep_diff) > 0 else 0.0

    # Regional stratification
    # Arabian Sea: lat 5..25, lon 45..77
    as_idx = (lats >= 5.0) & (lats <= 25.0) & (lons >= 45.0) & (lons <= 77.0)
    # Bay of Bengal: lat 5..25, lon 80..100
    bob_idx = (lats >= 5.0) & (lats <= 25.0) & (lons >= 80.0) & (lons <= 100.0)

    as_diff = y_pred[as_idx][mask[as_idx]] - y_true[as_idx][mask[as_idx]]
    as_rmse = float(np.sqrt(np.mean(as_diff ** 2))) if len(as_diff) > 0 else 0.0
    as_mae = float(np.mean(np.abs(as_diff))) if len(as_diff) > 0 else 0.0
    as_bias = float(np.mean(as_diff)) if len(as_diff) > 0 else 0.0

    bob_diff = y_pred[bob_idx][mask[bob_idx]] - y_true[bob_idx][mask[bob_idx]]
    bob_rmse = float(np.sqrt(np.mean(bob_diff ** 2))) if len(bob_diff) > 0 else 0.0
    bob_mae = float(np.mean(np.abs(bob_diff))) if len(bob_diff) > 0 else 0.0
    bob_bias = float(np.mean(bob_diff)) if len(bob_diff) > 0 else 0.0

    return {
        "overall_unweighted_rmse": round(overall_unweighted_rmse, 4),
        "overall_unweighted_mae": round(overall_unweighted_mae, 4),
        "overall_unweighted_bias": round(overall_unweighted_bias, 4),
        "pooled_rmse": round(pooled_rmse, 4),
        "pooled_mae": round(pooled_mae, 4),
        "pooled_bias": round(pooled_bias, 4),
        "total_valid_targets": total_valid_targets,
        "aggregates": {
            "surface_0_30m": {
                "rmse": round(surface_rmse, 4),
                "mae": round(surface_mae, 4),
                "bias": round(surface_bias, 4),
                "valid_targets": int(np.sum(surf_mask))
            },
            "thermocline_50_200m": {
                "rmse": round(thermocline_rmse, 4),
                "mae": round(thermocline_mae, 4),
                "bias": round(thermocline_bias, 4),
                "valid_targets": int(np.sum(therm_mask))
            },
            "deep_300_1000m": {
                "rmse": round(deep_rmse, 4),
                "mae": round(deep_mae, 4),
                "bias": round(deep_bias, 4),
                "valid_targets": int(np.sum(deep_mask))
            }
        },
        "regions": {
            "arabian_sea": {
                "rmse": round(as_rmse, 4),
                "mae": round(as_mae, 4),
                "bias": round(as_bias, 4),
                "valid_targets": int(np.sum(mask[as_idx]))
            },
            "bay_of_bengal": {
                "rmse": round(bob_rmse, 4),
                "mae": round(bob_mae, 4),
                "bias": round(bob_bias, 4),
                "valid_targets": int(np.sum(mask[bob_idx]))
            }
        },
        "per_depth": per_depth
    }


def extract_zarr_split(zarr_prefix, max_days=None):
    """Extracts flat ocean columns, ground truth target, and validity mask from processed zarr stores."""
    zarr_s = f"data/processed/real_ml_dataset_{zarr_prefix}_surface.zarr"
    zarr_t = f"data/processed/real_ml_dataset_{zarr_prefix}_target.zarr"
    
    ds_s = xr.open_zarr(zarr_s, consolidated=True)
    ds_t = xr.open_zarr(zarr_t, consolidated=True)

    times = pd.to_datetime(ds_s.time.values)
    lats = ds_s.latitude.values
    lons = ds_s.longitude.values
    n_days = len(times) if max_days is None else min(max_days, len(times))

    geo_mask = ds_t["geographic_ocean_mask"].values.astype(bool)
    depth_mask = ds_t["depth_valid_mask"].values.astype(bool)
    surf_valid = ds_s["surface_validity_mask"].values.astype(bool)
    targ_valid = ds_t["target_validity_mask"].values.astype(bool)
    surf_col_valid = np.all(surf_valid, axis=-1)
    thetao = ds_t["thetao"].values

    flat_y = []
    flat_mask = []
    flat_lats = []
    flat_lons = []

    for t_idx in range(n_days):
        valid_cells = geo_mask & surf_col_valid[t_idx]
        val_lat_i, val_lon_i = np.where(valid_cells)
        if len(val_lat_i) == 0:
            continue
        y_vals = thetao[t_idx, :, val_lat_i, val_lon_i]
        d_sub = depth_mask[:, val_lat_i, val_lon_i].T
        t_sub = targ_valid[t_idx, :, val_lat_i, val_lon_i]
        comb_mask = d_sub & t_sub & np.isfinite(y_vals)

        flat_y.append(y_vals)
        flat_mask.append(comb_mask)
        flat_lats.append(lats[val_lat_i])
        flat_lons.append(lons[val_lon_i])

    Y = np.vstack(flat_y).astype(np.float32)
    Mask = np.vstack(flat_mask).astype(bool)
    Lats = np.concatenate(flat_lats).astype(np.float32)
    Lons = np.concatenate(flat_lons).astype(np.float32)
    return Y, Mask, Lats, Lons


def main():
    print("=" * 80)
    print("EXECUTING COMPLETE FOUR-MODEL 15-DEPTH STRATIFIED EVALUATION")
    print("=" * 80)

    results_bundle = {
        "protocol": "Strict Zero-Leakage 15-Depth Evaluation Across Four Model Candidates",
        "depth_groups": {
            "surface_0_30m": {
                "depth_levels_m": [0.0, 5.0, 10.0, 20.0, 30.0],
                "depth_indices": SURFACE_INDICES,
                "oceanographic_description": "Mixed layer and epipelagic boundary directly influenced by wind stress, solar insolation, and air-sea heat fluxes"
            },
            "thermocline_50_200m": {
                "depth_levels_m": [50.0, 75.0, 100.0, 125.0, 150.0, 200.0],
                "depth_indices": THERMOCLINE_INDICES,
                "oceanographic_description": "Permanent and seasonal pycnocline/thermocline characterised by severe vertical temperature gradients, internal wave heaving, and remote planetary wave propagation"
            },
            "deep_300_1000m": {
                "depth_levels_m": [300.0, 500.0, 700.0, 1000.0],
                "depth_indices": DEEP_INDICES,
                "oceanographic_description": "Mesopelagic zone characterised by stable stratification, near-monotonic vertical cooling, and weak surface coupling"
            }
        },
        "regions": {
            "arabian_sea": "5.0°N–25.0°N, 45.0°E–77.0°E",
            "bay_of_bengal": "5.0°N–25.0°N, 80.0°E–100.0°E"
        },
        "horizons": {}
    }

    # -------------------------------------------------------------
    # 1. 2020 Test Split
    # -------------------------------------------------------------
    print("\n--- 1. Processing 2020 Frozen Test Partition (53 Days) ---")
    dataset_2020 = load_tabular_dataset(build_context=False)
    test_2020 = dataset_2020["test"]
    y_true_2020 = test_2020["Y"]
    mask_2020 = test_2020["mask"]
    lats_2020 = test_2020["lat"]
    lons_2020 = test_2020["lon"]

    pred_files_2020 = {
        "B8": "results/exploratory/b8_test_predictions.npy",
        "B10": "results/exploratory/b10_test_predictions.npy",
        "Hybrid_D1": "results/exploratory/hybrid_candidate_d1_test_predictions.npy",
        "B11": "results/exploratory/b11_test_predictions.npy"
    }

    res_2020 = {}
    for m_name, p_file in pred_files_2020.items():
        print(f"  Evaluating {m_name} on 2020 Test...")
        preds = np.load(p_file)
        m_eval = evaluate_model_metrics(y_true_2020, preds, mask_2020, lats_2020, lons_2020)
        m_eval["prediction_file"] = p_file
        m_eval["prediction_sha256"] = sha256_file(p_file)
        res_2020[m_name] = m_eval

    results_bundle["horizons"]["2020_test"] = {
        "description": "2020 Frozen Test Partition (53 calendar days, 9 Nov – 31 Dec 2020)",
        "days_count": 53,
        "column_samples_count": len(y_true_2020),
        "total_valid_targets": int(np.sum(mask_2020)),
        "models": res_2020
    }

    # -------------------------------------------------------------
    # 2. 2019 Evaluation A
    # -------------------------------------------------------------
    print("\n--- 2. Processing 2019 Evaluation A (252 Days) ---")
    y_true_2019, mask_2019, lats_2019, lons_2019 = extract_zarr_split("2019_evalA")
    pred_files_2019 = {
        "B8": "results/2019/predictions/b8_evaluation_a_predictions.npy",
        "B10": "results/2019/predictions/b10_evaluation_a_predictions.npy",
        "Hybrid_D1": "results/2019/predictions/hybrid_d1_evaluation_a_predictions.npy",
        "B11": "results/2019/predictions/b11_evaluation_a_predictions.npy"
    }

    res_2019 = {}
    for m_name, p_file in pred_files_2019.items():
        print(f"  Evaluating {m_name} on 2019 Eval A...")
        preds = np.load(p_file)
        m_eval = evaluate_model_metrics(y_true_2019, preds, mask_2019, lats_2019, lons_2019)
        m_eval["prediction_file"] = p_file
        m_eval["prediction_sha256"] = sha256_file(p_file)
        res_2019[m_name] = m_eval

    results_bundle["horizons"]["2019_evalA"] = {
        "description": "2019 Evaluation A (252 calendar-matched days, 1 Jan – 9 Sep 2019)",
        "days_count": 252,
        "column_samples_count": len(y_true_2019),
        "total_valid_targets": int(np.sum(mask_2019)),
        "models": res_2019
    }

    # -------------------------------------------------------------
    # 3. 2021 Evaluation A
    # -------------------------------------------------------------
    print("\n--- 3. Processing 2021 Evaluation A (252 Days) ---")
    y_true_2021a, mask_2021a, lats_2021a, lons_2021a = extract_zarr_split("2021_evalA")
    pred_files_2021a = {
        "B8": "results/2021/predictions/b8_evaluation_a_predictions.npy",
        "B10": "results/2021/predictions/b10_evaluation_a_predictions.npy",
        "Hybrid_D1": "results/2021/predictions/hybrid_d1_evaluation_a_predictions.npy",
        "B11": "results/2021/predictions/b11_evaluation_a_predictions.npy"
    }

    res_2021a = {}
    for m_name, p_file in pred_files_2021a.items():
        print(f"  Evaluating {m_name} on 2021 Eval A...")
        preds = np.load(p_file)
        m_eval = evaluate_model_metrics(y_true_2021a, preds, mask_2021a, lats_2021a, lons_2021a)
        m_eval["prediction_file"] = p_file
        m_eval["prediction_sha256"] = sha256_file(p_file)
        res_2021a[m_name] = m_eval

    results_bundle["horizons"]["2021_evalA"] = {
        "description": "2021 Evaluation A (252 calendar-matched days, 1 Jan – 9 Sep 2021)",
        "days_count": 252,
        "column_samples_count": len(y_true_2021a),
        "total_valid_targets": int(np.sum(mask_2021a)),
        "models": res_2021a
    }

    # -------------------------------------------------------------
    # 4. 2021 Evaluation B (Full Year)
    # -------------------------------------------------------------
    print("\n--- 4. Processing 2021 Evaluation B / Full Year (365 Days) ---")
    y_true_2021b, mask_2021b, lats_2021b, lons_2021b = extract_zarr_split("2021_full_year")
    pred_files_2021b = {
        "B8": "results/2021/predictions/b8_evaluation_b_predictions.npy",
        "B10": "results/2021/predictions/b10_evaluation_b_predictions.npy",
        "Hybrid_D1": "results/2021/predictions/hybrid_d1_evaluation_b_predictions.npy",
        "B11": "results/2021/predictions/b11_evaluation_b_predictions.npy"
    }

    res_2021b = {}
    for m_name, p_file in pred_files_2021b.items():
        print(f"  Evaluating {m_name} on 2021 Eval B (Full Year)...")
        preds = np.load(p_file)
        m_eval = evaluate_model_metrics(y_true_2021b, preds, mask_2021b, lats_2021b, lons_2021b)
        m_eval["prediction_file"] = p_file
        m_eval["prediction_sha256"] = sha256_file(p_file)
        res_2021b[m_name] = m_eval

    results_bundle["horizons"]["2021_full_year"] = {
        "description": "2021 Evaluation B (365 full-year calendar days, 1 Jan – 31 Dec 2021)",
        "days_count": 365,
        "column_samples_count": len(y_true_2021b),
        "total_valid_targets": int(np.sum(mask_2021b)),
        "models": res_2021b
    }

    # -------------------------------------------------------------
    # Save Machine-Readable Deliverable
    # -------------------------------------------------------------
    out_path = os.path.join(repo_root, "results", "exploratory", "complete_four_model_depth_comparison.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results_bundle, f, indent=2)

    print(f"\n[SUCCESS] Authoritative 15-depth comparison successfully saved to {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
