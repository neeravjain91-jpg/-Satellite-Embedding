"""
scripts/evaluate_2021_generalization.py
Leakage-Safe Out-of-Year Generalization Evaluation Pipeline on Year 2021 Data
Domain: North Indian Ocean (5.00°N–30.00°N, 45.00°E–105.00°E, 0.25° grid, 15 canonical depths: 0–1000m)
Evaluation A: Primary calendar-matched period (1 Jan 2021 to 9 Sep 2021, 252 days)
Evaluation B: Full available 2021 calendar year (1 Jan 2021 to 31 Dec 2021, 365 days)

Strict Zero-Data-Leakage Protocol:
- Normalization parameters loaded strictly from data/metadata/tabular_scaler_stats.json (2020 Days 0–252)
- Climatological background loaded strictly from results/exploratory/b9_train_climatology.npz (2020 Days 0–252)
- Zero retraining, zero recalibration, zero test-time adaptation on 2021 data.
- Frozen candidate models: Certified B8, Exploratory B10, Locked Hybrid D1, Exploratory B11.
- Paired 7-day spatiotemporal block bootstrap (1,000 resamples, seed=42) with finite-resolution significance reporting.
"""

import os
import sys
import json
import time
import hashlib
import numpy as np
import pandas as pd
import xarray as xr
import torch
from sklearn.metrics import confusion_matrix, cohen_kappa_score, f1_score

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import (
    CANONICAL_LATS, CANONICAL_LONS, CANONICAL_DEPTHS, CANONICAL_FEATURES, REGIONAL_BOUNDS
)
from preprocessing.spatial_temporal_context import build_spatiotemporal_cubes, _lat_lon_to_grid_indices
from models.baselines import SpatiotemporalEmbeddingNet
from models.b11_dual_branch import B11_DualBranchNet
from scripts.evaluate_confusion_matrix import REGIME_BINS, REGIME_LABELS


def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_inversion_rate(y_pred, mask, d_start=7, d_end=14):
    """Computes vertical temperature inversion rate (% of adjacent pairs where theta[d+1] > theta[d])."""
    total_pairs = 0
    inversion_pairs = 0
    for d in range(d_start, d_end):
        pair_mask = mask[:, d] & mask[:, d + 1]
        n_p = int(np.sum(pair_mask))
        if n_p > 0:
            inv = np.sum(y_pred[pair_mask, d + 1] > y_pred[pair_mask, d])
            total_pairs += n_p
            inversion_pairs += int(inv)
    return float(inversion_pairs / total_pairs * 100.0) if total_pairs > 0 else 0.0


def compute_interface_continuity(y_pred, y_clim, mask, d_shallow=4, d_deep=5):
    """Computes interface continuity metrics across the 30m / 50m transition."""
    pair_mask = mask[:, d_shallow] & mask[:, d_deep]
    if not np.any(pair_mask):
        return {"step_bias": 0.0, "step_rmse": 0.0, "interface_inversion_pct": 0.0}
    pred_step = y_pred[pair_mask, d_deep] - y_pred[pair_mask, d_shallow]
    clim_step = y_clim[pair_mask, d_deep] - y_clim[pair_mask, d_shallow]
    step_diff = pred_step - clim_step
    interface_inv = np.sum(pred_step > 0.0)
    inv_pct = float(interface_inv / len(pred_step) * 100.0)
    return {
        "step_bias": float(np.mean(step_diff)),
        "step_rmse": float(np.sqrt(np.mean(step_diff ** 2))),
        "interface_inversion_pct": inv_pct
    }


def compute_authoritative_metrics(y_true, y_pred, mask, y_clim, lats, lons, time_indices, seed=42):
    """Computes exhaustive suite of evaluation metrics matching canonical benchmark definitions."""
    # 1. Depth-wise metrics
    depth_rmses = []
    depth_maes = []
    depth_biases = []
    for d in range(15):
        m = mask[:, d]
        if np.any(m):
            diff = y_pred[m, d] - y_true[m, d]
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            mae = float(np.mean(np.abs(diff)))
            bias = float(np.mean(diff))
        else:
            rmse, mae, bias = 0.0, 0.0, 0.0
        depth_rmses.append(rmse)
        depth_maes.append(mae)
        depth_biases.append(bias)

    overall_unweighted_rmse = float(np.mean(depth_rmses))
    overall_unweighted_mae = float(np.mean(depth_maes))
    overall_unweighted_bias = float(np.mean(depth_biases))

    # Pooled RMSE across all valid entries
    all_diff = y_pred[mask] - y_true[mask]
    pooled_rmse = float(np.sqrt(np.mean(all_diff ** 2)))
    pooled_mae = float(np.mean(np.abs(all_diff)))
    pooled_bias = float(np.mean(all_diff))

    # Strata RMSEs
    # Surface: levels 0..3 (0m, 5m, 10m, 20m)
    surf_mask = mask[:, 0:4]
    surf_diff = y_pred[:, 0:4][surf_mask] - y_true[:, 0:4][surf_mask]
    surface_rmse = float(np.sqrt(np.mean(surf_diff ** 2))) if len(surf_diff) > 0 else 0.0

    # Thermocline: levels 5..9 (50m, 75m, 100m, 125m, 150m)
    therm_mask = mask[:, 5:10]
    therm_diff = y_pred[:, 5:10][therm_mask] - y_true[:, 5:10][therm_mask]
    thermocline_rmse = float(np.sqrt(np.mean(therm_diff ** 2))) if len(therm_diff) > 0 else 0.0

    # Deep ocean: levels 10..14 (200m, 300m, 500m, 700m, 1000m)
    deep_mask = mask[:, 10:15]
    deep_diff = y_pred[:, 10:15][deep_mask] - y_true[:, 10:15][deep_mask]
    deep_rmse = float(np.sqrt(np.mean(deep_diff ** 2))) if len(deep_diff) > 0 else 0.0

    # Inversions and continuity
    deep_inv_pct = compute_inversion_rate(y_pred, mask, d_start=7, d_end=14)
    interface_cont = compute_interface_continuity(y_pred, y_clim, mask, d_shallow=4, d_deep=5)

    # Regional stratification
    # Arabian Sea: lat 5..25, lon 45..77
    as_mask = (lats >= 5.0) & (lats <= 25.0) & (lons >= 45.0) & (lons <= 77.0)
    # Bay of Bengal: lat 5..23, lon 80..100
    bob_mask = (lats >= 5.0) & (lats <= 23.0) & (lons >= 80.0) & (lons <= 100.0)

    as_diff = y_pred[as_mask][mask[as_mask]] - y_true[as_mask][mask[as_mask]]
    as_rmse = float(np.sqrt(np.mean(as_diff ** 2))) if len(as_diff) > 0 else 0.0

    bob_diff = y_pred[bob_mask][mask[bob_mask]] - y_true[bob_mask][mask[bob_mask]]
    bob_rmse = float(np.sqrt(np.mean(bob_diff ** 2))) if len(bob_diff) > 0 else 0.0

    # Thermal Regime classification (6 regimes)
    y_true_flat = y_true[mask]
    y_pred_flat = y_pred[mask]
    true_bins = np.digitize(y_true_flat, bins=REGIME_BINS) - 1
    true_bins = np.clip(true_bins, 0, len(REGIME_LABELS) - 1)
    pred_bins = np.digitize(y_pred_flat, bins=REGIME_BINS) - 1
    pred_bins = np.clip(pred_bins, 0, len(REGIME_LABELS) - 1)

    cm = confusion_matrix(true_bins, pred_bins, labels=list(range(len(REGIME_LABELS))))
    exact_acc = float(np.sum(np.diag(cm)) / np.sum(cm) * 100.0)
    bin_diff = np.abs(true_bins - pred_bins)
    within_1 = float(np.mean(bin_diff <= 1) * 100.0)
    severe_outliers = int(np.sum(bin_diff >= 2))
    severe_outliers_pct = float(np.mean(bin_diff >= 2) * 100.0)
    kappa = float(cohen_kappa_score(true_bins, pred_bins))
    macro_f1 = float(f1_score(true_bins, pred_bins, average="macro"))

    # Per-regime classification breakdown
    regime_breakdown = {}
    for r_idx, r_label in enumerate(REGIME_LABELS):
        r_mask = (true_bins == r_idx)
        n_r = int(np.sum(r_mask))
        if n_r > 0:
            r_acc = float(np.mean(pred_bins[r_mask] == r_idx) * 100.0)
            r_rmse = float(np.sqrt(np.mean((y_pred_flat[r_mask] - y_true_flat[r_mask]) ** 2)))
            r_bias = float(np.mean(y_pred_flat[r_mask] - y_true_flat[r_mask]))
        else:
            r_acc, r_rmse, r_bias = 0.0, 0.0, 0.0
        regime_breakdown[r_label] = {
            "sample_count": n_r,
            "accuracy_pct": round(r_acc, 2),
            "rmse": round(r_rmse, 4),
            "bias": round(r_bias, 4)
        }

    return {
        "overall_unweighted_rmse": round(overall_unweighted_rmse, 4),
        "overall_unweighted_mae": round(overall_unweighted_mae, 4),
        "overall_unweighted_bias": round(overall_unweighted_bias, 4),
        "pooled_rmse": round(pooled_rmse, 4),
        "pooled_mae": round(pooled_mae, 4),
        "pooled_bias": round(pooled_bias, 4),
        "surface_rmse_0_30m": round(surface_rmse, 4),
        "thermocline_rmse_50_200m": round(thermocline_rmse, 4),
        "deep_rmse_300_1000m": round(deep_rmse, 4),
        "deep_inversion_pct": round(deep_inv_pct, 4),
        "interface_continuity": {
            "step_bias": round(interface_cont["step_bias"], 4),
            "step_rmse": round(interface_cont["step_rmse"], 4),
            "interface_inversion_pct": round(interface_cont["interface_inversion_pct"], 2)
        },
        "regional_rmse": {
            "arabian_sea": round(as_rmse, 4),
            "bay_of_bengal": round(bob_rmse, 4)
        },
        "depth_wise_rmse": [round(r, 4) for r in depth_rmses],
        "depth_wise_mae": [round(m, 4) for m in depth_maes],
        "depth_wise_bias": [round(b, 4) for b in depth_biases],
        "thermal_regimes": {
            "confusion_matrix": cm.tolist(),
            "exact_accuracy_pct": round(exact_acc, 2),
            "within_1_bin_pct": round(within_1, 2),
            "severe_outliers_count": severe_outliers,
            "severe_outliers_pct": round(severe_outliers_pct, 4),
            "cohen_kappa": round(kappa, 4),
            "macro_f1": round(macro_f1, 4),
            "per_regime_breakdown": regime_breakdown
        }
    }


def compute_paired_block_bootstrap(y_true, pred_cand, pred_b8, mask, time_indices,
                                   n_bootstraps=1000, block_size_days=7, seed=42):
    """
    Computes 1,000 paired 7-day spatiotemporal block bootstrap resamples comparing candidate model vs B8.
    Precomputes daily sum of squared errors (SSE) and valid counts per depth level,
    enabling exact, vectorized aggregation across sampled time blocks.
    Reports empirical significance bounded by finite resolution (p < 0.001 if 0/1000 exceedances).
    """
    np.random.seed(seed)
    unique_days = np.unique(time_indices)
    n_days = len(unique_days)
    day_map = {d: idx for idx, d in enumerate(unique_days)}
    mapped_time = np.array([day_map[d] for d in time_indices], dtype=np.int32)

    print(f"Precomputing daily SSE matrices across {n_days} days for vector bootstrap...")
    cand_diff_sq = np.where(mask, (pred_cand - y_true) ** 2, 0.0)
    b8_diff_sq = np.where(mask, (pred_b8 - y_true) ** 2, 0.0)
    mask_int = mask.astype(np.int64)

    cand_daily_sse = np.zeros((n_days, 15), dtype=np.float64)
    b8_daily_sse = np.zeros((n_days, 15), dtype=np.float64)
    daily_count = np.zeros((n_days, 15), dtype=np.int64)

    for d_idx in range(n_days):
        t_sel = (mapped_time == d_idx)
        if np.any(t_sel):
            cand_daily_sse[d_idx] = np.sum(cand_diff_sq[t_sel], axis=0)
            b8_daily_sse[d_idx] = np.sum(b8_diff_sq[t_sel], axis=0)
            daily_count[d_idx] = np.sum(mask_int[t_sel], axis=0)

    # Group days into 7-day blocks
    blocks = []
    for i in range(0, n_days, block_size_days):
        blocks.append(list(range(i, min(i + block_size_days, n_days))))
    n_blocks = len(blocks)

    diff_rmses = []
    print(f"Executing {n_bootstraps} paired block bootstrap resamples (block size = {block_size_days} days)...")
    for b in range(n_bootstraps):
        sampled_block_indices = np.random.choice(n_blocks, size=n_blocks, replace=True)
        sampled_day_indices = [day for blk_idx in sampled_block_indices for day in blocks[blk_idx]]

        cand_sse_sum = np.sum(cand_daily_sse[sampled_day_indices], axis=0)
        b8_sse_sum = np.sum(b8_daily_sse[sampled_day_indices], axis=0)
        count_sum = np.sum(daily_count[sampled_day_indices], axis=0)

        cand_d_rmse = np.sqrt(cand_sse_sum / np.maximum(count_sum, 1))
        b8_d_rmse = np.sqrt(b8_sse_sum / np.maximum(count_sum, 1))

        cand_rmse = np.mean(cand_d_rmse)
        b8_rmse = np.mean(b8_d_rmse)
        diff_rmses.append(cand_rmse - b8_rmse)

    diff_arr = np.array(diff_rmses)
    mean_diff = float(np.mean(diff_arr))
    ci_lower = float(np.percentile(diff_arr, 2.5))
    ci_upper = float(np.percentile(diff_arr, 97.5))
    
    # Non-parametric two-sided empirical p-value
    n_exceed_pos = int(np.sum(diff_arr >= 0))
    n_exceed_neg = int(np.sum(diff_arr <= 0))
    p_val_raw = float(2.0 * min(n_exceed_neg, n_exceed_pos) / n_bootstraps)
    p_val = min(1.0, p_val_raw)

    p_display = "< 0.001" if p_val < 0.001 else f"{p_val:.4f}"

    return {
        "n_bootstraps": n_bootstraps,
        "block_size_days": block_size_days,
        "mean_difference_rmse": round(mean_diff, 4),
        "ci_95_lower": round(ci_lower, 4),
        "ci_95_upper": round(ci_upper, 4),
        "p_value_raw": round(p_val, 6),
        "p_value_display": p_display,
        "empirical_exceedances": min(n_exceed_neg, n_exceed_pos),
        "is_statistically_significant": bool(p_val < 0.05)
    }


def load_scaler_and_climatology():
    """Loads frozen 2020 scaler statistics and spatial-depth climatology."""
    scaler_path = os.path.join(repo_root, "data", "metadata", "tabular_scaler_stats.json")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Missing frozen tabular scaler: {scaler_path}")
    with open(scaler_path, "r") as f:
        scaler = json.load(f)

    clim_path = os.path.join(repo_root, "results", "exploratory", "b9_train_climatology.npz")
    if not os.path.exists(clim_path):
        raise FileNotFoundError(f"Missing frozen 2020 training climatology: {clim_path}")
    clim_data = np.load(clim_path)
    grid_clim_3d = clim_data["grid_clim_3d"]  # [101, 241, 15]

    return scaler, grid_clim_3d


def assemble_2021_evaluation_data(start_date="2021-01-01", end_date="2021-09-09", mode="2021_evalA"):
    """
    Assembles raw 2021 observations into standard format and extracts flat columns & spatiotemporal cubes.
    """
    zarr_surf = os.path.join(repo_root, "data", "processed", f"real_ml_dataset_{mode}_surface.zarr")
    zarr_targ = os.path.join(repo_root, "data", "processed", f"real_ml_dataset_{mode}_target.zarr")

    if not (os.path.exists(zarr_surf) and os.path.exists(zarr_targ)):
        print(f"\n[HARMONIZATION] Assembling 2021 dataset for mode {mode} ({start_date} to {end_date})...")
        from scripts.harmonize_and_validate import execute_real_harmonization
        execute_real_harmonization(start_date=start_date, end_date=end_date, mode=mode)

    print(f"\n[LOADING] Opening Zarr stores: {zarr_surf} and {zarr_targ}...")
    ds_s = xr.open_zarr(zarr_surf, consolidated=True)
    ds_t = xr.open_zarr(zarr_targ, consolidated=True)

    times = pd.to_datetime(ds_s.time.values)
    lats = ds_s.latitude.values
    lons = ds_s.longitude.values
    n_days = len(times)

    print(f"Loaded {n_days} daily steps from {times[0].strftime('%Y-%m-%d')} to {times[-1].strftime('%Y-%m-%d')}.")

    # Load masks
    geo_mask = ds_t["geographic_ocean_mask"].values.astype(bool)      # [101, 241]
    depth_mask = ds_t["depth_valid_mask"].values.astype(bool)         # [15, 101, 241]
    surf_valid = ds_s["surface_validity_mask"].values.astype(bool)     # [T, 101, 241, 7]
    targ_valid = ds_t["target_validity_mask"].values.astype(bool)     # [T, 15, 101, 241]

    # All 7 surface features must be valid
    surf_col_valid = np.all(surf_valid, axis=-1)                      # [T, 101, 241]

    # Raw surface features and targets
    surf_features = ds_s["surface_features"].values                    # [T, 101, 241, 7]
    thetao = ds_t["thetao"].values                                    # [T, 15, 101, 241]

    # Load frozen scaler and climatology
    scaler, grid_clim_3d = load_scaler_and_climatology()
    mean_vec = np.array(scaler["mean"], dtype=np.float32)
    std_vec = np.array(scaler["std"], dtype=np.float32)

    # Normalize gridded surface features for spatiotemporal cube extraction
    surf_norm_grid = (surf_features - mean_vec[np.newaxis, np.newaxis, np.newaxis, :]) / std_vec[np.newaxis, np.newaxis, np.newaxis, :]

    print(f"Extracting valid ocean columns across {n_days} days...")
    flat_x = []
    flat_y = []
    flat_mask = []
    flat_clim = []
    flat_lats = []
    flat_lons = []
    flat_time_indices = []
    flat_timestamps = []

    ocean_lat_idx, ocean_lon_idx = np.where(geo_mask)
    n_ocean_cells = len(ocean_lat_idx)
    print(f"Total geographic ocean cells: {n_ocean_cells}")

    for t_idx, dt in enumerate(times):
        dt_str = dt.strftime("%Y-%m-%d")
        t_surf_ok = surf_col_valid[t_idx] # [101, 241]
        t_targ_ok = targ_valid[t_idx]     # [15, 101, 241]
        t_thetao = thetao[t_idx]          # [15, 101, 241]
        t_surf = surf_features[t_idx]     # [101, 241, 7]

        # For all ocean cells
        valid_cells = geo_mask & t_surf_ok
        val_lat_i, val_lon_i = np.where(valid_cells)
        n_val = len(val_lat_i)
        if n_val == 0:
            continue

        # Extract features [n_val, 7]
        x_vals = t_surf[val_lat_i, val_lon_i, :]
        # Extract targets [n_val, 15]
        y_vals = t_thetao[:, val_lat_i, val_lon_i].T
        # Target mask [n_val, 15]
        d_mask_sub = depth_mask[:, val_lat_i, val_lon_i].T
        t_mask_sub = t_targ_ok[:, val_lat_i, val_lon_i].T
        comb_mask = d_mask_sub & t_mask_sub & np.isfinite(y_vals)

        # Climatology prior [n_val, 15]
        c_vals = grid_clim_3d[val_lat_i, val_lon_i, :]

        lat_coords = lats[val_lat_i]
        lon_coords = lons[val_lon_i]

        flat_x.append(x_vals)
        flat_y.append(y_vals)
        flat_mask.append(comb_mask)
        flat_clim.append(c_vals)
        flat_lats.append(lat_coords)
        flat_lons.append(lon_coords)
        flat_time_indices.append(np.full(n_val, t_idx, dtype=np.int32))
        flat_timestamps.extend([dt_str] * n_val)

    X = np.vstack(flat_x).astype(np.float32)
    Y = np.vstack(flat_y).astype(np.float32)
    Mask = np.vstack(flat_mask).astype(bool)
    Y_clim = np.vstack(flat_clim).astype(np.float32)
    lats_arr = np.concatenate(flat_lats).astype(np.float32)
    lons_arr = np.concatenate(flat_lons).astype(np.float32)
    time_idx_arr = np.concatenate(flat_time_indices).astype(np.int32)

    print(f"Assembled dataset: {len(X):,} total column samples.")

    # Prepare padded surface grid and indices for streaming spatiotemporal cube extraction
    pad = 1
    surf_padded = np.pad(
        surf_norm_grid,
        ((0, 0), (pad, pad), (pad, pad), (0, 0)),
        mode="edge"
    )
    lat_indices, lon_indices = _lat_lon_to_grid_indices(lats_arr, lons_arr)

    return {
        "surf_padded": surf_padded,
        "lat_indices_padded": lat_indices + pad,
        "lon_indices_padded": lon_indices + pad,
        "Y": Y,
        "mask": Mask,
        "Y_clim": Y_clim,
        "lat": lats_arr,
        "lon": lons_arr,
        "time_idx": time_idx_arr,
        "timestamps": flat_timestamps,
        "n_samples": len(X),
        "n_days": n_days,
        "start_date": start_date,
        "end_date": end_date
    }


def run_blind_inference_and_evaluation(data_dict, period_name="Evaluation_A", output_dir="results/2021"):
    """
    Runs streaming blind inference for B8, B10, B11, and Hybrid D1, saves prediction arrays,
    and computes full authoritative metric suite with paired block bootstrap.
    """
    os.makedirs(os.path.join(output_dir, "predictions"), exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n" + "=" * 80)
    print(f"RUNNING BLIND INFERENCE AND EVALUATION: {period_name.upper()} (Device: {device})")
    print(f"Period: {data_dict['start_date']} to {data_dict['end_date']} ({data_dict['n_days']} days)")
    print(f"Total evaluated column samples: {data_dict['n_samples']:,}")
    print("=" * 80)

    b8_ckpt_path = os.path.join(repo_root, "results", "exploratory", "b8_checkpoint.pt")
    b10_ckpt_path = os.path.join(repo_root, "results", "exploratory", "b10_checkpoint.pt")
    locked_cfg_path = os.path.join(repo_root, "results", "exploratory", "hybrid_d1_locked_config.json")
    b11_ckpt_path = os.path.join(repo_root, "results", "exploratory", "b11_checkpoint.pt")

    b8_pred_path = os.path.join(output_dir, "predictions", f"b8_{period_name.lower()}_predictions.npy")
    b10_pred_path = os.path.join(output_dir, "predictions", f"b10_{period_name.lower()}_predictions.npy")
    hybrid_pred_path = os.path.join(output_dir, "predictions", f"hybrid_d1_{period_name.lower()}_predictions.npy")
    b11_pred_path = os.path.join(output_dir, "predictions", f"b11_{period_name.lower()}_predictions.npy")

    if (os.path.exists(b8_pred_path) and os.path.exists(b10_pred_path) and 
        os.path.exists(hybrid_pred_path) and os.path.exists(b11_pred_path)):
        print("\n[REUSE] Verified existing prediction arrays on disk. Loading cached predictions...")
        Y_pred_b8 = np.load(b8_pred_path)
        b8_pred_sha = sha256_file(b8_pred_path)
        print(f"Loaded B8 predictions: {b8_pred_path} (SHA-256: {b8_pred_sha})")

        Y_pred_b10 = np.load(b10_pred_path)
        b10_pred_sha = sha256_file(b10_pred_path)
        print(f"Loaded B10 predictions: {b10_pred_path} (SHA-256: {b10_pred_sha})")

        Y_pred_hybrid = np.load(hybrid_pred_path)
        hybrid_pred_sha = sha256_file(hybrid_pred_path)
        print(f"Loaded Hybrid D1 predictions: {hybrid_pred_path} (SHA-256: {hybrid_pred_sha})")

        Y_pred_b11 = np.load(b11_pred_path)
        b11_pred_sha = sha256_file(b11_pred_path)
        print(f"Loaded B11 predictions: {b11_pred_path} (SHA-256: {b11_pred_sha})")
    else:
        # 1. Load certified B8 checkpoint
        print(f"\nLoading certified B8 checkpoint: {b8_ckpt_path} (SHA: {sha256_file(b8_ckpt_path)[:16]}...)")
        net_b8 = SpatiotemporalEmbeddingNet(in_channels=7, patch_size=3, window_size=5, embed_dim=128, out_features=15).to(device)
        net_b8.load_state_dict(torch.load(b8_ckpt_path, map_location=device))
        net_b8.eval()

        # 2. Load B10 checkpoint
        print(f"Loading B10 checkpoint: {b10_ckpt_path} (SHA: {sha256_file(b10_ckpt_path)[:16]}...)")
        net_b10 = SpatiotemporalEmbeddingNet(in_channels=7, patch_size=3, window_size=5, embed_dim=128, out_features=15).to(device)
        net_b10.load_state_dict(torch.load(b10_ckpt_path, map_location=device))
        net_b10.eval()

        # 3. Load locked Hybrid D1 config
        print(f"Loading locked Hybrid D1 configuration: {locked_cfg_path}")
        with open(locked_cfg_path, "r") as f:
            locked_cfg = json.load(f)
        if "blending_schedule" in locked_cfg:
            alpha_schedule = np.array([item["alpha"] for item in locked_cfg["blending_schedule"]], dtype=np.float32)
        elif "schedule" in locked_cfg and "weights" in locked_cfg["schedule"]:
            alpha_schedule = np.array(locked_cfg["schedule"]["weights"], dtype=np.float32)
        else:
            raise KeyError("Could not find blending schedule in hybrid_d1_locked_config.json")
        print(f"Locked alpha schedule: {alpha_schedule}")

        # 4. Load B11 checkpoint
        print(f"Loading B11 checkpoint: {b11_ckpt_path} (SHA: {sha256_file(b11_ckpt_path)[:16]}...)")
        net_b11 = B11_DualBranchNet(in_channels=7, patch_size=3, window_size=5, embed_dim=128, mode="direct_split").to(device)
        net_b11.load_state_dict(torch.load(b11_ckpt_path, map_location=device))
        net_b11.eval()

        # Streaming joint blind inference across all models in memory-efficient batches
        pad = 1
        window_size = 5
        surf_padded = data_dict["surf_padded"]
        t_arr = data_dict["time_idx"]
        li_arr = data_dict["lat_indices_padded"]
        lo_arr = data_dict["lon_indices_padded"]
        y_clim_arr = data_dict["Y_clim"]
        N = data_dict["n_samples"]
        batch_size = 4096

        b8_preds = []
        b10_preds = []
        b11_preds = []

        print(f"\nRunning streaming blind inference across {N:,} samples in batches of {batch_size}...")
        start_inf = time.time()
        with torch.no_grad():
            for i in range(0, N, batch_size):
                if i > 0 and (i % (batch_size * 25) == 0 or i + batch_size >= N):
                    pct = min(100.0, (i + batch_size) / N * 100.0)
                    elapsed = time.time() - start_inf
                    print(f"  Processed {min(i + batch_size, N):,} / {N:,} samples ({pct:.1f}%) in {elapsed:.1f}s...")
                i_end = min(i + batch_size, N)
                B_cur = i_end - i
                b_t = t_arr[i:i_end]
                b_li = li_arr[i:i_end]
                b_lo = lo_arr[i:i_end]

                # Construct batch spatiotemporal cubes [B_cur, 5, 7, 3, 3]
                b_cubes = np.empty((B_cur, window_size, 7, 3, 3), dtype=np.float32)
                for w in range(window_size):
                    day_offset = np.maximum(b_t - (window_size - 1 - w), 0)
                    for dy in range(3):
                        for dx in range(3):
                            b_cubes[:, w, :, dy, dx] = surf_padded[day_offset, b_li + dy - pad, b_lo + dx - pad, :]

                bx = torch.from_numpy(np.nan_to_num(b_cubes, nan=0.0)).to(device)
                by_c = torch.from_numpy(y_clim_arr[i:i_end]).to(device)

                # B8 forward
                pred_b8 = net_b8(bx).cpu().numpy()
                b8_preds.append(pred_b8)

                # B10 forward (residual)
                delta_b10 = net_b10(bx).cpu().numpy()
                pred_b10 = y_clim_arr[i:i_end] + delta_b10
                b10_preds.append(pred_b10)

                # B11 forward
                pred_b11, _ = net_b11(bx, by_c)
                b11_preds.append(pred_b11.cpu().numpy())

        Y_pred_b8 = np.vstack(b8_preds).astype(np.float32)
        np.save(b8_pred_path, Y_pred_b8)
        b8_pred_sha = sha256_file(b8_pred_path)
        print(f"\nSaved B8 predictions to {b8_pred_path} (SHA-256: {b8_pred_sha})")

        Y_pred_b10 = np.vstack(b10_preds).astype(np.float32)
        np.save(b10_pred_path, Y_pred_b10)
        b10_pred_sha = sha256_file(b10_pred_path)
        print(f"Saved B10 predictions to {b10_pred_path} (SHA-256: {b10_pred_sha})")

        # Reconstruct Hybrid D1
        Y_pred_hybrid = ((1.0 - alpha_schedule) * Y_pred_b8 + alpha_schedule * Y_pred_b10).astype(np.float32)
        np.save(hybrid_pred_path, Y_pred_hybrid)
        hybrid_pred_sha = sha256_file(hybrid_pred_path)
        print(f"Saved Hybrid D1 predictions to {hybrid_pred_path} (SHA-256: {hybrid_pred_sha})")

        Y_pred_b11 = np.vstack(b11_preds).astype(np.float32)
        np.save(b11_pred_path, Y_pred_b11)
        b11_pred_sha = sha256_file(b11_pred_path)
        print(f"Saved B11 predictions to {b11_pred_path} (SHA-256: {b11_pred_sha})")

    # -------------------------------------------------------------
    # 5. Authoritative Metrics Computation
    # -------------------------------------------------------------
    models_to_evaluate = [
        ("B1_Climatology", "B1 2020 Spatial-Depth Climatology Prior", data_dict["Y_clim"], None),
        ("B8", "B8 Certified Spatiotemporal Embedding", Y_pred_b8, b8_pred_sha),
        ("B10", "B10 Depth-Aware Monotonic Residual Model", Y_pred_b10, b10_pred_sha),
        ("Hybrid_D1", "Hybrid D1 Depth-Blended Ensemble", Y_pred_hybrid, hybrid_pred_sha),
        ("B11", "B11 Unified Dual-Branch Model", Y_pred_b11, b11_pred_sha)
    ]

    all_metrics = {}
    print("\n" + "=" * 80)
    print("COMPUTING COMPREHENSIVE STANDARDIZED EVALUATION METRICS")
    print("=" * 80)

    for m_id, m_name, preds, sha in models_to_evaluate:
        print(f"\nEvaluating {m_id} ({m_name})...")
        m_res = compute_authoritative_metrics(
            y_true=data_dict["Y"],
            y_pred=preds,
            mask=data_dict["mask"],
            y_clim=data_dict["Y_clim"],
            lats=data_dict["lat"],
            lons=data_dict["lon"],
            time_indices=data_dict["time_idx"]
        )
        m_res["model_name"] = m_name
        if sha:
            m_res["prediction_sha256"] = sha
        all_metrics[m_id] = m_res

        print(f"  Overall Unweighted RMSE: {m_res['overall_unweighted_rmse']:.4f} °C")
        print(f"  Pooled RMSE:             {m_res['pooled_rmse']:.4f} °C")
        print(f"  Surface (0-30m):         {m_res['surface_rmse_0_30m']:.4f} °C")
        print(f"  Thermocline (50-200m):   {m_res['thermocline_rmse_50_200m']:.4f} °C")
        print(f"  Deep Ocean (300-1000m):  {m_res['deep_rmse_300_1000m']:.4f} °C")
        print(f"  Deep Inversion Rate:     {m_res['deep_inversion_pct']:.2f}%")
        print(f"  Regime Accuracy:         {m_res['thermal_regimes']['exact_accuracy_pct']:.2f}% (Within-1: {m_res['thermal_regimes']['within_1_bin_pct']:.2f}%)")
        print(f"  Severe Outliers:         {m_res['thermal_regimes']['severe_outliers_count']:,} ({m_res['thermal_regimes']['severe_outliers_pct']:.4f}%)")
        print(f"  Cohen's Kappa:           {m_res['thermal_regimes']['cohen_kappa']:.4f}")

    # -------------------------------------------------------------
    # 6. Paired Block Bootstrap vs Certified B8
    # -------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PAIRED 7-DAY SPATIOTEMPORAL BLOCK BOOTSTRAP RESAMPLING (1,000 resamples)")
    print("=" * 80)
    bootstrap_results = {}
    for cand_id, cand_name, preds, _ in [
        ("B10", "B10 Depth-Aware Residual", Y_pred_b10, b10_pred_sha),
        ("Hybrid_D1", "Hybrid D1 Depth Blended", Y_pred_hybrid, hybrid_pred_sha),
        ("B11", "B11 Unified Dual-Branch", Y_pred_b11, b11_pred_sha)
    ]:
        print(f"\nResampling {cand_id} vs Certified B8...")
        b_res = compute_paired_block_bootstrap(
            y_true=data_dict["Y"],
            pred_cand=preds,
            pred_b8=Y_pred_b8,
            mask=data_dict["mask"],
            time_indices=data_dict["time_idx"],
            n_bootstraps=1000,
            block_size_days=7,
            seed=42
        )
        b_res["candidate_name"] = cand_name
        bootstrap_results[cand_id] = b_res
        sig_str = "SIGNIFICANT (p < 0.05)" if b_res["is_statistically_significant"] else "NOT SIGNIFICANT"
        print(f"  Mean Delta RMSE: {b_res['mean_difference_rmse']:+.4f} °C | 95% CI: [{b_res['ci_95_lower']:+.4f}, {b_res['ci_95_upper']:+.4f}] | p = {b_res['p_value_display']} -> {sig_str}")

    # Compile final results bundle
    evaluation_bundle = {
        "metadata": {
            "evaluation_period": period_name,
            "start_date": data_dict["start_date"],
            "end_date": data_dict["end_date"],
            "days_count": data_dict["n_days"],
            "total_column_samples": data_dict["n_samples"],
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "frozen_artifacts_verified": {
                "b8_checkpoint_sha256": sha256_file(b8_ckpt_path),
                "b10_checkpoint_sha256": sha256_file(b10_ckpt_path),
                "b11_checkpoint_sha256": sha256_file(b11_ckpt_path),
                "hybrid_d1_locked_config_sha256": sha256_file(locked_cfg_path),
                "climatology_prior_sha256": sha256_file(os.path.join(repo_root, "results", "exploratory", "b9_train_climatology.npz")),
                "scaler_stats_sha256": sha256_file(os.path.join(repo_root, "data", "metadata", "tabular_scaler_stats.json"))
            }
        },
        "model_metrics": all_metrics,
        "paired_bootstrap_vs_b8": bootstrap_results
    }

    # Save machine-readable results
    results_json_path = os.path.join(output_dir, f"generalization_2021_{period_name.lower()}_results.json")
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(evaluation_bundle, f, indent=2)
    print(f"\n[COMPLETE] Machine-readable results saved to {results_json_path}")

    return evaluation_bundle


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Leakage-Safe Out-of-Year Generalization Evaluation on 2021 Data")
    parser.add_argument("--eval-period", type=str, default="evalA", choices=["evalA", "full_year"], help="Evaluation period")
    args = parser.parse_args()

    if args.eval_period == "evalA":
        data = assemble_2021_evaluation_data(start_date="2021-01-01", end_date="2021-09-09", mode="2021_evalA")
        run_blind_inference_and_evaluation(data, period_name="Evaluation_A")
    else:
        data = assemble_2021_evaluation_data(start_date="2021-01-01", end_date="2021-12-31", mode="2021_full_year")
        run_blind_inference_and_evaluation(data, period_name="Evaluation_B")
