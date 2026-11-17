"""
scripts/execute_complete_argo_validation.py
Comprehensive Observational Validation Pipeline evaluating 100% of the available quality-controlled
in-situ ARGO float profiles against GLORYS Reanalysis and all four ML models (Certified B8,
Exploratory B10, Locked Hybrid D1, Exploratory B11).

Zero subsampling (replaces the exploratory 10,000-point sample cap with full archive matching).

Evaluates:
- 2021 Evaluation A (252 days: 1 Jan to 9 Sep 2021)
- 2021 Evaluation B / Full Year (365 days: 1 Jan to 31 Dec 2021)
- 2019 Evaluation A (252 days: 1 Jan to 9 Sep 2019)

Outputs:
- results/exploratory/complete_argo_observational_validation.json
- data/processed/argo_collocated_predictions_2021_evalA_complete.csv
- data/processed/argo_collocated_predictions_2021_full_year_complete.csv
- data/processed/argo_collocated_predictions_2019_evalA_complete.csv
"""

import os
import sys
import json
import time
import hashlib
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import pearsonr

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_LATS, CANONICAL_LONS, CANONICAL_DEPTHS

CANONICAL_DEPTH_ARRAY = np.array(CANONICAL_DEPTHS, dtype=np.float64)
DEPTH_TOLERANCES = np.array([
    1.0, 1.5, 2.0, 2.5, 3.0,
    4.0, 5.0, 6.0, 7.0, 8.0, 10.0,
    15.0, 20.0, 25.0, 30.0
], dtype=np.float64)

SURFACE_INDICES = list(range(0, 5))      # 0, 5, 10, 20, 30m
THERMOCLINE_INDICES = list(range(5, 11)) # 50, 75, 100, 125, 150, 200m
DEEP_INDICES = list(range(11, 15))       # 300, 500, 700, 1000m


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(a))


def compute_paired_clustered_bootstrap(df, cand_col, ref_col, cluster_col="profile_id",
                                       n_bootstraps=1000, seed=42):
    """
    Computes paired bootstrap resampling clustered by profile or float (cluster_col).
    Resamples entire clusters with replacement to preserve vertical and spatial autocorrelation.
    """
    np.random.seed(seed)
    unique_clusters = df[cluster_col].unique()
    n_clusters = len(unique_clusters)

    # Pre-group differences by cluster
    diffs = (df[cand_col] - df[ref_col]).to_numpy()
    cluster_indices = df[cluster_col].astype("category").cat.codes.to_numpy()

    # Pre-aggregate sum of squared diffs and counts per cluster
    cluster_sse = np.bincount(cluster_indices, weights=diffs ** 2, minlength=n_clusters)
    cluster_counts = np.bincount(cluster_indices, minlength=n_clusters)

    sampled_rmses = []
    for _ in range(n_bootstraps):
        sampled_c_idx = np.random.choice(n_clusters, size=n_clusters, replace=True)
        tot_sse = np.sum(cluster_sse[sampled_c_idx])
        tot_cnt = np.sum(cluster_counts[sampled_c_idx])
        sampled_rmses.append(np.sqrt(tot_sse / max(tot_cnt, 1)))

    arr = np.array(sampled_rmses)
    return {
        "mean_rmse": float(np.mean(arr)),
        "ci_95_lower": float(np.percentile(arr, 2.5)),
        "ci_95_upper": float(np.percentile(arr, 97.5)),
        "std_rmse": float(np.std(arr))
    }


def evaluate_series_comparison(pred_vals, true_vals):
    """Computes RMSE, MAE, Bias, and Pearson R."""
    diff = pred_vals - true_vals
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))
    if len(pred_vals) > 2 and np.std(pred_vals) > 1e-6 and np.std(true_vals) > 1e-6:
        r_val = float(pearsonr(pred_vals, true_vals)[0])
    else:
        r_val = 0.0
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "bias": round(bias, 4),
        "pearson_r": round(r_val, 4)
    }


def collocate_and_evaluate(
    period_key,
    raw_argo_csv,
    zarr_surface,
    zarr_target,
    pred_files,
    out_csv_path
):
    print(f"\n{'=' * 80}")
    print(f"PROCESSING COMPLETE OBSERVATIONAL ARGO VALIDATION: {period_key}")
    print(f"{'=' * 80}")

    if not os.path.exists(raw_argo_csv):
        raise FileNotFoundError(f"Missing raw ARGO file: {raw_argo_csv}")

    print(f"Reading raw ARGO dataset: {raw_argo_csv}...")
    df_raw = pd.read_csv(raw_argo_csv)
    raw_count = len(df_raw)
    print(f"Raw observations in file: {raw_count:,}")

    # Ensure standard schema
    if "argo_id" not in df_raw.columns and "platform_number" in df_raw.columns:
        df_raw = df_raw.rename(columns={"platform_number": "argo_id"})
    if "observed_temperature" not in df_raw.columns and "temp" in df_raw.columns:
        df_raw = df_raw.rename(columns={"temp": "observed_temperature"})
    if "depth" not in df_raw.columns and "pres" in df_raw.columns:
        df_raw = df_raw.rename(columns={"pres": "depth"})
    if "quality_flag" not in df_raw.columns and "temp_qc" in df_raw.columns:
        df_raw = df_raw.rename(columns={"temp_qc": "quality_flag"})

    # Quality filter: 1=good, 2=probably good
    df_raw["quality_flag"] = pd.to_numeric(df_raw["quality_flag"], errors="coerce").fillna(1).astype(int)
    df_qc = df_raw[df_raw["quality_flag"].isin([1, 2])].copy()
    print(f"Passed quality control (QC in [1, 2]): {len(df_qc):,} ({len(df_qc)/raw_count*100:.1f}%)")

    # Time parsing
    df_qc["date"] = df_qc["time"].astype(str).str[:10]
    df_qc["month"] = df_qc["time"].astype(str).str[:7]
    df_qc["profile_id"] = df_qc["argo_id"].astype(str) + "_" + df_qc["time"].astype(str).str[:16]

    # Load Zarr
    print(f"Loading Zarr datasets: {zarr_surface} & {zarr_target}...")
    ds_s = xr.open_zarr(zarr_surface, consolidated=True)
    ds_t = xr.open_zarr(zarr_target, consolidated=True)

    dates_s = pd.to_datetime(ds_s.time.values).strftime("%Y-%m-%d").tolist()
    date_to_t = {dt: t for t, dt in enumerate(dates_s)}

    geo_mask = ds_t["geographic_ocean_mask"].values.astype(bool)      # [101, 241]
    depth_mask = ds_t["depth_valid_mask"].values.astype(bool)         # [15, 101, 241]
    surf_valid = np.all(ds_s["surface_validity_mask"].values.astype(bool), axis=-1) # [T, 101, 241]
    targ_valid = ds_t["target_validity_mask"].values.astype(bool)     # [T, 15, 101, 241]
    thetao = ds_t["thetao"].values                                    # [T, 15, 101, 241]

    T, H, W = surf_valid.shape
    grid_to_flat = np.full((T, H, W), -1, dtype=np.int32)
    flat_counter = 0
    for t in range(T):
        val = geo_mask & surf_valid[t]
        n_v = np.sum(val)
        grid_to_flat[t, val] = np.arange(flat_counter, flat_counter + n_v)
        flat_counter += n_v

    print(f"Indexed {flat_counter:,} valid surface prediction columns.")

    # Load prediction arrays
    preds = {}
    for m_name, p_path in pred_files.items():
        print(f"Loading {m_name} predictions from {p_path}...")
        preds[m_name] = np.load(p_path)
        assert len(preds[m_name]) == flat_counter, f"Length mismatch for {m_name}"

    # Vectorized Matching
    print("Matching ARGO observations to canonical grid cells and depth levels...")
    argo_dates = df_qc["date"].to_numpy()
    argo_lats = df_qc["latitude"].to_numpy(dtype=np.float64)
    argo_lons = df_qc["longitude"].to_numpy(dtype=np.float64)
    argo_depths = df_qc["depth"].to_numpy(dtype=np.float64)
    obs_temps = df_qc["observed_temperature"].to_numpy(dtype=np.float64)

    # Nearest grid coordinates
    lat_indices = np.clip(np.round((argo_lats - CANONICAL_LATS[0]) / 0.25).astype(np.int32), 0, len(CANONICAL_LATS) - 1)
    lon_indices = np.clip(np.round((argo_lons - CANONICAL_LONS[0]) / 0.25).astype(np.int32), 0, len(CANONICAL_LONS) - 1)
    t_indices = np.array([date_to_t.get(d, -1) for d in argo_dates], dtype=np.int32)

    # Check temporal and spatial bounding
    valid_t = (t_indices >= 0) & (t_indices < T)
    valid_bounds = (
        valid_t &
        (argo_lats >= CANONICAL_LATS[0]) & (argo_lats <= CANONICAL_LATS[-1]) &
        (argo_lons >= CANONICAL_LONS[0]) & (argo_lons <= CANONICAL_LONS[-1]) &
        (argo_depths >= CANONICAL_DEPTH_ARRAY[0]) & (argo_depths <= CANONICAL_DEPTH_ARRAY[-1])
    )

    # Spatial distance check (<= 25 km)
    nearest_lats = CANONICAL_LATS[lat_indices]
    nearest_lons = CANONICAL_LONS[lon_indices]
    spat_dist = haversine_km(argo_lats, argo_lons, nearest_lats, nearest_lons)
    valid_spat = valid_bounds & (spat_dist <= 25.0)

    # Valid ocean column check in surface dataset
    valid_col = np.zeros(len(df_qc), dtype=bool)
    flat_row_idx = np.full(len(df_qc), -1, dtype=np.int32)
    for i in np.where(valid_spat)[0]:
        t_i = t_indices[i]
        la_i = lat_indices[i]
        lo_i = lon_indices[i]
        r_idx = grid_to_flat[t_i, la_i, lo_i]
        if r_idx >= 0:
            valid_col[i] = True
            flat_row_idx[i] = r_idx

    print(f"Observations on valid ocean surface columns: {np.sum(valid_col):,}")

    # Depth tolerance matching
    # Compute absolute difference to all 15 canonical depths
    diffs = np.abs(argo_depths[:, np.newaxis] - CANONICAL_DEPTH_ARRAY[np.newaxis, :]) # [N, 15]
    closest_depth_idx = np.argmin(diffs, axis=1) # [N]
    min_diff_depth = diffs[np.arange(len(df_qc)), closest_depth_idx]
    within_depth_tol = valid_col & (min_diff_depth <= DEPTH_TOLERANCES[closest_depth_idx])

    # Check target mask validity at that canonical depth
    valid_target_match = np.zeros(len(df_qc), dtype=bool)
    cand_indices = np.where(within_depth_tol)[0]
    for i in cand_indices:
        t_i = t_indices[i]
        d_i = closest_depth_idx[i]
        la_i = lat_indices[i]
        lo_i = lon_indices[i]
        if depth_mask[d_i, la_i, lo_i] and targ_valid[t_i, d_i, la_i, lo_i] and np.isfinite(thetao[t_i, d_i, la_i, lo_i]):
            valid_target_match[i] = True

    print(f"Observations matching canonical depth tolerances with valid targets: {np.sum(valid_target_match):,}")

    # Build candidates DataFrame for clean profile deduplication
    valid_idx = np.where(valid_target_match)[0]
    df_valid = df_qc.iloc[valid_idx].copy()
    df_valid["canonical_depth_idx"] = closest_depth_idx[valid_idx]
    df_valid["canonical_depth_m"] = CANONICAL_DEPTH_ARRAY[closest_depth_idx[valid_idx]]
    df_valid["depth_diff"] = min_diff_depth[valid_idx]
    df_valid["flat_row_idx"] = flat_row_idx[valid_idx]
    df_valid["t_idx"] = t_indices[valid_idx]
    df_valid["lat_idx"] = lat_indices[valid_idx]
    df_valid["lon_idx"] = lon_indices[valid_idx]
    df_valid["spat_dist_km"] = spat_dist[valid_idx]

    # Deduplicate: if multiple points in one profile match the same canonical depth, pick minimum depth_diff
    print("Deduplicating profile-level depth matches...")
    df_dedup = df_valid.sort_values("depth_diff").groupby(["profile_id", "canonical_depth_idx"]).first().reset_index()
    print(f"Clean, unique profile-depth matchups: {len(df_dedup):,}")
    print(f"Unique floats: {df_dedup['argo_id'].nunique():,}")
    print(f"Unique profiles: {df_dedup['profile_id'].nunique():,}")

    # Extract collocated GLORYS and ML predictions
    print("Extracting model temperatures for all deduplicated matchups...")
    d_indices = df_dedup["canonical_depth_idx"].to_numpy()
    r_indices = df_dedup["flat_row_idx"].to_numpy()
    t_inds = df_dedup["t_idx"].to_numpy()
    la_inds = df_dedup["lat_idx"].to_numpy()
    lo_inds = df_dedup["lon_idx"].to_numpy()

    # GLORYS canonical temperature
    glorys_canonical = thetao[t_inds, d_indices, la_inds, lo_inds]
    df_dedup["glorys_temp"] = np.round(glorys_canonical, 3)

    # ML model predictions
    for m_name in pred_files.keys():
        pred_arr = preds[m_name]
        df_dedup[f"{m_name.lower()}_temp"] = np.round(pred_arr[r_indices, d_indices], 3)

    # Save complete collocated CSV
    os.makedirs(os.path.dirname(out_csv_path), exist_ok=True)
    df_dedup.to_csv(out_csv_path, index=False)
    print(f"Saved complete collocated dataset to {out_csv_path}")

    # ---------------------------------------------------------
    # Compute Comprehensive Statistics
    # ---------------------------------------------------------
    y_argo = df_dedup["observed_temperature"].to_numpy()
    y_glorys = df_dedup["glorys_temp"].to_numpy()

    # Regional splits
    lats_m = df_dedup["latitude"].to_numpy()
    lons_m = df_dedup["longitude"].to_numpy()
    as_mask = (lats_m >= 5.0) & (lats_m <= 25.0) & (lons_m >= 45.0) & (lons_m <= 77.0)
    bob_mask = (lats_m >= 5.0) & (lats_m <= 25.0) & (lons_m >= 80.0) & (lons_m <= 100.0)

    # 1. Comparison 1: GLORYS vs ARGO
    glorys_vs_argo = {
        "overall": evaluate_series_comparison(y_glorys, y_argo),
        "surface_0_30m": evaluate_series_comparison(
            y_glorys[np.isin(d_indices, SURFACE_INDICES)],
            y_argo[np.isin(d_indices, SURFACE_INDICES)]
        ),
        "thermocline_50_200m": evaluate_series_comparison(
            y_glorys[np.isin(d_indices, THERMOCLINE_INDICES)],
            y_argo[np.isin(d_indices, THERMOCLINE_INDICES)]
        ),
        "deep_300_1000m": evaluate_series_comparison(
            y_glorys[np.isin(d_indices, DEEP_INDICES)],
            y_argo[np.isin(d_indices, DEEP_INDICES)]
        ),
        "arabian_sea": evaluate_series_comparison(y_glorys[as_mask], y_argo[as_mask]),
        "bay_of_bengal": evaluate_series_comparison(y_glorys[bob_mask], y_argo[bob_mask]),
        "paired_bootstrap_profile": compute_paired_clustered_bootstrap(
            df_dedup, "glorys_temp", "observed_temperature", "profile_id"
        ),
        "paired_bootstrap_float": compute_paired_clustered_bootstrap(
            df_dedup, "glorys_temp", "observed_temperature", "argo_id"
        )
    }

    # Per-depth GLORYS vs ARGO
    glorys_per_depth = []
    for d_i, d_val in enumerate(CANONICAL_DEPTH_ARRAY):
        sel = (d_indices == d_i)
        if np.any(sel):
            c_metrics = evaluate_series_comparison(y_glorys[sel], y_argo[sel])
            c_metrics["depth_m"] = float(d_val)
            c_metrics["depth_index"] = d_i
            c_metrics["valid_matchups"] = int(np.sum(sel))
            glorys_per_depth.append(c_metrics)
    glorys_vs_argo["per_depth"] = glorys_per_depth

    # 2. Comparison 2: Models vs ARGO
    models_vs_argo = {}
    # 3. Comparison 3: Models vs GLORYS (at ARGO coords)
    models_vs_glorys = {}

    for m_name in pred_files.keys():
        col_m = f"{m_name.lower()}_temp"
        y_model = df_dedup[col_m].to_numpy()

        # vs ARGO
        models_vs_argo[m_name] = {
            "overall": evaluate_series_comparison(y_model, y_argo),
            "surface_0_30m": evaluate_series_comparison(
                y_model[np.isin(d_indices, SURFACE_INDICES)],
                y_argo[np.isin(d_indices, SURFACE_INDICES)]
            ),
            "thermocline_50_200m": evaluate_series_comparison(
                y_model[np.isin(d_indices, THERMOCLINE_INDICES)],
                y_argo[np.isin(d_indices, THERMOCLINE_INDICES)]
            ),
            "deep_300_1000m": evaluate_series_comparison(
                y_model[np.isin(d_indices, DEEP_INDICES)],
                y_argo[np.isin(d_indices, DEEP_INDICES)]
            ),
            "arabian_sea": evaluate_series_comparison(y_model[as_mask], y_argo[as_mask]),
            "bay_of_bengal": evaluate_series_comparison(y_model[bob_mask], y_argo[bob_mask]),
            "paired_bootstrap_profile": compute_paired_clustered_bootstrap(
                df_dedup, col_m, "observed_temperature", "profile_id"
            ),
            "paired_bootstrap_float": compute_paired_clustered_bootstrap(
                df_dedup, col_m, "observed_temperature", "argo_id"
            )
        }
        m_depth = []
        for d_i, d_val in enumerate(CANONICAL_DEPTH_ARRAY):
            sel = (d_indices == d_i)
            if np.any(sel):
                c_m = evaluate_series_comparison(y_model[sel], y_argo[sel])
                c_m["depth_m"] = float(d_val)
                c_m["depth_index"] = d_i
                c_m["valid_matchups"] = int(np.sum(sel))
                m_depth.append(c_m)
        models_vs_argo[m_name]["per_depth"] = m_depth

        # vs GLORYS
        models_vs_glorys[m_name] = {
            "overall": evaluate_series_comparison(y_model, y_glorys),
            "surface_0_30m": evaluate_series_comparison(
                y_model[np.isin(d_indices, SURFACE_INDICES)],
                y_glorys[np.isin(d_indices, SURFACE_INDICES)]
            ),
            "thermocline_50_200m": evaluate_series_comparison(
                y_model[np.isin(d_indices, THERMOCLINE_INDICES)],
                y_glorys[np.isin(d_indices, THERMOCLINE_INDICES)]
            ),
            "deep_300_1000m": evaluate_series_comparison(
                y_model[np.isin(d_indices, DEEP_INDICES)],
                y_glorys[np.isin(d_indices, DEEP_INDICES)]
            ),
            "arabian_sea": evaluate_series_comparison(y_model[as_mask], y_glorys[as_mask]),
            "bay_of_bengal": evaluate_series_comparison(y_model[bob_mask], y_glorys[bob_mask])
        }

    # Profile-level aggregation (mean and std of per-profile RMSE)
    profile_stats = {}
    for col_eval, name_eval in [("glorys_temp", "GLORYS")] + [(f"{m.lower()}_temp", m) for m in pred_files.keys()]:
        # Compute RMSE per profile
        prof_diff_sq = (df_dedup[col_eval] - df_dedup["observed_temperature"]) ** 2
        prof_rmse_series = np.sqrt(prof_diff_sq.groupby(df_dedup["profile_id"]).mean())
        profile_stats[name_eval] = {
            "mean_profile_rmse": round(float(prof_rmse_series.mean()), 4),
            "std_profile_rmse": round(float(prof_rmse_series.std()), 4),
            "median_profile_rmse": round(float(prof_rmse_series.median()), 4),
            "p25_profile_rmse": round(float(np.percentile(prof_rmse_series, 25)), 4),
            "p75_profile_rmse": round(float(np.percentile(prof_rmse_series, 75)), 4)
        }

    # Float-level aggregation
    float_stats = {}
    for col_eval, name_eval in [("glorys_temp", "GLORYS")] + [(f"{m.lower()}_temp", m) for m in pred_files.keys()]:
        float_diff_sq = (df_dedup[col_eval] - df_dedup["observed_temperature"]) ** 2
        float_rmse_series = np.sqrt(float_diff_sq.groupby(df_dedup["argo_id"]).mean())
        float_stats[name_eval] = {
            "mean_float_rmse": round(float(float_rmse_series.mean()), 4),
            "std_float_rmse": round(float(float_rmse_series.std()), 4),
            "min_float_rmse": round(float(float_rmse_series.min()), 4),
            "max_float_rmse": round(float(float_rmse_series.max()), 4)
        }

    # Monthly breakdown
    monthly_counts = df_dedup["month"].value_counts().sort_index().to_dict()
    monthly_rmse = {}
    for mth in sorted(df_dedup["month"].unique()):
        sub_m = df_dedup[df_dedup["month"] == mth]
        monthly_rmse[mth] = {
            "matchup_count": len(sub_m),
            "GLORYS": evaluate_series_comparison(sub_m["glorys_temp"].to_numpy(), sub_m["observed_temperature"].to_numpy())["rmse"]
        }
        for m_name in pred_files.keys():
            col_m = f"{m_name.lower()}_temp"
            monthly_rmse[mth][m_name] = evaluate_series_comparison(sub_m[col_m].to_numpy(), sub_m["observed_temperature"].to_numpy())["rmse"]

    summary = {
        "period_key": period_key,
        "sample_counts": {
            "raw_argo_observations": raw_count,
            "passed_qc_observations": len(df_qc),
            "valid_canonical_matchups": len(df_dedup),
            "unique_floats": int(df_dedup["argo_id"].nunique()),
            "unique_profiles": int(df_dedup["profile_id"].nunique()),
            "arabian_sea_matchups": int(np.sum(as_mask)),
            "bay_of_bengal_matchups": int(np.sum(bob_mask)),
            "by_month": monthly_counts
        },
        "glorys_vs_argo": glorys_vs_argo,
        "models_vs_argo": models_vs_argo,
        "models_vs_glorys_at_argo_coords": models_vs_glorys,
        "profile_level_metrics": profile_stats,
        "float_level_metrics": float_stats,
        "monthly_rmse": monthly_rmse
    }

    return summary


def main():
    print("=" * 80)
    print("EXECUTING COMPLETE OBSERVATIONAL ARGO VALIDATION ACROSS ALL DATA")
    print("=" * 80)

    final_argo_deliverable = {
        "metadata": {
            "validation_title": "Complete In-Situ ARGO Float Observational Validation",
            "source": "IFREMER ERDDAP ArgoFloats Quality-Controlled Archive",
            "quality_control": "QC Flags in [1, 2] (Good / Probably Good)",
            "spatial_tolerance_km": 25.0,
            "temporal_tolerance_hours": 24.0,
            "depth_tolerances_m": {str(d): float(t) for d, t in zip(CANONICAL_DEPTHS, DEPTH_TOLERANCES)},
            "sampling_regime": "100% Complete Observation Archive (Zero Random Subsampling)"
        },
        "periods": {}
    }

    # 1. 2021 Evaluation A (252 Days)
    pred_files_2021a = {
        "B8": "results/2021/predictions/b8_evaluation_a_predictions.npy",
        "B10": "results/2021/predictions/b10_evaluation_a_predictions.npy",
        "Hybrid_D1": "results/2021/predictions/hybrid_d1_evaluation_a_predictions.npy",
        "B11": "results/2021/predictions/b11_evaluation_a_predictions.npy"
    }
    summary_2021a = collocate_and_evaluate(
        period_key="2021_evalA",
        raw_argo_csv="data/raw/argo/argo_profiles_2021-01-01_2021-09-09.csv",
        zarr_surface="data/processed/real_ml_dataset_2021_evalA_surface.zarr",
        zarr_target="data/processed/real_ml_dataset_2021_evalA_target.zarr",
        pred_files=pred_files_2021a,
        out_csv_path="data/processed/argo_collocated_predictions_2021_evalA_complete.csv"
    )
    final_argo_deliverable["periods"]["2021_evalA"] = summary_2021a

    # 2. 2021 Evaluation B / Full Year (365 Days)
    pred_files_2021b = {
        "B8": "results/2021/predictions/b8_evaluation_b_predictions.npy",
        "B10": "results/2021/predictions/b10_evaluation_b_predictions.npy",
        "Hybrid_D1": "results/2021/predictions/hybrid_d1_evaluation_b_predictions.npy",
        "B11": "results/2021/predictions/b11_evaluation_b_predictions.npy"
    }
    summary_2021b = collocate_and_evaluate(
        period_key="2021_full_year",
        raw_argo_csv="data/raw/argo/argo_profiles_2021-01-01_2021-12-31.csv",
        zarr_surface="data/processed/real_ml_dataset_2021_full_year_surface.zarr",
        zarr_target="data/processed/real_ml_dataset_2021_full_year_target.zarr",
        pred_files=pred_files_2021b,
        out_csv_path="data/processed/argo_collocated_predictions_2021_full_year_complete.csv"
    )
    final_argo_deliverable["periods"]["2021_full_year"] = summary_2021b

    # 3. 2019 Evaluation A (252 Days)
    if os.path.exists("data/raw/argo/argo_profiles_2019-01-01_2019-09-09.csv"):
        pred_files_2019 = {
            "B8": "results/2019/predictions/b8_evaluation_a_predictions.npy",
            "B10": "results/2019/predictions/b10_evaluation_a_predictions.npy",
            "Hybrid_D1": "results/2019/predictions/hybrid_d1_evaluation_a_predictions.npy",
            "B11": "results/2019/predictions/b11_evaluation_a_predictions.npy"
        }
        summary_2019 = collocate_and_evaluate(
            period_key="2019_evalA",
            raw_argo_csv="data/raw/argo/argo_profiles_2019-01-01_2019-09-09.csv",
            zarr_surface="data/processed/real_ml_dataset_2019_evalA_surface.zarr",
            zarr_target="data/processed/real_ml_dataset_2019_evalA_target.zarr",
            pred_files=pred_files_2019,
            out_csv_path="data/processed/argo_collocated_predictions_2019_evalA_complete.csv"
        )
        final_argo_deliverable["periods"]["2019_evalA"] = summary_2019

    # Save to deliverables
    deliverable_path = os.path.join(repo_root, "results", "exploratory", "complete_argo_observational_validation.json")
    with open(deliverable_path, "w") as f:
        json.dump(final_argo_deliverable, f, indent=2)

    print(f"\n[DELIVERABLE SAVED] Complete ARGO observational validation bundle saved to {deliverable_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
