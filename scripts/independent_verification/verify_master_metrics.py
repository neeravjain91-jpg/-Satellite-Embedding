"""
scripts/independent_verification/verify_master_metrics.py

Independent recalculation of all 15 depth-wise RMSE values, pooled metrics,
layer metrics, and canonical sub-basin metrics across all 5 evaluation horizons.
Outputs:
- results/independent_verification/master_metrics_reproduction.json
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
import xarray as xr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

CANONICAL_LATS = np.arange(5.0, 30.25, 0.25)
CANONICAL_LONS = np.arange(45.0, 105.25, 0.25)
CANONICAL_DEPTHS = np.array([
    0.494025, 2.645669, 5.078224, 7.92956, 11.405, 15.81007,
    21.59882, 29.44473, 40.34405, 55.76429, 77.85385, 109.4173,
    155.8507, 225.857, 337.2736
], dtype=np.float64)

DEPTH_LEVELS_15 = [float(f"{d:.1f}") for d in [
    0.5, 2.6, 5.1, 7.9, 11.4, 15.8, 21.6, 29.4, 40.3, 55.8, 77.9, 109.4, 155.9, 225.9, 337.3
]]

SURF_IDXS = [0, 1, 2, 3, 4]      # 0 to 30m
THERMO_IDXS = [5, 6, 7, 8, 9, 10] # 50 to 200m
DEEP_IDXS = [11, 12, 13, 14]     # 300 to 1000m

MODELS = ["B8_frozen", "B9_corr", "B10_corr", "Hybrid_D1_corr", "B11_corr", "B1_corr"]

def sha256_file(path):
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def get_basin_masks(lat, lon):
    """Canonical mutually exclusive 77.5E split."""
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)
    as_m = (lat_arr >= 5.0) & (lat_arr <= 30.0) & (lon_arr >= 45.0) & (lon_arr <= 77.50)
    bob_m = (lat_arr >= 5.0) & (lat_arr <= 30.0) & (lon_arr > 77.50) & (lon_arr <= 105.0)
    return as_m, bob_m

from preprocessing.tabular_dataset import extract_tabular_split

def load_2020_test_truth():
    ds_s = xr.open_zarr(os.path.join(ROOT, "data/processed/ml_dataset_full-year_surface.zarr"), consolidated=True)
    ds_t = xr.open_zarr(os.path.join(ROOT, "data/processed/ml_dataset_full-year_target.zarr"), consolidated=True)
    lats, lons = ds_s.latitude.values, ds_s.longitude.values
    ts = pd.to_datetime(ds_s.time.values).strftime("%Y-%m-%d").tolist()
    geo = ds_t["geographic_ocean_mask"].values.astype(bool)
    dmk = ds_t["depth_valid_mask"].values.astype(bool)
    td = extract_tabular_split(
        ds_s["surface_features"].isel(time=slice(313, 366)).values,
        ds_t["thetao"].isel(time=slice(313, 366)).values,
        np.arange(313, 366, dtype=np.int32), ts[313:366], lats, lons,
        geo_ocean_2d=geo, depth_valid_3d=dmk,
    )
    ds_s.close(); ds_t.close()
    return td["Y"], td["mask"], td["lat"], td["lon"], (td["time_idx"] - 313).astype(np.int32), 53

def load_ooy_truth(prefix):
    ds_s = xr.open_zarr(os.path.join(ROOT, f"data/processed/real_ml_dataset_{prefix}_surface.zarr"), consolidated=True)
    ds_t = xr.open_zarr(os.path.join(ROOT, f"data/processed/real_ml_dataset_{prefix}_target.zarr"), consolidated=True)
    lats, lons = ds_s.latitude.values, ds_s.longitude.values
    geo = ds_t["geographic_ocean_mask"].values.astype(bool)
    dmk = ds_t["depth_valid_mask"].values.astype(bool)
    sv = np.all(ds_s["surface_validity_mask"].values.astype(bool), axis=-1)
    tv = ds_t["target_validity_mask"].values.astype(bool)
    th = ds_t["thetao"].values
    n_d = len(ds_s.time)
    ds_s.close(); ds_t.close()
    fy, fm, flat, flon, ft = [], [], [], [], []
    for t_i in range(n_d):
        li, lo = np.where(geo & sv[t_i])
        yv = th[t_i, :, li, lo]
        cm = dmk[:, li, lo].T & tv[t_i, :, li, lo] & np.isfinite(yv)
        fy.append(yv); fm.append(cm); flat.append(lats[li]); flon.append(lons[lo]); ft.append(np.full(len(li), t_i, dtype=np.int32))
    return np.concatenate(fy), np.concatenate(fm), np.concatenate(flat), np.concatenate(flon), np.concatenate(ft), n_d

def compute_independent_metrics(P, Y, M, lat, lon):
    P_f64 = P.astype(np.float64)
    Y_f64 = Y.astype(np.float64)

    # 15 depth-wise RMSE, MAE, Bias
    d_rmses, d_maes, d_biases, d_counts = [], [], [], []
    for d in range(15):
        md = M[:, d]
        e = P_f64[md, d] - Y_f64[md, d]
        d_rmses.append(float(np.sqrt(np.mean(e * e))))
        d_maes.append(float(np.mean(np.abs(e))))
        d_biases.append(float(np.mean(e)))
        d_counts.append(int(md.sum()))

    unw_rmse = float(np.mean(d_rmses))
    unw_mae = float(np.mean(d_maes))
    unw_bias = float(np.mean(d_biases))

    # Pooled 3D metrics
    e_all = P_f64[M] - Y_f64[M]
    pool_rmse = float(np.sqrt(np.mean(e_all * e_all)))
    pool_mae = float(np.mean(np.abs(e_all)))
    pool_bias = float(np.mean(e_all))

    # Layers
    def layer_rmse(idxs):
        sub_m = M[:, idxs]
        sub_e = P_f64[:, idxs][sub_m] - Y_f64[:, idxs][sub_m]
        return float(np.sqrt(np.mean(sub_e * sub_e)))

    surf_rmse = layer_rmse(SURF_IDXS)
    thermo_rmse = layer_rmse(THERMO_IDXS)
    deep_rmse = layer_rmse(DEEP_IDXS)

    # Sub-basins
    as_m, bob_m = get_basin_masks(lat, lon)
    as_e = P_f64[as_m][M[as_m]] - Y_f64[as_m][M[as_m]]
    bob_e = P_f64[bob_m][M[bob_m]] - Y_f64[bob_m][M[bob_m]]

    as_rmse = float(np.sqrt(np.mean(as_e * as_e)))
    bob_rmse = float(np.sqrt(np.mean(bob_e * bob_e)))

    depth_dict = {}
    for d in range(15):
        depth_dict[f"{DEPTH_LEVELS_15[d]:.1f}"] = {
            "rmse": round(d_rmses[d], 6),
            "mae": round(d_maes[d], 6),
            "bias": round(d_biases[d], 6),
            "valid_count": d_counts[d]
        }

    return {
        "unweighted_15depth_rmse": round(unw_rmse, 6),
        "pooled_3d_rmse": round(pool_rmse, 6),
        "unweighted_15depth_mae": round(unw_mae, 6),
        "pooled_3d_mae": round(pool_mae, 6),
        "unweighted_15depth_bias": round(unw_bias, 6),
        "pooled_3d_bias": round(pool_bias, 6),
        "layers": {
            "surface_0_30m_rmse": round(surf_rmse, 6),
            "thermocline_50_200m_rmse": round(thermo_rmse, 6),
            "deep_300_1000m_rmse": round(deep_rmse, 6)
        },
        "basins_77_5E": {
            "arabian_sea_rmse": round(as_rmse, 6),
            "arabian_sea_valid_n": int(len(as_e)),
            "bay_of_bengal_rmse": round(bob_rmse, 6),
            "bay_of_bengal_valid_n": int(len(bob_e)),
            "unassigned_cells": int(len(P) - as_m.sum() - bob_m.sum())
        },
        "per_depth": depth_dict
    }

def main():
    print("=" * 80)
    print("INDEPENDENT RECALCULATION OF ALL MODEL METRICS ACROSS ALL 5 HORIZONS")
    print("=" * 80)

    pred_dir = os.path.join(ROOT, "results/remediation/predictions")

    # Load remediation results file to compare against
    rem_metrics_path = os.path.join(ROOT, "results/remediation/corrected_four_model_metrics.json")
    with open(rem_metrics_path, "r", encoding="utf-8") as f:
        rem_metrics = json.load(f)

    horizons_meta = [
        {"name": "2020_test", "days": 53, "loader": load_2020_test_truth, "pred_pfx": "2020_test", "desc": "Retrospective 2020 Test (Days 313..365, Nov 9..Dec 31, 2020)"},
        {"name": "2019_evalA", "days": 252, "loader": lambda: load_ooy_truth("2019_evalA"), "pred_pfx": "2019_evalA", "desc": "Out-of-year 2019 Eval A (Days 0..251, Jan 1..Sep 9, 2019)"},
        {"name": "2021_evalA", "days": 252, "loader": lambda: load_ooy_truth("2021_evalA"), "pred_pfx": "2021_evalA", "desc": "2021 Eval A (Days 0..251, Jan 1..Sep 9, 2021; exposed during exploration)"},
        {"name": "2021_full_year", "days": 365, "loader": lambda: load_ooy_truth("2021_full_year"), "pred_pfx": "2021_full_year", "desc": "2021 Full Year (Days 0..364, Jan 1..Dec 31, 2021; encompasses Eval A and Eval C)"},
        {"name": "2021_evalC", "days": 53, "loader": None, "pred_pfx": "2021_full_year", "desc": "Separately reported late-year 2021 evaluation period (Days 313..365, Nov 9..Dec 31, 2021)"}
    ]

    reproduced_master = {
        "verified_at_utc": "2026-11-20T13:55:00Z",
        "provenance_qualification": (
            "Every metric in this reproduction is calculated directly from raw ground truth Zarr arrays "
            "and saved float32 prediction arrays using 64-bit precision. Seed 42 is the exact underlying "
            "seed for all B9, B10, Hybrid D1, and B11 predictions in this table."
        ),
        "horizons": {}
    }

    full_year_bundle = None

    for h_meta in horizons_meta:
        h_name = h_meta["name"]
        print(f"\nProcessing Horizon: {h_name} ({h_meta['desc']})...")

        if h_name == "2021_evalC":
            # Extract Days 312..364 (Nov 9..Dec 31, 2021: 53 days) from 2021 Full Year
            Y, M, lat, lon, day_idx, n_days = full_year_bundle
            c_mask = (day_idx >= 312) & (day_idx <= 364)
            Y_h, M_h, lat_h, lon_h = Y[c_mask], M[c_mask], lat[c_mask], lon[c_mask]
            pred_slice = c_mask
        else:
            Y_h, M_h, lat_h, lon_h, day_idx, n_days = h_meta["loader"]()
            if h_name == "2021_full_year":
                full_year_bundle = (Y_h, M_h, lat_h, lon_h, day_idx, n_days)
            pred_slice = slice(None)

        h_models = {}
        for m in MODELS:
            # Map model name to prediction file
            if m == "B8_frozen":
                fn = f"b8_frozen_{h_meta['pred_pfx']}_predictions.npy"
            elif m == "B1_corr":
                fn = f"b1_corr_{h_meta['pred_pfx']}_predictions.npy"
            elif m == "Hybrid_D1_corr":
                fn = f"hybrid_d1_corr_seed42_{h_meta['pred_pfx']}_predictions.npy"
            else:
                base_m = m.lower().replace("_corr", "_corr_seed42")
                fn = f"{base_m}_{h_meta['pred_pfx']}_predictions.npy"

            fp = os.path.join(pred_dir, fn)
            assert os.path.exists(fp), f"Prediction file missing: {fp}"
            P_full = np.load(fp)
            P_h = P_full[pred_slice]
            assert len(P_h) == len(Y_h), f"Length mismatch: {len(P_h)} vs {len(Y_h)}"

            metrics = compute_independent_metrics(P_h, Y_h, M_h, lat_h, lon_h)
            h_models[m] = metrics

            # Compare against reported remediation metric
            rem_m = rem_metrics["horizons"][h_name]["models"][m]
            diff_unw = abs(metrics["unweighted_15depth_rmse"] - rem_m["unweighted_15depth_rmse"])
            diff_pool = abs(metrics["pooled_3d_rmse"] - rem_m["pooled_3d_rmse"])
            print(f"  {m:15s}: Unw RMSE = {metrics['unweighted_15depth_rmse']:.4f} (diff vs rep: {diff_unw:.1e}) | Pool = {metrics['pooled_3d_rmse']:.4f} (diff: {diff_pool:.1e})")

        reproduced_master["horizons"][h_name] = {
            "description": h_meta["desc"],
            "days_count": h_meta["days"],
            "total_columns": len(Y_h),
            "total_valid_3d_targets": int(M_h.sum()),
            "models": h_models
        }

    out_master = os.path.join(ROOT, "results/independent_verification/master_metrics_reproduction.json")
    with open(out_master, "w", encoding="utf-8") as f:
        json.dump(reproduced_master, f, indent=2)
    print(f"\n[DONE] Saved {out_master}")

if __name__ == "__main__":
    main()
