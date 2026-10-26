"""
scripts/collocate_ml_with_argo_2021.py
Collocates 2021 ML Model Predictions (B8, B10, Hybrid D1, B11) and GLORYS Reanalysis
directly with authentic In-Situ ARGO Float Observations.
Supports:
- Evaluation A (1 Jan 2021 to 9 Sep 2021)
- Evaluation B / Full Year (1 Jan 2021 to 31 Dec 2021)
"""

import sys
import os
import json
import argparse
import pandas as pd
import numpy as np
import xarray as xr

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_LATS, CANONICAL_LONS, CANONICAL_DEPTHS


def run_argo_collocation_2021(
    eval_period="evalA",
    argo_matchup_csv="data/processed/argo_matchup_evaluation.csv",
    predictions_dir="results/2021/predictions",
    output_dir="results/2021"
):
    if eval_period == "evalA":
        zarr_surface = "data/processed/real_ml_dataset_2021_evalA_surface.zarr"
        pred_suffix = "evaluation_a"
        out_csv_name = "argo_collocated_predictions_2021.csv"
        out_json_name = "argo_ml_collocation_metrics.json"
        title = "YEAR 2021 EVALUATION A (252 DAYS)"
    else:
        zarr_surface = "data/processed/real_ml_dataset_2021_full_year_surface.zarr"
        pred_suffix = "evaluation_b"
        out_csv_name = "argo_collocated_predictions_2021_full_year.csv"
        out_json_name = "argo_ml_collocation_metrics_full_year.json"
        title = "YEAR 2021 EVALUATION B (FULL YEAR 365 DAYS)"

    print("=" * 80)
    print(f"DIRECT IN-SITU ARGO FLOAT VS ML MODEL PREDICTION COLLOCATION: {title}")
    print("=" * 80)

    if not os.path.exists(argo_matchup_csv):
        raise FileNotFoundError(f"Missing ARGO matchup file: {argo_matchup_csv}")

    df_argo = pd.read_csv(argo_matchup_csv)
    df_argo["date"] = df_argo["time"].str[:10]
    df_argo = df_argo[df_argo["date"].str.startswith("2021")].copy()
    print(f"Found {len(df_argo):,} ARGO matchup points in 2021.")

    canonical_depths = np.array(CANONICAL_DEPTHS)
    tolerances = {
        0: 1.0, 5: 1.5, 10: 2.0, 20: 2.5, 30: 3.0,
        50: 4.0, 75: 5.0, 100: 6.0, 125: 7.0, 150: 8.0, 200: 10.0,
        300: 15.0, 500: 20.0, 700: 25.0, 1000: 30.0
    }

    matched_argo = []
    for idx, row in df_argo.iterrows():
        d = row["depth"]
        diffs = np.abs(canonical_depths - d)
        closest_idx = np.argmin(diffs)
        closest_d = canonical_depths[closest_idx]
        if diffs[closest_idx] <= tolerances[closest_d]:
            matched_argo.append({
                "argo_id": row["argo_id"],
                "time": row["time"],
                "date": row["date"],
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "argo_depth": d,
                "canonical_depth": closest_d,
                "depth_idx": closest_idx,
                "argo_temp": row["observed_temperature"],
                "glorys_temp": row["model_temperature"]
            })
    df_match = pd.DataFrame(matched_argo)
    print(f"Matched {len(df_match):,} points within canonical depth tolerances.")

    ds_s = xr.open_zarr(zarr_surface)
    dates_s = pd.to_datetime(ds_s.time.values).strftime("%Y-%m-%d").tolist()
    date_to_t = {dt: t for t, dt in enumerate(dates_s)}

    # Load predictions
    b8_preds = np.load(os.path.join(predictions_dir, f"b8_{pred_suffix}_predictions.npy"))
    b10_preds = np.load(os.path.join(predictions_dir, f"b10_{pred_suffix}_predictions.npy"))
    hybrid_preds = np.load(os.path.join(predictions_dir, f"hybrid_d1_{pred_suffix}_predictions.npy"))
    b11_preds = np.load(os.path.join(predictions_dir, f"b11_{pred_suffix}_predictions.npy"))

    geo_mask = ds_s["geographic_ocean_mask"].values.astype(bool)
    surf_valid = np.all(ds_s["surface_validity_mask"].values.astype(bool), axis=-1)

    sample_idx_map = {}
    flat_counter = 0
    for t in range(len(dates_s)):
        val_cells = geo_mask & surf_valid[t]
        lats_i, lons_i = np.where(val_cells)
        for li, lo in zip(lats_i, lons_i):
            sample_idx_map[(t, li, lo)] = flat_counter
            flat_counter += 1

    print(f"Mapped {flat_counter:,} column samples in 2021 surface dataset.")

    lats_grid = ds_s.latitude.values
    lons_grid = ds_s.longitude.values

    argo_collocated = []
    for idx, row in df_match.iterrows():
        dt = row["date"]
        if dt not in date_to_t:
            continue
        t_idx = date_to_t[dt]
        li = int(np.argmin(np.abs(lats_grid - row["latitude"])))
        lo = int(np.argmin(np.abs(lons_grid - row["longitude"])))
        
        key = (t_idx, li, lo)
        if key in sample_idx_map:
            s_idx = sample_idx_map[key]
            d_idx = row["depth_idx"]
            argo_collocated.append({
                "argo_id": row["argo_id"],
                "date": dt,
                "depth_m": row["canonical_depth"],
                "depth_idx": d_idx,
                "latitude": row["latitude"],
                "longitude": row["longitude"],
                "argo_temp": row["argo_temp"],
                "glorys_temp": row["glorys_temp"],
                "b8_temp": b8_preds[s_idx, d_idx],
                "b10_temp": b10_preds[s_idx, d_idx],
                "hybrid_temp": hybrid_preds[s_idx, d_idx],
                "b11_temp": b11_preds[s_idx, d_idx]
            })

    df_colloc = pd.DataFrame(argo_collocated)
    print(f"Collocated {len(df_colloc):,} points directly with ML predictions!")

    csv_out = os.path.join(repo_root, "data", "processed", out_csv_name)
    df_colloc.to_csv(csv_out, index=False)
    print(f"Saved collocated table to {csv_out}")

    # Compute metrics
    models = ["glorys", "b8", "b10", "hybrid", "b11"]
    metrics_summary = {"total_points": len(df_colloc), "unique_profiles": int(df_colloc["argo_id"].nunique())}

    for m in models:
        pred_col = f"{m}_temp"
        diff = df_colloc[pred_col] - df_colloc["argo_temp"]
        rmse = float(np.sqrt(np.mean(diff ** 2)))
        bias = float(np.mean(diff))
        mae = float(np.mean(np.abs(diff)))

        # Strata
        surf = df_colloc[df_colloc["depth_m"] <= 30]
        surf_rmse = float(np.sqrt(np.mean((surf[pred_col] - surf["argo_temp"]) ** 2))) if len(surf) > 0 else 0.0
        surf_bias = float(np.mean(surf[pred_col] - surf["argo_temp"])) if len(surf) > 0 else 0.0

        therm = df_colloc[(df_colloc["depth_m"] >= 50) & (df_colloc["depth_m"] <= 200)]
        therm_rmse = float(np.sqrt(np.mean((therm[pred_col] - therm["argo_temp"]) ** 2))) if len(therm) > 0 else 0.0
        therm_bias = float(np.mean(therm[pred_col] - therm["argo_temp"])) if len(therm) > 0 else 0.0

        deep = df_colloc[df_colloc["depth_m"] >= 300]
        deep_rmse = float(np.sqrt(np.mean((deep[pred_col] - deep["argo_temp"]) ** 2))) if len(deep) > 0 else 0.0
        deep_bias = float(np.mean(deep[pred_col] - deep["argo_temp"])) if len(deep) > 0 else 0.0

        # Basins
        as_df = df_colloc[(df_colloc["latitude"] <= 25) & (df_colloc["longitude"] <= 77)]
        as_rmse = float(np.sqrt(np.mean((as_df[pred_col] - as_df["argo_temp"]) ** 2))) if len(as_df) > 0 else 0.0

        bob_df = df_colloc[(df_colloc["latitude"] <= 23) & (df_colloc["longitude"] >= 80) & (df_colloc["longitude"] <= 100)]
        bob_rmse = float(np.sqrt(np.mean((bob_df[pred_col] - bob_df["argo_temp"]) ** 2))) if len(bob_df) > 0 else 0.0

        metrics_summary[m] = {
            "overall_rmse": round(rmse, 4),
            "overall_mae": round(mae, 4),
            "overall_bias": round(bias, 4),
            "surface_0_30m_rmse": round(surf_rmse, 4),
            "surface_0_30m_bias": round(surf_bias, 4),
            "thermocline_50_200m_rmse": round(therm_rmse, 4),
            "thermocline_50_200m_bias": round(therm_bias, 4),
            "deep_300_1000m_rmse": round(deep_rmse, 4),
            "deep_300_1000m_bias": round(deep_bias, 4),
            "arabian_sea_rmse": round(as_rmse, 4),
            "bay_of_bengal_rmse": round(bob_rmse, 4)
        }

    json_out = os.path.join(output_dir, out_json_name)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)
    print(f"Saved ARGO ML collocation metrics to {json_out}")

    print("\n" + "=" * 60)
    print(f"{'Model':10s} | {'Overall':8s} | {'Bias':8s} | {'0-30m':8s} | {'50-200m':8s} | {'300-1000m':8s}")
    print("-" * 60)
    for m in models:
        s = metrics_summary[m]
        print(f"{m.upper():10s} | {s['overall_rmse']:7.4f}° | {s['overall_bias']:+7.4f}° | {s['surface_0_30m_rmse']:7.4f}° | {s['thermocline_50_200m_rmse']:7.4f}° | {s['deep_300_1000m_rmse']:7.4f}°")
    print("=" * 60)

    return metrics_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ARGO ML Collocation Runner")
    parser.add_argument("--eval-period", type=str, default="evalA", choices=["evalA", "full_year"], help="Period to collocate")
    args = parser.parse_args()

    run_argo_collocation_2021(eval_period=args.eval_period)
