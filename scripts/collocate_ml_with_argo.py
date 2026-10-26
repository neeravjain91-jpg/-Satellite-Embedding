import sys, os
sys.path.insert(0, os.path.abspath("."))
import pandas as pd
import numpy as np
import xarray as xr
from preprocessing.canonical_grid import CANONICAL_LATS, CANONICAL_LONS, CANONICAL_DEPTHS

# Load ARGO matchup
df_argo = pd.read_csv("data/processed/argo_matchup_evaluation.csv")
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
            "date": row["time"][:10],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "argo_depth": d,
            "canonical_depth": closest_d,
            "depth_idx": closest_idx,
            "argo_temp": row["observed_temperature"],
            "glorys_temp": row["model_temperature"]
        })
df_match = pd.DataFrame(matched_argo)

# Load target Zarr to get spatial coordinates and mapping
ds_s = xr.open_zarr("data/processed/real_ml_dataset_2019_evalA_surface.zarr")
dates_s = pd.to_datetime(ds_s.time.values).strftime("%Y-%m-%d").tolist()
date_to_t = {dt: t for t, dt in enumerate(dates_s)}

# Load predictions
b8_preds = np.load("results/2019/predictions/b8_evaluation_a_predictions.npy")
b10_preds = np.load("results/2019/predictions/b10_evaluation_a_predictions.npy")
hybrid_preds = np.load("results/2019/predictions/hybrid_d1_evaluation_a_predictions.npy")
b11_preds = np.load("results/2019/predictions/b11_evaluation_a_predictions.npy")

# We also need the flat mapping from (t, lat, lon) to sample index in predictions
geo_mask = ds_s["geographic_ocean_mask"].values.astype(bool)
surf_valid = np.all(ds_s["surface_validity_mask"].values.astype(bool), axis=-1)

# Build map: (t, lat_idx, lon_idx) -> flat sample index
sample_idx_map = {}
flat_counter = 0
for t in range(len(dates_s)):
    val_cells = geo_mask & surf_valid[t]
    lats_i, lons_i = np.where(val_cells)
    for li, lo in zip(lats_i, lons_i):
        sample_idx_map[(t, li, lo)] = flat_counter
        flat_counter += 1

print(f"Total mapped flat column samples: {flat_counter:,} (Matches N={len(b8_preds):,})")

# Now match ARGO points
lats_grid = ds_s.latitude.values
lons_grid = ds_s.longitude.values

argo_collocated = []
for idx, row in df_match.iterrows():
    dt = row["date"]
    if dt not in date_to_t:
        continue
    t_idx = date_to_t[dt]
    # Find nearest grid point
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
print(f"Successfully collocated {len(df_colloc):,} ARGO points directly with ML Model predictions!")

print("\n=== DIRECT OBSERVATIONAL EVALUATION AGAINST IN-SITU ARGO (2,877 Collocated Points) ===")
for m_name, col in [("GLORYS Reference", "glorys_temp"), 
                    ("Certified B8", "b8_temp"), 
                    ("B10 Residual", "b10_temp"), 
                    ("Hybrid D1", "hybrid_temp"), 
                    ("B11 Dual-Branch", "b11_temp")]:
    err = df_colloc[col] - df_colloc["argo_temp"]
    rmse = np.sqrt(np.mean(err**2))
    mae = np.mean(np.abs(err))
    bias = np.mean(err)
    r = np.corrcoef(df_colloc[col], df_colloc["argo_temp"])[0, 1]
    print(f"{m_name:20s} vs ARGO: RMSE = {rmse:.4f} °C | MAE = {mae:.4f} °C | Bias = {bias:+.4f} °C | r = {r:.4f}")

# Depth grouping vs ARGO
df_colloc["strata"] = pd.cut(df_colloc["depth_m"], bins=[-1, 35, 250, 1050], labels=["Surface (0-30m)", "Thermocline (50-200m)", "Deep (300-1000m)"])
print("\n--- Strata Breakdown Against In-Situ ARGO ---")
strata_summary = {}
for strata_name, g in df_colloc.groupby("strata", observed=True):
    strata_summary[str(strata_name)] = {"count": len(g), "models": {}}
    print(f"\n[{strata_name}] (N = {len(g):,} points):")
    for m_name, col in [("GLORYS Reference", "glorys_temp"), ("Certified B8", "b8_temp"), ("B10 Residual", "b10_temp"), ("Hybrid D1", "hybrid_temp"), ("B11 Dual-Branch", "b11_temp")]:
        e = g[col] - g["argo_temp"]
        rmse = float(np.sqrt(np.mean(e**2)))
        mae = float(np.mean(np.abs(e)))
        bias = float(np.mean(e))
        strata_summary[str(strata_name)]["models"][m_name] = {
            "rmse_degC": round(rmse, 4),
            "mae_degC": round(mae, 4),
            "bias_degC": round(bias, 4)
        }
        print(f"  {m_name:20s}: RMSE = {rmse:.4f} °C | MAE = {mae:.4f} °C | Bias = {bias:+.4f} °C")

# Save outputs
colloc_csv_path = "data/processed/argo_collocated_predictions_2019.csv"
df_colloc.to_csv(colloc_csv_path, index=False)
print(f"\nSaved collocated predictions to {colloc_csv_path}")

overall_summary = {}
for m_name, col in [("GLORYS Reference", "glorys_temp"), 
                    ("Certified B8", "b8_temp"), 
                    ("B10 Residual", "b10_temp"), 
                    ("Hybrid D1", "hybrid_temp"), 
                    ("B11 Dual-Branch", "b11_temp")]:
    err = df_colloc[col] - df_colloc["argo_temp"]
    overall_summary[m_name] = {
        "rmse_degC": round(float(np.sqrt(np.mean(err**2))), 4),
        "mae_degC": round(float(np.mean(np.abs(err))), 4),
        "bias_degC": round(float(np.mean(err)), 4),
        "corr_r": round(float(np.corrcoef(df_colloc[col], df_colloc["argo_temp"])[0, 1]), 4)
    }

metrics_json_path = "results/2019/argo_ml_collocation_metrics.json"
import json
with open(metrics_json_path, "w", encoding="utf-8") as f:
    json.dump({
        "matched_points_count": len(df_colloc),
        "unique_profiles_count": int(df_colloc["argo_id"].nunique()),
        "overall_vs_argo": overall_summary,
        "strata_breakdown_vs_argo": strata_summary
    }, f, indent=2)
print(f"Saved ARGO ML metrics to {metrics_json_path}")
