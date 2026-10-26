import pandas as pd
import numpy as np

print("--- ARGO MATCHUP AUDIT ---")
df = pd.read_csv("data/processed/argo_matchup_evaluation.csv")
print(f"Columns: {list(df.columns)}")
print(f"Total Rows: {len(df)}")

diff = df["model_temperature"] - df["observed_temperature"]
rmse = np.sqrt(np.mean(diff**2))
mae = np.mean(np.abs(diff))
bias = np.mean(diff)
r = np.corrcoef(df["model_temperature"], df["observed_temperature"])[0, 1]
print(f"\nOverall GLORYS vs In-Situ ARGO:")
print(f"  Points: {len(df):,}")
print(f"  RMSE:   {rmse:.4f} °C")
print(f"  MAE:    {mae:.4f} °C")
print(f"  Bias:   {bias:+.4f} °C")
print(f"  Corr r: {r:.4f}")

# Depth Breakdown
print("\n--- Depth Breakdown (GLORYS Target vs ARGO Observed) ---")
depth_stats = []
for d, g in df.groupby("depth"):
    d_diff = g["model_temperature"] - g["observed_temperature"]
    d_rmse = np.sqrt(np.mean(d_diff**2))
    d_mae = np.mean(np.abs(d_diff))
    d_bias = np.mean(d_diff)
    d_r = np.corrcoef(g["model_temperature"], g["observed_temperature"])[0, 1] if len(g) > 1 else np.nan
    depth_stats.append({
        "depth_m": d,
        "count": len(g),
        "rmse_degC": round(d_rmse, 4),
        "mae_degC": round(d_mae, 4),
        "bias_degC": round(d_bias, 4),
        "corr_r": round(d_r, 4)
    })
df_depth = pd.DataFrame(depth_stats)
print(df_depth.to_string(index=False))

# Regional Breakdown
print("\n--- Regional Breakdown ---")
as_mask = (df["longitude"] <= 77.5)
bob_mask = (df["longitude"] > 77.5)
for reg_name, reg_mask in [("Arabian Sea", as_mask), ("Bay of Bengal", bob_mask)]:
    g = df[reg_mask]
    r_diff = g["model_temperature"] - g["observed_temperature"]
    print(f"{reg_name}: {len(g):,} points | RMSE: {np.sqrt(np.mean(r_diff**2)):.4f} °C | MAE: {np.mean(np.abs(r_diff)):.4f} °C | Bias: {np.mean(r_diff):+.4f} °C | r: {np.corrcoef(g['model_temperature'], g['observed_temperature'])[0,1]:.4f}")

# Profile-level metrics
print("\n--- Profile-level Metrics ---")
profile_groups = df.groupby(["argo_id", "time"])
n_profiles = len(profile_groups)
print(f"Total Unique In-Situ Profiles: {n_profiles}")
prof_rmses = []
prof_maes = []
prof_biases = []
for _, prof in profile_groups:
    p_diff = prof["model_temperature"] - prof["observed_temperature"]
    prof_rmses.append(np.sqrt(np.mean(p_diff**2)))
    prof_maes.append(np.mean(np.abs(p_diff)))
    prof_biases.append(np.mean(p_diff))

print(f"Profile-Level RMSE (Mean ± Std): {np.mean(prof_rmses):.4f} ± {np.std(prof_rmses):.4f} °C")
print(f"Profile-Level MAE  (Mean ± Std): {np.mean(prof_maes):.4f} ± {np.std(prof_maes):.4f} °C")
print(f"Profile-Level Bias (Mean ± Std): {np.mean(prof_biases):+.4f} ± {np.std(prof_biases):.4f} °C")
