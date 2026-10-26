import json

with open("results/2021/generalization_2021_evaluation_b_results.json", "r") as f:
    res = json.load(f)

meta = res["metadata"]
print(f"=== 2021 EVALUATION B METRICS ({meta['start_date']} to {meta['end_date']}, {meta['days_count']} days, {meta['total_column_samples']:,} samples) ===")

print("\n--- MASTER PERFORMANCE TABLE (EVALUATION B: FULL YEAR 365 DAYS) ---")
print(f"{'Model':15s} | {'Unw RMSE':9s} | {'Pooled':8s} | {'MAE':7s} | {'Bias':8s} | {'0-30m':7s} | {'50-200m':8s} | {'300-1000m':10s} | {'Deep Inv':8s} | {'Kappa':7s} | {'Within-1':8s}")
print("-" * 125)

for m_id, m in res["model_metrics"].items():
    print(f"{m_id:15s} | {m['overall_unweighted_rmse']:7.4f} °C | {m['pooled_rmse']:6.4f} °C | {m['overall_unweighted_mae']:5.4f} °C | {m['overall_unweighted_bias']:+6.4f} °C | {m['surface_rmse_0_30m']:5.4f} °C | {m['thermocline_rmse_50_200m']:6.4f} °C | {m['deep_rmse_300_1000m']:8.4f} °C | {m['deep_inversion_pct']:6.2f}% | {m['thermal_regimes']['cohen_kappa']:5.4f} | {m['thermal_regimes']['within_1_bin_pct']:6.2f}%")

print("\n--- 15 CANONICAL DEPTHS RMSE (°C) ---")
depths = [0.494, 9.573, 21.60, 31.80, 45.39, 67.92, 105.0, 150.0, 222.0, 310.0, 420.0, 560.0, 700.0, 850.0, 1000.0]
header = f"{'Depth':10s} | " + " | ".join([f"{m_id:12s}" for m_id in res["model_metrics"].keys()])
print(header)
print("-" * len(header))
for d_idx, d_m in enumerate(depths):
    row = f"{d_m:8.1f} m | "
    for m_id, m in res["model_metrics"].items():
        row += f"{m['depth_wise_rmse'][d_idx]:10.4f} °C | "
    print(row)

print("\n--- REGIONAL RMSE (°C) ---")
for m_id, m in res["model_metrics"].items():
    print(f"{m_id:15s}: Arabian Sea = {m['regional_rmse']['arabian_sea']:.4f} °C | Bay of Bengal = {m['regional_rmse']['bay_of_bengal']:.4f} °C")

print("\n--- PAIRED 7-DAY BLOCK BOOTSTRAP VS CERTIFIED B8 (1,000 RESAMPLES, seed=42) ---")
for c_id, b in res.get("paired_bootstrap_vs_b8", {}).items():
    print(f"{c_id:15s}: Mean Delta RMSE = {b['mean_difference_rmse']:+.4f} °C | 95% CI: [{b['ci_95_lower']:+.4f}, {b['ci_95_upper']:+.4f}] | p = {b.get('p_value_display', b.get('p_value'))} | Exceedances: {b.get('empirical_exceedances', 'N/A')}/1000")
