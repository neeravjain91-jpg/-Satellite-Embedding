import json

with open("results/2019/generalization_2019_evaluation_a_results.json", "r") as f:
    res19 = json.load(f)

print("=== 2019 EVALUATION A (252 DAYS) MASTER RESULTS ===")
for m_id, m in res19["model_metrics"].items():
    print(f"{m_id:15s}: Unw RMSE = {m['overall_unweighted_rmse']:.4f} °C | Pooled = {m['pooled_rmse']:.4f} °C | MAE = {m['overall_unweighted_mae']:.4f} °C | Bias = {m['overall_unweighted_bias']:+.4f} °C")
    print(f"                 0-30m = {m['surface_rmse_0_30m']:.4f} °C | 50-200m = {m['thermocline_rmse_50_200m']:.4f} °C | 300-1000m = {m['deep_rmse_300_1000m']:.4f} °C | Deep Inv = {m['deep_inversion_pct']:.2f}%")
    print(f"                 AS = {m['regional_rmse']['arabian_sea']:.4f} °C | BoB = {m['regional_rmse']['bay_of_bengal']:.4f} °C | Kappa = {m['thermal_regimes']['cohen_kappa']:.4f} | Within-1 = {m['thermal_regimes']['within_1_bin_pct']:.2f}%")

print("\n=== 2019 BOOTSTRAP VS B8 ===")
for c_id, b in res19.get("paired_bootstrap_vs_b8", {}).items():
    print(f"{c_id:15s}: Delta RMSE = {b['mean_difference_rmse']:+.4f} °C | 95% CI: [{b['ci_95_lower']:+.4f}, {b['ci_95_upper']:+.4f}] | p = {b.get('p_value_display', b.get('p_value'))}")
