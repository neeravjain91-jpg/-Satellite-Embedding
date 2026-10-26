import xarray as xr
import pandas as pd
import json
import os

print("--- DATE ALIGNMENT AUDIT ---")
ds_s19 = xr.open_zarr("data/processed/real_ml_dataset_2019_evalA_surface.zarr")
t19 = pd.to_datetime(ds_s19.time.values)
print(f"2019 evalA dates: {len(t19)} steps from {t19[0].strftime('%Y-%m-%d')} to {t19[-1].strftime('%Y-%m-%d')}")

# Check 2020
if os.path.exists("data/processed/standardized_surface_inputs.zarr"):
    ds_s20 = xr.open_zarr("data/processed/standardized_surface_inputs.zarr")
    t20 = pd.to_datetime(ds_s20.time.values)
    print(f"2020 all dates: {len(t20)} steps from {t20[0].strftime('%Y-%m-%d')} to {t20[-1].strftime('%Y-%m-%d')}")
    # 2020 days 0 to 252 (indices 0..252 inclusive = 253 days)
    t20_train = t20[:253]
    print(f"2020 indices 0..252: count={len(t20_train)}, start={t20_train[0].strftime('%Y-%m-%d')}, end={t20_train[-1].strftime('%Y-%m-%d')}")
    # What calendar date corresponds to 252 calendar days from 2020-01-01?
    print(f"2020 exactly 252 calendar days: {t20[251].strftime('%Y-%m-%d')}")
    # 2020-09-09 in 2020 is day index:
    d_sep9_2020 = (pd.to_datetime("2020-09-09") - pd.to_datetime("2020-01-01")).days
    print(f"2020-09-09 day index (0-indexed): {d_sep9_2020} (which is {d_sep9_2020 + 1} calendar days because of 2020-02-29 leap day!)")

with open("results/2019/generalization_2019_evaluation_a_results.json") as f:
    d19 = json.load(f)

print("\n--- RESULTS JSON METADATA ---")
print("Evaluation Period:", d19["metadata"]["evaluation_period"])
print("Start Date:", d19["metadata"]["start_date"])
print("End Date:", d19["metadata"]["end_date"])
print("Days count:", d19["metadata"]["days_count"])
print("Total column samples:", d19["metadata"]["total_column_samples"])
print("Total valid depth samples:", d19["model_metrics"]["B8"]["thermal_regimes"]["total_valid_samples"])

# Check warm-up exclusions in evaluate_2019_generalization.py
# In evaluate_2019_generalization.py:
# causal edge padding is applied for days 0..3: day_offset = np.maximum(b_t - (window_size - 1 - w), 0)
# So NO days or samples were excluded as warm-up! All 252 days (0 to 251) were evaluated.
