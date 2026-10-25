"""
scripts/test_weighting_schemes.py
Examines different depth-weighting schemes and their mathematical properties:
1. Scheme 1 (Soft Inverse-Spread on Raw Targets): w_d = 1 / (sigma_raw_d)^0.5, normalized sum = 15
2. Scheme 2 (Soft Inverse-Spread on Residual Targets): w_d = 1 / (sigma_res_d)^0.5, normalized sum = 15
3. Scheme 3 (Surface-Prioritized Profile): Gives extra emphasis to 0-30m mixed layer
"""

import numpy as np
import json

with open("results/exploratory/b10_phase1_audit.json", "r") as f:
    d = json.load(f)

depths = np.array(d["depths"])
s_raw = np.array(d["sigma_raw_train"])
s_res = np.array(d["sigma_residual_train"])

# Scheme 1: w_d = 1 / (s_raw)^0.5, normalized
w_raw_soft = 1.0 / (s_raw ** 0.5)
w_raw_soft = w_raw_soft * (15.0 / np.sum(w_raw_soft))

# Scheme 2: w_d = 1 / (s_res)^0.5, normalized
w_res_soft = 1.0 / (s_res ** 0.5)
w_res_soft = w_res_soft * (15.0 / np.sum(w_res_soft))

# Scheme 3: Surface-Mixed-Layer emphasis (restoring B8 surface fidelity)
# Weights: 0-30m = 1.5x, 50-200m = 1.0x, 300-1000m = 0.7x, normalized
w_surf = np.array([1.6, 1.6, 1.5, 1.4, 1.2, 1.0, 1.0, 1.0, 1.0, 1.0, 0.9, 0.8, 0.7, 0.7, 0.6])
w_surf = w_surf * (15.0 / np.sum(w_surf))

print(f"{'Depth':>8} | {'sigma_raw':>10} | {'w_raw_soft':>12} | {'sigma_res':>10} | {'w_res_soft':>12} | {'w_surf_prior':>14}")
print("-" * 75)
for i in range(15):
    print(f"{depths[i]:7.1f}m | {s_raw[i]:10.4f} | {w_raw_soft[i]:12.4f} | {s_res[i]:10.4f} | {w_res_soft[i]:12.4f} | {w_surf[i]:14.4f}")
