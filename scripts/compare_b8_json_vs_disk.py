import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath("."))
from preprocessing.tabular_dataset import load_tabular_dataset

with open("results/B8.json") as f:
    b8_json = json.load(f)

dataset = load_tabular_dataset(build_context=False)
test_data = dataset["test"]
val_data = dataset["val"]

b8_test_preds = np.load("results/exploratory/b8_test_predictions.npy")
b8_val_preds = np.load("results/exploratory/b8_val_predictions.npy")

test_json_depths = [e["rmse"] for e in b8_json["test"]["depth_breakdown"]]
test_disk_depths = []
for d in range(15):
    m = test_data["mask"][:, d]
    diff = b8_test_preds[m, d] - test_data["Y"][m, d]
    test_disk_depths.append(float(np.sqrt(np.mean(diff ** 2))))

print("=== B8 TEST DEPTH-BY-DEPTH COMPARISON ===")
print(f"{'Depth':>8} | {'B8.json':>10} | {'Disk .npy':>10} | {'Diff':>10}")
print("-" * 45)
for d in range(15):
    print(f"{d:8d} | {test_json_depths[d]:10.4f} | {test_disk_depths[d]:10.4f} | {test_disk_depths[d] - test_json_depths[d]:+10.4f}")

print(f"Mean B8.json:   {np.mean(test_json_depths):.4f}")
print(f"Mean Disk .npy: {np.mean(test_disk_depths):.4f}")

val_json_depths = [e["rmse"] for e in b8_json["validation"]["depth_breakdown"]]
val_disk_depths = []
for d in range(15):
    m = val_data["mask"][:, d]
    diff = b8_val_preds[m, d] - val_data["Y"][m, d]
    val_disk_depths.append(float(np.sqrt(np.mean(diff ** 2))))

print("\n=== B8 VALIDATION DEPTH-BY-DEPTH COMPARISON ===")
print(f"{'Depth':>8} | {'B8.json':>10} | {'Disk .npy':>10} | {'Diff':>10}")
print("-" * 45)
for d in range(15):
    print(f"{d:8d} | {val_json_depths[d]:10.4f} | {val_disk_depths[d]:10.4f} | {val_disk_depths[d] - val_json_depths[d]:+10.4f}")

print(f"Mean B8.json:   {np.mean(val_json_depths):.4f}")
print(f"Mean Disk .npy: {np.mean(val_disk_depths):.4f}")
