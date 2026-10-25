import os
import sys
import hashlib
import json

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

artifacts = [
    "reports/exploratory/HYBRID_B8_B9_B10_RESULTS.md",
    "scripts/evaluate_hybrid_depth_ensemble.py",
    "scripts/reconcile_b8_b9_b10_metrics.py",
    "results/exploratory/hybrid_ensemble_results.json",
    "results/exploratory/b8_b9_b10_reconciliation.json",
    "results/exploratory/hybrid_candidate_d1_val_predictions.npy",
    "results/exploratory/hybrid_candidate_d1_test_predictions.npy",
    "results/exploratory/b8_val_predictions.npy",
    "results/exploratory/b8_test_predictions.npy",
    "results/exploratory/b9_val_predictions.npy",
    "results/exploratory/b9_test_predictions.npy",
    "results/exploratory/b10_val_predictions.npy",
    "results/exploratory/b10_test_predictions.npy",
    "results/exploratory/b8_checkpoint.pt",
    "results/exploratory/b9_checkpoint.pt",
    "results/exploratory/b10_checkpoint.pt",
    "results/B8.json",
    "results/master_benchmark_summary.json"
]

print(f"{'Artifact':<60} | {'Size (bytes)':>12} | {'SHA-256'}")
print("-" * 145)

results = {}
for rel_path in artifacts:
    full_path = os.path.join(repo_root, rel_path)
    if os.path.exists(full_path):
        size = os.path.getsize(full_path)
        sha = sha256_file(full_path)
        print(f"{rel_path:<60} | {size:12,d} | {sha}")
        results[rel_path] = {"size": size, "sha256": sha}
    else:
        print(f"{rel_path:<60} | {'MISSING':>12} | N/A")
        results[rel_path] = None

out_file = os.path.join(repo_root, "results", "exploratory", "phase1_artifact_audit.json")
with open(out_file, "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved artifact audit to {out_file}")
