"""
scripts/generate_hybrid_d1.py
Reproducible Standalone Generation Script for Hybrid D1 Predictions.

Applies the locked depth-dependent blending schedule:
  alpha = [0.0, 0.0, 0.0, 0.2, 0.5, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
Formula:
  T_hybrid(z) = (1 - alpha(z)) * T_B8(z) + alpha(z) * T_B10(z)
"""

import os
import sys
import json
import hashlib
import numpy as np

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_DEPTHS

def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def generate_hybrid_d1(b8_preds: np.ndarray, b10_preds: np.ndarray) -> np.ndarray:
    """Generates Hybrid D1 predictions from B8 and B10 prediction arrays."""
    assert b8_preds.shape == b10_preds.shape, "Shape mismatch between B8 and B10"
    assert b8_preds.shape[1] == 15, "Expected 15 depth channels"
    
    out = np.zeros_like(b8_preds)
    out[:, 0:3] = b8_preds[:, 0:3]
    out[:, 3] = 0.8 * b8_preds[:, 3] + 0.2 * b10_preds[:, 3]
    out[:, 4] = 0.5 * b8_preds[:, 4] + 0.5 * b10_preds[:, 4]
    out[:, 5] = 0.2 * b8_preds[:, 5] + 0.8 * b10_preds[:, 5]
    out[:, 6:15] = b10_preds[:, 6:15]
    return out

def main():
    print("=" * 80)
    print("HYBRID D1 REPRODUCIBLE GENERATION PIPELINE")
    print("=" * 80)
    
    out_dir = os.path.join(repo_root, "results", "exploratory")
    
    # Validation
    b8_val_p = os.path.join(out_dir, "b8_val_predictions.npy")
    b10_val_p = os.path.join(out_dir, "b10_val_predictions.npy")
    val_out_p = os.path.join(out_dir, "hybrid_candidate_d1_val_predictions.npy")
    
    # Test
    b8_test_p = os.path.join(out_dir, "b8_test_predictions.npy")
    b10_test_p = os.path.join(out_dir, "b10_test_predictions.npy")
    test_out_p = os.path.join(out_dir, "hybrid_candidate_d1_test_predictions.npy")
    
    print("\n[1] Processing Validation Partition...")
    b8_val = np.load(b8_val_p)
    b10_val = np.load(b10_val_p)
    hyb_val = generate_hybrid_d1(b8_val, b10_val)
    np.save(val_out_p, hyb_val)
    print(f"  Generated {val_out_p} ({len(hyb_val):,} rows, SHA-256: {sha256_file(val_out_p)[:16]}...)")
    
    print("\n[2] Processing Test Partition...")
    b8_test = np.load(b8_test_p)
    b10_test = np.load(b10_test_p)
    hyb_test = generate_hybrid_d1(b8_test, b10_test)
    np.save(test_out_p, hyb_test)
    print(f"  Generated {test_out_p} ({len(hyb_test):,} rows, SHA-256: {sha256_file(test_out_p)[:16]}...)")
    
    print("\n[3] Verification Against Locked Config...")
    config_p = os.path.join(out_dir, "hybrid_d1_locked_config.json")
    with open(config_p) as f:
        cfg = json.load(f)
        
    expected_val_sha = cfg["persisted_predictions"]["val_predictions_sha256"]
    expected_test_sha = cfg["persisted_predictions"]["test_predictions_sha256"]
    
    actual_val_sha = sha256_file(val_out_p)
    actual_test_sha = sha256_file(test_out_p)
    
    assert actual_val_sha == expected_val_sha, "Validation SHA-256 mismatch!"
    assert actual_test_sha == expected_test_sha, "Test SHA-256 mismatch!"
    print("  >>> ALL CHECKSUMS MATCH LOCKED CONFIGURATION EXACTLY <<<")

if __name__ == "__main__":
    main()
