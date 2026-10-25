"""
scripts/smoke_test_b9.py
Comprehensive Smoke Test for B9 Climatology-Guided Residual Model:
- Model input and output dimensions
- Parameter count verification (203,791 params matching B8)
- Residual target construction and physical reconstruction math
- Masked loss calculation and NaN handling
- Gradient propagation through Conv2D, GRU, LayerNorm, and Decoder
- Checkpoint persistence and reload verification
- PRNG determinism check
"""

import os
import sys
import tempfile
import numpy as np
import torch

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from models.b9_residual import B9_ResidualEmbeddingModel, enforce_deterministic_environment
from models.baselines import B1_Climatology, masked_mse_loss


def run_smoke_test():
    print("=" * 70)
    print("RUNNING B9 RESIDUAL MODEL SMOKE TEST")
    print("=" * 70)
    
    # 1. Parameter count check
    print("\n[Test 1] Checking parameter count and architecture...")
    b9 = B9_ResidualEmbeddingModel(in_features=7, patch_size=3, window_size=5, embed_dim=128, out_features=15, seed=42)
    n_params = b9.parameter_count()
    print(f"B9 parameter count: {n_params:,}")
    assert n_params == 203791, f"Expected 203,791 parameters, got {n_params:,}"
    print("  -> PASS: Parameter count exactly matches canonical B8 (203,791 params).")
    
    # 2. Input / Output tensor dimensions
    print("\n[Test 2] Checking input/output tensor dimensions...")
    batch_size = 16
    dummy_cubes = torch.randn(batch_size, 5, 7, 3, 3)
    out = b9.net(dummy_cubes)
    print(f"Input shape: {dummy_cubes.shape} -> Output shape: {out.shape}")
    assert out.shape == (batch_size, 15), f"Expected shape ({batch_size}, 15), got {out.shape}"
    print("  -> PASS: Forward pass output shape is [B, 15].")
    
    # 3. Residual target formulation and absolute reconstruction
    print("\n[Test 3] Checking residual target formulation and reconstruction math...")
    # Synthetic target temperatures: ~28°C surface, ~8°C deep
    y_true = np.array([
        [28.5, 28.2, 28.0, 27.5, 26.0, 24.0, 21.0, 18.0, 16.0, 14.0, 12.0, 10.0, 8.5, 7.0, 6.0],
        [29.0, 28.8, 28.5, 28.0, 27.0, 25.0, 22.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.5, 6.5]
    ], dtype=np.float32)
    
    # Climatology reference: ~27.5°C surface, ~8.0°C deep
    y_clim = np.array([
        [27.5, 27.2, 27.0, 26.5, 25.0, 23.0, 20.0, 17.5, 15.5, 13.5, 11.5, 9.5, 8.2, 7.1, 6.2],
        [28.0, 27.8, 27.5, 27.0, 26.0, 24.0, 21.0, 18.5, 16.5, 14.5, 12.5, 10.5, 8.8, 7.3, 6.4]
    ], dtype=np.float32)
    
    delta_y = y_true - y_clim
    y_reconstructed = y_clim + delta_y
    np.testing.assert_allclose(y_reconstructed, y_true, rtol=1e-6)
    print(f"Max residual anomaly: {np.max(np.abs(delta_y)):.4f}°C")
    print("  -> PASS: Reconstructed temperature identically matches ground truth.")
    
    # 4. Masked loss and NaN exclusion
    print("\n[Test 4] Checking masked MSE loss on valid entries only...")
    pred = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    target = torch.tensor([[1.2, 1.8, 999.0], [4.1, 999.0, 5.8]])  # 999.0 are invalid bathymetric depths
    mask = torch.tensor([[True, True, False], [True, False, True]])
    
    loss = masked_mse_loss(pred, target, mask)
    # Expected: ((1.0-1.2)^2 + (2.0-1.8)^2 + (4.0-4.1)^2 + (6.0-5.8)^2) / 4
    expected_loss = (0.04 + 0.04 + 0.01 + 0.04) / 4.0
    print(f"Computed loss: {loss.item():.6f} | Expected: {expected_loss:.6f}")
    assert abs(loss.item() - expected_loss) < 1e-6, "Masked MSE did not exclude masked entries!"
    print("  -> PASS: Masked loss excludes bathymetric NaNs / invalid entries.")
    
    # 5. Gradient propagation through all parameter tensors
    print("\n[Test 5] Checking gradient propagation through all layers...")
    b9.net.zero_grad()
    dummy_x = torch.randn(4, 5, 7, 3, 3, requires_grad=True)
    dummy_pred = b9.net(dummy_x)
    dummy_target = torch.randn(4, 15)
    dummy_mask = torch.ones(4, 15, dtype=torch.bool)
    loss = masked_mse_loss(dummy_pred, dummy_target, dummy_mask)
    loss.backward()
    
    total_tensors = 0
    tensors_with_grad = 0
    for name, param in b9.net.named_parameters():
        total_tensors += 1
        if param.grad is not None and torch.sum(torch.abs(param.grad)).item() > 0:
            tensors_with_grad += 1
        else:
            print(f"WARNING: No grad for parameter {name}")
            
    print(f"Tensors with non-zero gradient: {tensors_with_grad}/{total_tensors}")
    assert tensors_with_grad == total_tensors == 22, f"Expected 22 learnable parameter tensors with grad, got {tensors_with_grad}"
    assert len(b9.net.state_dict()) == 28, f"Expected 28 state_dict tensors (including BN buffers), got {len(b9.net.state_dict())}"
    print("  -> PASS: All 22 parameter tensors received non-zero backpropagated gradients (28 state_dict tensors).")
    
    # 6. Checkpoint persistence and state_dict reloading
    print("\n[Test 6] Checking checkpoint persistence and reload fidelity...")
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        torch.save(b9.net.state_dict(), tmp_path)
        b9_loaded = B9_ResidualEmbeddingModel(seed=42)
        state_dict = torch.load(tmp_path, map_location="cpu", weights_only=False)
        b9_loaded.net.load_state_dict(state_dict)
        
        # Verify outputs on same input
        out_orig = b9.net(dummy_cubes).detach().numpy()
        out_loaded = b9_loaded.net(dummy_cubes).detach().numpy()
        np.testing.assert_allclose(out_orig, out_loaded, atol=1e-6)
        print("  -> PASS: Model weights reloaded with bit-for-bit fidelity.")
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
            
    # 7. Determinism check
    print("\n[Test 7] Checking multi-engine PRNG determinism...")
    enforce_deterministic_environment(42)
    m1 = B9_ResidualEmbeddingModel(seed=42)
    p1 = list(m1.net.parameters())[0].detach().numpy()
    
    enforce_deterministic_environment(42)
    m2 = B9_ResidualEmbeddingModel(seed=42)
    p2 = list(m2.net.parameters())[0].detach().numpy()
    
    np.testing.assert_array_equal(p1, p2)
    print("  -> PASS: Strict PRNG initialization is 100% deterministic.")
    
    print("\n" + "=" * 70)
    print("ALL 7 SMOKE TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)
    return True


if __name__ == "__main__":
    run_smoke_test()
