"""
models/b10_depth_aware.py
B10: Depth-Aware Climatology-Guided Residual Spatiotemporal Embedding Model
Exploratory Investigation for Subsurface Ocean Temperature Reconstruction

Mathematical Formulation:
- Residual Target: Delta_theta(z, lat, lon, t) = theta_target(z, lat, lon, t) - theta_clim(z, lat, lon)
- Absolute Reconstruction: theta_hat(z, lat, lon, t) = theta_clim(z, lat, lon) + Delta_theta_hat(z, lat, lon, t)
- Depth-Weighted Loss:
    L_weighted = sum_{i, d} w_d * M_{i,d} * (Delta_theta_hat_{i,d} - Delta_theta_{i,d})^2 / sum_{i, d} w_d * M_{i,d}
  where w_d are depth-dependent weights normalized such that sum_{d=1}^{15} w_d = 15.0.
- Optional Deep-Layer Thermal Monotonicity Regularizer (z >= z_start, default 100m):
    L_deep_mono = (1 / B) * sum_{i} sum_{d >= d_start}^{13} M_{i,d} * M_{i,d+1} * [ReLU(theta_hat_{i, d+1} - theta_hat_{i, d}) / Delta_z_d]^2
  Exempts upper-ocean barrier layers (0-75m) where natural physical temperature inversions occur.
- Architecture: Canonical SpatiotemporalEmbeddingNet (203,791 parameters).
"""

import os
import sys
import copy
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_DEPTHS
from models.baselines import (
    BaseBaselineModel,
    SpatiotemporalEmbeddingNet,
    B1_Climatology
)
from models.b9_residual import enforce_deterministic_environment, create_deterministic_dataloader


def compute_depth_weighted_loss(pred_delta, target_delta, mask, depth_weights=None):
    """
    Computes depth-weighted masked MSE loss on valid targets.
    
    Parameters:
        pred_delta: [B, 15] predicted residual anomaly
        target_delta: [B, 15] target residual anomaly
        mask: [B, 15] boolean target validity mask
        depth_weights: [15] float tensor of depth weights (normalized to sum to 15.0)
    """
    diff_sq = (pred_delta - target_delta) ** 2
    if depth_weights is not None:
        # Broadcast depth weights: [1, 15]
        w = depth_weights.unsqueeze(0)
        weighted_diff = diff_sq * w
        valid_weights = w.expand_as(mask)[mask]
        total_weight = torch.sum(valid_weights)
        if total_weight > 0:
            return torch.sum(weighted_diff[mask]) / total_weight
        else:
            return torch.tensor(0.0, device=pred_delta.device, requires_grad=True)
    else:
        diff_valid = diff_sq[mask]
        if len(diff_valid) > 0:
            return torch.mean(diff_valid)
        else:
            return torch.tensor(0.0, device=pred_delta.device, requires_grad=True)


def compute_deep_monotonicity_loss(pred_abs, mask, d_start=7, depth_levels=CANONICAL_DEPTHS):
    """
    Computes deep-layer thermal monotonicity penalty strictly below the permanent thermocline:
    Exempts upper ocean (z < 100m, d < 7) where natural salinity-stabilized barrier layers occur.
    
    Parameters:
        pred_abs: [B, 15] reconstructed absolute temperature
        mask: [B, 15] boolean validity mask
        d_start: depth index to start penalty (default 7, corresponds to 100m)
        depth_levels: list of 15 depth values in meters
    """
    B, D = pred_abs.shape
    reg_loss = torch.tensor(0.0, device=pred_abs.device)
    n_pairs = 0
    
    for d in range(d_start, D - 1):
        pair_mask = mask[:, d] & mask[:, d + 1]
        if torch.any(pair_mask):
            delta_z = depth_levels[d + 1] - depth_levels[d]
            # Penalize temperature increase with depth: theta[d+1] > theta[d]
            temp_diff = pred_abs[pair_mask, d + 1] - pred_abs[pair_mask, d]
            inversion = torch.relu(temp_diff)
            # Normalized by vertical spacing in units of 100m
            scale = delta_z / 100.0
            reg_loss = reg_loss + torch.sum((inversion / scale) ** 2)
            n_pairs += torch.sum(pair_mask).item()
            
    if n_pairs > 0:
        return reg_loss / n_pairs
    return torch.tensor(0.0, device=pred_abs.device)


class B10_DepthAwareResidualModel(BaseBaselineModel):
    """
    B10: Depth-Aware Climatology-Guided Residual Spatiotemporal Embedding Model.
    
    Extends B9 with:
    1. Depth-dependent loss weighting (w_d) to counteract thermocline gradient dominance
       and restore near-surface boundary precision.
    2. Scientifically justified deep-layer thermal monotonicity regularization (z >= 100m).
    
    Preserves exact Conv2D + GRU bottleneck architecture of certified B8 (203,791 params).
    """
    def __init__(self, in_features=7, patch_size=3, window_size=5, embed_dim=128,
                 out_features=15, lr=1e-3, seed=42, climatology_model=None,
                 depth_weights=None, lambda_mono=0.0, d_start_mono=7, **kwargs):
        super().__init__("B10", "Depth-Aware Residual Embedding Model", **kwargs)
        self.in_features = in_features
        self.patch_size = patch_size
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.out_features = out_features
        self.lr = lr
        self.seed = seed
        self.lambda_mono = lambda_mono
        self.d_start_mono = d_start_mono
        self.depth_levels = CANONICAL_DEPTHS
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Enforce determinism prior to network instantiation
        enforce_deterministic_environment(seed)
        
        # Canonical B8/B9 backbone (203,791 parameters)
        self.net = SpatiotemporalEmbeddingNet(
            in_channels=in_features,
            patch_size=patch_size,
            window_size=window_size,
            embed_dim=embed_dim,
            out_features=out_features
        ).to(self.device)
        
        # Depth weights: tensor of shape [15], normalized to sum to 15.0
        if depth_weights is not None:
            w_arr = np.asarray(depth_weights, dtype=np.float32)
            assert len(w_arr) == out_features, f"Expected {out_features} weights, got {len(w_arr)}"
            # Normalize to sum to out_features (15.0) to preserve overall loss scale
            w_arr = w_arr * (float(out_features) / np.sum(w_arr))
            self.depth_weights = torch.tensor(w_arr, dtype=torch.float32).to(self.device)
        else:
            self.depth_weights = None
            
        self.climatology_model = climatology_model
        self.training_history = []
        self.best_val_rmse = float("inf")
        self.best_checkpoint_state = None

    def _prepare_cubes(self, data):
        """Prepares [N, T, C, P, P] spatiotemporal cubes tensor."""
        if isinstance(data, torch.Tensor):
            return data
        if isinstance(data, np.ndarray):
            if data.ndim == 5:
                return torch.as_tensor(data, dtype=torch.float32)
            elif data.ndim == 2:
                expanded = np.repeat(np.repeat(data[:, np.newaxis, :, np.newaxis, np.newaxis],
                                               self.patch_size, axis=3), self.patch_size, axis=4)
                expanded = np.repeat(expanded, self.window_size, axis=1)
                return torch.as_tensor(expanded, dtype=torch.float32)
        if isinstance(data, dict):
            if "X_cubes" in data:
                return torch.as_tensor(data["X_cubes"], dtype=torch.float32)
            if "X_norm" in data:
                X = data["X_norm"]
                if X.ndim == 5:
                    return torch.as_tensor(X, dtype=torch.float32)
                elif X.ndim == 2:
                    expanded = np.repeat(np.repeat(X[:, np.newaxis, :, np.newaxis, np.newaxis],
                                                   self.patch_size, axis=3), self.patch_size, axis=4)
                    expanded = np.repeat(expanded, self.window_size, axis=1)
                    return torch.as_tensor(expanded, dtype=torch.float32)
        raise ValueError("Unsupported input format for B10_DepthAwareResidualModel")

    def fit(self, train_data, val_data=None, val_clim=None, epochs=4, batch_size=1024, verbose=True):
        """
        Fits B10 on training data with depth-weighted residual loss.
        """
        enforce_deterministic_environment(self.seed)
        
        # 1. Training climatology reference
        if self.climatology_model is None:
            if verbose:
                print("Fitting training-only B1 spatial-depth climatology reference...")
            self.climatology_model = B1_Climatology()
            self.climatology_model.fit(train_data)
            
        y_clim_train = self.climatology_model.predict(train_data)
        
        if val_data is not None and val_clim is None:
            val_clim = self.climatology_model.predict(val_data)
            
        # 2. Residual targets
        Y_raw = train_data["Y"]
        M_train = train_data["mask"]
        Delta_Y_train = Y_raw - y_clim_train
        Delta_Y_train = np.where(M_train, Delta_Y_train, 0.0)
        
        # 3. DataLoader
        X_c = self._prepare_cubes(train_data)
        dY_t = torch.tensor(Delta_Y_train, dtype=torch.float32)
        M_t = torch.tensor(M_train, dtype=torch.bool)
        Y_clim_t = torch.tensor(y_clim_train, dtype=torch.float32)
        
        dataset = TensorDataset(X_c, dY_t, M_t, Y_clim_t)
        loader = create_deterministic_dataloader(dataset, batch_size=batch_size, shuffle=True, seed=self.seed)
        
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        
        self.training_history = []
        self.best_val_rmse = float("inf")
        self.best_checkpoint_state = None
        self.is_fitted = True
        
        for ep in range(epochs):
            self.net.train()
            ep_loss_sum = 0.0
            n_batches = 0
            
            for bx, by_res, bm, by_clim in loader:
                bx = bx.to(self.device)
                by_res = by_res.to(self.device)
                bm = bm.to(self.device)
                by_clim = by_clim.to(self.device)
                
                optimizer.zero_grad()
                pred_res = self.net(bx)
                
                # Primary depth-weighted loss
                loss = compute_depth_weighted_loss(pred_res, by_res, bm, depth_weights=self.depth_weights)
                
                # Optional deep monotonicity penalty
                if self.lambda_mono > 0:
                    pred_abs = by_clim + pred_res
                    loss_mono = compute_deep_monotonicity_loss(
                        pred_abs, bm, d_start=self.d_start_mono, depth_levels=self.depth_levels
                    )
                    loss = loss + self.lambda_mono * loss_mono
                    
                loss.backward()
                optimizer.step()
                
                ep_loss_sum += loss.item()
                n_batches += 1
                
            avg_train_loss = ep_loss_sum / max(1, n_batches)
            avg_train_rmse = np.sqrt(avg_train_loss)
            
            val_rmse = None
            if val_data is not None:
                val_rmse = self.evaluate_rmse(val_data, y_clim=val_clim)
                if val_rmse < self.best_val_rmse:
                    self.best_val_rmse = val_rmse
                    self.best_checkpoint_state = copy.deepcopy(self.net.state_dict())
                    
            record = {
                "epoch": ep + 1,
                "train_loss": avg_train_loss,
                "train_rmse": avg_train_rmse,
                "val_rmse": val_rmse
            }
            self.training_history.append(record)
            
            if verbose:
                val_str = f" | Val RMSE: {val_rmse:.4f}°C" if val_rmse is not None else ""
                print(f"Epoch {ep+1:2d}/{epochs:2d} - Train Loss: {avg_train_loss:.4f} | Train RMSE: {avg_train_rmse:.4f}°C{val_str}")
                
        if self.best_checkpoint_state is not None:
            self.net.load_state_dict(self.best_checkpoint_state)
            if verbose:
                print(f"Restored best checkpoint with Validation RMSE: {self.best_val_rmse:.4f}°C")
                
        return self

    def predict_residual(self, eval_data, batch_size=2048):
        """Predicts residual temperature anomalies Delta_hat_Y [N, 15] in °C."""
        if self.net is None:
            raise RuntimeError("Model net is not initialized.")
        self.net.eval()
        X_c = self._prepare_cubes(eval_data)
        loader = DataLoader(TensorDataset(X_c), batch_size=batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for (bx,) in loader:
                bx = bx.to(self.device)
                p = self.net(bx).cpu().numpy()
                preds.append(p)
        return np.vstack(preds)

    def predict(self, eval_data, batch_size=2048):
        """Reconstructs absolute physical temperature in °C."""
        if self.climatology_model is None:
            raise RuntimeError("Climatology model reference is missing.")
        y_clim = self.climatology_model.predict(eval_data)
        delta_y = self.predict_residual(eval_data, batch_size=batch_size)
        return y_clim + delta_y

    def evaluate_rmse(self, eval_data, y_clim=None, batch_size=2048):
        """Computes unweighted column-averaged RMSE across valid entries."""
        if y_clim is None:
            y_clim = self.climatology_model.predict(eval_data)
        delta_y = self.predict_residual(eval_data, batch_size=batch_size)
        y_pred = y_clim + delta_y
        y_true = eval_data["Y"]
        mask = eval_data["mask"]
        
        depth_rmses = []
        for d in range(self.out_features):
            m_d = mask[:, d]
            if np.any(m_d):
                diff = y_pred[m_d, d] - y_true[m_d, d]
                depth_rmses.append(np.sqrt(np.mean(diff ** 2)))
        return float(np.mean(depth_rmses))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def metadata(self) -> dict:
        meta = super().metadata()
        weights_list = self.depth_weights.cpu().numpy().tolist() if self.depth_weights is not None else None
        meta.update({
            "backend": "torch",
            "model_id": "B10",
            "model_name": "Depth-Aware Residual Embedding Model",
            "embed_dim": self.embed_dim,
            "patch_size": self.patch_size,
            "window_size": self.window_size,
            "parameters": self.parameter_count(),
            "device": self.device,
            "depth_weights": weights_list,
            "lambda_mono": self.lambda_mono,
            "d_start_mono": self.d_start_mono,
            "seed": self.seed
        })
        return meta
