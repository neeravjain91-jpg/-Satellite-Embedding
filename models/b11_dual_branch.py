"""
models/b11_dual_branch.py
B11: Unified Dual-Branch Spatiotemporal Architecture for Subsurface Ocean Temperature Reconstruction
Exploratory Investigation for Joint Mixed-Layer and Subsurface Reconstruction

Scientific Rationale:
- Upper Ocean / Mixed Layer (0-30m, 5 depths: 0, 5, 10, 20, 30m):
  Coupled strongly to high-frequency surface atmospheric forcing (wind stress, SST, SSS, SSH).
  Direct neural regression (Branch A) captures high-frequency dynamic variability without
  damping from static climatology.
- Subsurface & Thermocline (50-1000m, 10 depths: 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000m):
  Decoupled from high-frequency diurnal/synoptic surface noise; dominated by slow baroclinic
  stratification and planetary waves.
  Residual learning relative to training climatology (Branch B) with deep monotonicity regularization
  (z >= 100m) anchors the deep profile and eliminates unphysical surface noise propagation.
- Differentiable Interface Transition:
  Coupled via end-to-end backpropagation with optional interface gradient regularizer (L_trans)
  between 30m and 50m, eliminating the need for post-hoc heuristic blending tables.
- Architecture:
  Canonical Spatiotemporal Backbone: Conv2D (patch 3x3) + 2-layer GRU (T=5, hidden 128) + LayerNorm (128).
  Shared decoder stem (Linear 128 -> 64, ReLU) + Branch A (Linear 64 -> 5) + Branch B (Linear 64 -> 10).
  Total parameter count: exactly 203,791 parameters (100% parameter-matched to certified B8/B9/B10).
"""

import os
import sys
import copy
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from preprocessing.canonical_grid import CANONICAL_DEPTHS
from models.baselines import BaseBaselineModel, B1_Climatology
from models.b9_residual import enforce_deterministic_environment, create_deterministic_dataloader


def compute_deep_monotonicity_loss(pred_abs, mask, d_start=7, depth_levels=CANONICAL_DEPTHS):
    """
    Computes deep-layer thermal monotonicity penalty strictly below the permanent thermocline (z >= 100m).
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
            temp_diff = pred_abs[pair_mask, d + 1] - pred_abs[pair_mask, d]
            inversion = torch.relu(temp_diff)
            scale = delta_z / 100.0
            reg_loss = reg_loss + torch.sum((inversion / scale) ** 2)
            n_pairs += torch.sum(pair_mask).item()
            
    if n_pairs > 0:
        return reg_loss / n_pairs
    return torch.tensor(0.0, device=pred_abs.device)


def compute_interface_transition_loss(pred_abs, clim_ref, mask, d_shallow=4, d_deep=5, depth_levels=CANONICAL_DEPTHS):
    """
    Computes interface transition penalty across the mixed-layer/thermocline boundary (30m to 50m).
    Penalizes deviations of the reconstructed vertical temperature step from climatological background stratification.
    
    Parameters:
        pred_abs: [B, 15] reconstructed absolute temperature
        clim_ref: [B, 15] background training climatology
        mask: [B, 15] boolean validity mask
        d_shallow: index of shallow interface depth (default 4 -> 30m)
        d_deep: index of deep interface depth (default 5 -> 50m)
    """
    pair_mask = mask[:, d_shallow] & mask[:, d_deep]
    if not torch.any(pair_mask):
        return torch.tensor(0.0, device=pred_abs.device)
    
    delta_z = (depth_levels[d_deep] - depth_levels[d_shallow]) / 10.0 # scale factor (20m / 10m = 2.0)
    pred_step = (pred_abs[pair_mask, d_deep] - pred_abs[pair_mask, d_shallow]) / delta_z
    clim_step = (clim_ref[pair_mask, d_deep] - clim_ref[pair_mask, d_shallow]) / delta_z
    
    return torch.mean((pred_step - clim_step) ** 2)


class B11_DualBranchNet(nn.Module):
    """
    Unified Dual-Branch Neural Architecture for Subsurface Ocean Temperature Reconstruction.
    
    Backbone:
      - Spatial Conv2D Tokenizer: [B*T, 7, 3, 3] -> [B*T, 64]
      - Temporal 2-layer GRU: [B, T, 64] -> Latent Embedding [B, 128]
      - Bottleneck LayerNorm: [B, 128]
      
    Decoder Heads:
      - Shared Stem: Linear(128, 64) -> ReLU
      - Head A (Surface Direct): Linear(64, 5) -> predicts absolute theta for 0..30m (5 depths)
      - Head B (Subsurface Residual): Linear(64, 10) -> predicts residual Delta_theta for 50..1000m (10 depths)
      
    Total Parameters: exactly 203,791 (matching canonical B8, B9, B10).
    """
    def __init__(self, in_channels=7, patch_size=3, window_size=5, embed_dim=128,
                 mode="direct_split", learnable_gate=False):
        super().__init__()
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.mode = mode
        self.learnable_gate = learnable_gate
        
        # Time-distributed Spatial Conv2D Encoder (20,736 params)
        self.spatial_encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )
        
        # Temporal GRU Sequence Encoder (173,568 params)
        self.temporal_encoder = nn.GRU(
            input_size=64,
            hidden_size=embed_dim,
            num_layers=2,
            batch_first=True
        )
        
        # Latent Bottleneck Normalization (256 params)
        self.bottleneck_norm = nn.LayerNorm(embed_dim)
        
        # Shared Decoder Stem (8,256 params)
        self.decoder_stem = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU()
        )
        
        if self.mode == "direct_split":
            # Branch A: 0, 5, 10, 20, 30m (5 depths -> 325 params)
            self.head_surface = nn.Linear(64, 5)
            # Branch B: 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000m (10 depths -> 650 params)
            self.head_subsurface = nn.Linear(64, 10)
        elif self.mode == "gated_transition":
            # Branch A predicts 0..50m (6 depths -> 390 params)
            self.head_surface = nn.Linear(64, 6)
            # Branch B predicts 30..1000m (11 depths -> 715 params)
            self.head_subsurface = nn.Linear(64, 11)
            if learnable_gate:
                # Learnable mixing logits for 30m and 50m
                self.alpha_logits = nn.Parameter(torch.tensor([0.0, 1.386])) # sigmoid(0)=0.5, sigmoid(1.386)=0.8
            else:
                # Fixed mixing weights matching Hybrid D1 schedule
                self.register_buffer("alpha_gate", torch.tensor([0.5, 0.8], dtype=torch.float32))
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def encode(self, x):
        """Extracts latent spatiotemporal bottleneck vector [B, embed_dim]."""
        B, T, C, P_h, P_w = x.shape
        x_flat = x.view(B * T, C, P_h, P_w)
        spatial_tokens = self.spatial_encoder(x_flat) # [B * T, 64]
        spatial_seq = spatial_tokens.view(B, T, 64)   # [B, T, 64]
        
        out, h_n = self.temporal_encoder(spatial_seq)
        embedding = h_n[-1]                           # [B, embed_dim]
        embedding = self.bottleneck_norm(embedding)   # [B, embed_dim]
        return embedding

    def forward(self, x, y_clim):
        """
        Forward pass producing full 15-depth physical temperature prediction.
        
        Parameters:
            x: [B, T, C, P, P] spatiotemporal input tensor
            y_clim: [B, 15] training climatology reference tensor
            
        Returns:
            y_pred: [B, 15] absolute physical temperature in °C
            components: dict with branch intermediate predictions
        """
        embedding = self.encode(x)
        stem = self.decoder_stem(embedding)
        
        if self.mode == "direct_split":
            # Branch A: direct surface temperature (0..30m, 5 depths)
            y_surf = self.head_surface(stem)
            # Branch B: subsurface residual anomaly (50..1000m, 10 depths)
            delta_deep = self.head_subsurface(stem)
            # Reconstruct absolute subsurface temperature
            y_deep = y_clim[:, 5:] + delta_deep
            # Concatenate along depth dimension
            y_pred = torch.cat([y_surf, y_deep], dim=1)
            
            components = {
                "y_surf": y_surf,
                "delta_deep": delta_deep,
                "y_deep": y_deep,
                "embedding": embedding
            }
            return y_pred, components
            
        elif self.mode == "gated_transition":
            y_surf_all = self.head_surface(stem)         # [B, 6] for 0..50m
            delta_deep_all = self.head_subsurface(stem)   # [B, 11] for 30..1000m
            y_deep_all = y_clim[:, 4:] + delta_deep_all  # [B, 11]
            
            if self.learnable_gate:
                alpha = torch.sigmoid(self.alpha_logits) # [2]
            else:
                alpha = self.alpha_gate                  # [2]
                
            # Depths 0..3 (0..20m): 100% surface head
            y_0_3 = y_surf_all[:, :4]
            # Depth 4 (30m): blended
            y_4 = (1.0 - alpha[0]) * y_surf_all[:, 4:5] + alpha[0] * y_deep_all[:, 0:1]
            # Depth 5 (50m): blended
            y_5 = (1.0 - alpha[1]) * y_surf_all[:, 5:6] + alpha[1] * y_deep_all[:, 1:2]
            # Depths 6..14 (75..1000m): 100% deep residual head
            y_6_14 = y_deep_all[:, 2:]
            
            y_pred = torch.cat([y_0_3, y_4, y_5, y_6_14], dim=1)
            
            components = {
                "y_surf": y_surf_all,
                "delta_deep": delta_deep_all,
                "alpha": alpha,
                "embedding": embedding
            }
            return y_pred, components


class B11_UnifiedDualBranchModel(BaseBaselineModel):
    """
    B11: Unified Dual-Branch Spatiotemporal Embedding Model.
    
    Combines:
    1. Direct regression for upper mixed layer (0-30m) to preserve B8's surface precision.
    2. Climatology-guided residual learning for subsurface/thermocline (50-1000m) to preserve B9/B10's deep precision.
    3. Deep thermal monotonicity regularizer (z >= 100m, lambda_mono=0.01).
    4. Differentiable interface transition coupling across 30m-50m boundary.
    """
    def __init__(self, in_features=7, patch_size=3, window_size=5, embed_dim=128,
                 out_features=15, lr=1e-3, seed=42, climatology_model=None,
                 mode="direct_split", learnable_gate=False,
                 lambda_mono=0.01, lambda_trans=0.0, d_start_mono=7, **kwargs):
        super().__init__("B11", "Unified Dual-Branch Embedding Model", **kwargs)
        self.in_features = in_features
        self.patch_size = patch_size
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.out_features = out_features
        self.lr = lr
        self.seed = seed
        self.mode = mode
        self.learnable_gate = learnable_gate
        self.lambda_mono = lambda_mono
        self.lambda_trans = lambda_trans
        self.d_start_mono = d_start_mono
        self.depth_levels = CANONICAL_DEPTHS
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        enforce_deterministic_environment(seed)
        
        self.net = B11_DualBranchNet(
            in_channels=in_features,
            patch_size=patch_size,
            window_size=window_size,
            embed_dim=embed_dim,
            mode=mode,
            learnable_gate=learnable_gate
        ).to(self.device)
        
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
        raise ValueError("Unsupported input format for B11_UnifiedDualBranchModel")

    def fit(self, train_data, val_data=None, train_clim=None, val_clim=None, epochs=4, batch_size=1024, verbose=True):
        """
        Fits B11 on training data with unified dual-branch loss.
        """
        enforce_deterministic_environment(self.seed)
        
        # 1. Training climatology reference
        if self.climatology_model is None:
            if verbose:
                print("Fitting training-only B1 spatial-depth climatology reference...")
            self.climatology_model = B1_Climatology()
            self.climatology_model.fit(train_data)
            
        if train_clim is None:
            y_clim_train = self.climatology_model.predict(train_data)
        else:
            y_clim_train = train_clim
        
        if val_data is not None and val_clim is None:
            val_clim = self.climatology_model.predict(val_data)
            
        # 2. Prepare tensors
        X_c = self._prepare_cubes(train_data)
        # Zero out invalid entries to prevent 0 * NaN = NaN gradient poisoning in PyTorch autograd
        Y_clean = np.where(train_data["mask"], train_data["Y"], 0.0)
        Y_raw = torch.tensor(Y_clean, dtype=torch.float32)
        M_t = torch.tensor(train_data["mask"], dtype=torch.bool)
        Y_clim_clean = np.where(train_data["mask"], y_clim_train, 0.0)
        Y_clim_t = torch.tensor(Y_clim_clean, dtype=torch.float32)
        
        dataset = TensorDataset(X_c, Y_raw, M_t, Y_clim_t)
        loader = create_deterministic_dataloader(dataset, batch_size=batch_size, shuffle=True, seed=self.seed)
        
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        
        self.training_history = []
        self.best_val_rmse = float("inf")
        self.best_checkpoint_state = None
        self.is_fitted = True
        
        for ep in range(epochs):
            self.net.train()
            ep_loss_sum = 0.0
            ep_loss_surf_sum = 0.0
            ep_loss_deep_sum = 0.0
            ep_loss_trans_sum = 0.0
            ep_loss_mono_sum = 0.0
            n_batches = 0
            
            for bx, by_raw, bm, by_clim in loader:
                bx = bx.to(self.device)
                by_raw = by_raw.to(self.device)
                bm = bm.to(self.device)
                by_clim = by_clim.to(self.device)
                
                optimizer.zero_grad()
                pred_abs, comp = self.net(bx, by_clim)
                
                # Primary Reconstruction Loss (Masked MSE)
                diff_sq = (pred_abs - by_raw) ** 2
                valid_diff = diff_sq[bm]
                primary_loss = torch.mean(valid_diff) if len(valid_diff) > 0 else torch.tensor(0.0, device=self.device)
                
                total_loss = primary_loss
                
                # Optional Interface Transition Loss
                loss_trans = torch.tensor(0.0, device=self.device)
                if self.lambda_trans > 0:
                    loss_trans = compute_interface_transition_loss(
                        pred_abs, by_clim, bm, d_shallow=4, d_deep=5, depth_levels=self.depth_levels
                    )
                    total_loss = total_loss + self.lambda_trans * loss_trans
                    
                # Optional Deep Monotonicity Regularizer (z >= 100m)
                loss_mono = torch.tensor(0.0, device=self.device)
                if self.lambda_mono > 0:
                    loss_mono = compute_deep_monotonicity_loss(
                        pred_abs, bm, d_start=self.d_start_mono, depth_levels=self.depth_levels
                    )
                    total_loss = total_loss + self.lambda_mono * loss_mono
                    
                total_loss.backward()
                optimizer.step()
                
                ep_loss_sum += total_loss.item()
                ep_loss_trans_sum += loss_trans.item()
                ep_loss_mono_sum += loss_mono.item()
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

    def predict(self, eval_data, batch_size=2048, y_clim=None):
        """Reconstructs full 15-depth absolute temperature in °C."""
        if self.net is None:
            raise RuntimeError("Model net is not initialized.")
        if y_clim is None:
            if self.climatology_model is None:
                raise RuntimeError("Climatology model reference is missing.")
            y_clim = self.climatology_model.predict(eval_data)
            
        self.net.eval()
        X_c = self._prepare_cubes(eval_data)
        Y_clim_t = torch.tensor(y_clim, dtype=torch.float32)
        
        loader = DataLoader(TensorDataset(X_c, Y_clim_t), batch_size=batch_size, shuffle=False)
        preds = []
        with torch.no_grad():
            for bx, by_clim in loader:
                bx = bx.to(self.device)
                by_clim = by_clim.to(self.device)
                p, _ = self.net(bx, by_clim)
                preds.append(p.cpu().numpy())
        return np.vstack(preds)

    def evaluate_rmse(self, eval_data, y_clim=None, batch_size=2048):
        """Computes unweighted column-averaged RMSE across valid entries."""
        y_pred = self.predict(eval_data, batch_size=batch_size, y_clim=y_clim)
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
        meta.update({
            "backend": "torch",
            "model_id": "B11",
            "model_name": "Unified Dual-Branch Embedding Model",
            "embed_dim": self.embed_dim,
            "patch_size": self.patch_size,
            "window_size": self.window_size,
            "mode": self.mode,
            "learnable_gate": self.learnable_gate,
            "parameters": self.parameter_count(),
            "device": self.device,
            "lambda_mono": self.lambda_mono,
            "lambda_trans": self.lambda_trans,
            "d_start_mono": self.d_start_mono,
            "seed": self.seed
        })
        return meta
