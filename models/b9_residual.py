"""
models/b9_residual.py
B9: Climatology-Guided Residual Spatiotemporal Embedding Model
Hypothesis 1 Implementation for Subsurface Ocean Temperature Reconstruction

Mathematical Formulation:
- Training Target: Delta_theta(z, lat, lon, t) = theta_target(z, lat, lon, t) - theta_clim(z, lat, lon)
- Reconstructed Temperature: theta_B9(z, lat, lon, t) = theta_clim(z, lat, lon) + Delta_theta_predicted(z, lat, lon, t)
- Climatology Reference: theta_clim is computed strictly from permissible training targets (Days 0–252),
  preserving canonical land and bathymetric masks.
- Network Architecture: SpatiotemporalEmbeddingNet (Conv2D spatial patch encoder + Causal GRU + Latent Bottleneck).
  Preserves canonical 203,791 parameter budget of certified B8.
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

from models.baselines import (
    BaseBaselineModel,
    SpatiotemporalEmbeddingNet,
    B1_Climatology,
    masked_mse_loss
)


def enforce_deterministic_environment(seed: int = 42):
    """Enforces multi-engine PRNG determinism across Python, NumPy, and PyTorch CPU/CUDA."""
    import random
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        torch.use_deterministic_algorithms(True, warn_only=True)


def create_deterministic_dataloader(dataset, batch_size: int, shuffle: bool = True, seed: int = 42):
    """Creates a PyTorch DataLoader with an isolated, explicitly seeded generator."""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=g,
        num_workers=0,
        pin_memory=False
    )


class B9_ResidualEmbeddingModel(BaseBaselineModel):
    """
    B9: Climatology-Guided Residual Spatiotemporal Embedding Model.
    
    Predicts residual subsurface temperature anomalies relative to a training-only
    spatial-depth climatology reference profile:
        Delta_Y = Y - Y_clim
    
    Reconstructs absolute temperature:
        Y_hat = Y_clim + Delta_Y_hat
        
    Preserves exact Conv2D + GRU bottleneck architecture of certified B8 (203,791 params).
    """
    def __init__(self, in_features=7, patch_size=3, window_size=5, embed_dim=128,
                 out_features=15, lr=1e-3, seed=42, climatology_model=None, **kwargs):
        super().__init__("B9", "Climatology-Guided Residual Embedding Model", **kwargs)
        self.in_features = in_features
        self.patch_size = patch_size
        self.window_size = window_size
        self.embed_dim = embed_dim
        self.out_features = out_features
        self.lr = lr
        self.seed = seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Enforce determinism prior to network instantiation
        enforce_deterministic_environment(seed)
        
        # Exact canonical B8 architecture (203,791 parameters)
        self.net = SpatiotemporalEmbeddingNet(
            in_channels=in_features,
            patch_size=patch_size,
            window_size=window_size,
            embed_dim=embed_dim,
            out_features=out_features
        ).to(self.device)
        
        # Climatology reference model (strictly training-only)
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
                return torch.tensor(data, dtype=torch.float32)
            elif data.ndim == 2:
                warnings.warn(
                    "B9_ResidualEmbeddingModel: Falling back to degenerate context expansion.",
                    UserWarning, stacklevel=2
                )
                expanded = np.repeat(np.repeat(data[:, np.newaxis, :, np.newaxis, np.newaxis],
                                               self.patch_size, axis=3), self.patch_size, axis=4)
                expanded = np.repeat(expanded, self.window_size, axis=1)
                return torch.tensor(expanded, dtype=torch.float32)
        if isinstance(data, dict):
            if "X_cubes" in data:
                return torch.tensor(data["X_cubes"], dtype=torch.float32)
            if "X_norm" in data:
                X = data["X_norm"]
                if X.ndim == 5:
                    return torch.tensor(X, dtype=torch.float32)
                elif X.ndim == 2:
                    warnings.warn(
                        "B9_ResidualEmbeddingModel: Falling back to degenerate context expansion.",
                        UserWarning, stacklevel=2
                    )
                    expanded = np.repeat(np.repeat(X[:, np.newaxis, :, np.newaxis, np.newaxis],
                                                   self.patch_size, axis=3), self.patch_size, axis=4)
                    expanded = np.repeat(expanded, self.window_size, axis=1)
                    return torch.tensor(expanded, dtype=torch.float32)
        raise ValueError("Unsupported input format for B9_ResidualEmbeddingModel")

    def fit(self, train_data, val_data=None, val_clim=None, epochs=4, batch_size=1024, verbose=True):
        """
        Fits B9 on training data by learning deviations from training-only climatology.
        
        Parameters:
            train_data: dict containing 'X_cubes' (or 'X_norm'), 'Y', 'mask', 'lat', 'lon'
            val_data: optional dict for validation monitoring
            val_clim: optional precomputed climatology for validation data
            epochs: number of training epochs (default 4, matching B8 benchmark)
            batch_size: batch size (default 1024)
            verbose: whether to print progress
        """
        enforce_deterministic_environment(self.seed)
        
        # 1. Fit or obtain training-only climatology reference
        if self.climatology_model is None:
            if verbose:
                print("Fitting training-only B1 spatial-depth climatology reference...")
            self.climatology_model = B1_Climatology()
            self.climatology_model.fit(train_data)
        
        # 2. Compute training climatology predictions
        if verbose:
            print("Computing training climatology reference predictions...")
        y_clim_train = self.climatology_model.predict(train_data)
        
        # Precompute validation climatology once if val_data provided
        if val_data is not None and val_clim is None:
            if verbose:
                print("Precomputing validation climatology predictions...")
            val_clim = self.climatology_model.predict(val_data)
        
        # 3. Construct residual targets: Delta_Y = Y - Y_clim
        Y_raw = train_data["Y"]
        M_train = train_data["mask"]
        Delta_Y_train = Y_raw - y_clim_train
        # Replace non-valid entries with 0.0 to prevent NaN propagation in TensorDataset
        # Note: masked_mse_loss will strictly ignore all masked entries
        Delta_Y_train = np.where(M_train, Delta_Y_train, 0.0)
        
        # 4. Prepare tensors and DataLoader
        X_c = self._prepare_cubes(train_data)
        dY_t = torch.tensor(Delta_Y_train, dtype=torch.float32)
        M_t = torch.tensor(M_train, dtype=torch.bool)
        
        dataset = TensorDataset(X_c, dY_t, M_t)
        loader = create_deterministic_dataloader(dataset, batch_size=batch_size, shuffle=True, seed=self.seed)
        
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        
        self.training_history = []
        self.best_val_rmse = float("inf")
        self.best_checkpoint_state = None
        
        # 5. Training loop
        self.is_fitted = True
        for ep in range(epochs):
            self.net.train()
            ep_loss_sum = 0.0
            n_batches = 0
            
            for bx, by_res, bm in loader:
                bx = bx.to(self.device)
                by_res = by_res.to(self.device)
                bm = bm.to(self.device)
                
                optimizer.zero_grad()
                pred_res = self.net(bx)
                loss = masked_mse_loss(pred_res, by_res, bm)
                loss.backward()
                optimizer.step()
                
                ep_loss_sum += loss.item()
                n_batches += 1
                
            avg_train_loss = ep_loss_sum / max(1, n_batches)
            avg_train_rmse = np.sqrt(avg_train_loss)
            
            # Validation monitoring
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
                print(f"Epoch {ep+1:2d}/{epochs:2d} - Train Loss (MSE_res): {avg_train_loss:.4f} | Train RMSE_res: {avg_train_rmse:.4f}°C{val_str}")
        
        # Restore best checkpoint if validation data was provided
        if self.best_checkpoint_state is not None:
            self.net.load_state_dict(self.best_checkpoint_state)
            if verbose:
                print(f"Restored best checkpoint with Validation RMSE: {self.best_val_rmse:.4f}°C")
                
        self.is_fitted = True
        return self

    def predict_residual(self, eval_data, batch_size=2048):
        """Predicts residual temperature anomalies Delta_hat_Y [N, 15] in °C."""
        if self.net is None:
            raise RuntimeError("Model net is not initialized or fitted.")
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
        """
        Reconstructs absolute temperature:
            theta_B9(z, lat, lon, t) = theta_clim(z, lat, lon) + Delta_theta_predicted(z, lat, lon, t)
        
        Returns:
            Y_hat: [N, 15] absolute temperature in °C.
        """
        if self.climatology_model is None:
            raise RuntimeError("Climatology model reference is missing.")
            
        # 1. Climatological reference profile
        y_clim = self.climatology_model.predict(eval_data)
        
        # 2. Predicted residual anomaly
        delta_y = self.predict_residual(eval_data, batch_size=batch_size)
        
        # 3. Absolute reconstruction
        y_pred = y_clim + delta_y
        return y_pred

    def evaluate_rmse(self, eval_data, y_clim=None, batch_size=2048):
        """Computes unweighted column-averaged RMSE across valid entries."""
        if y_clim is None:
            y_clim = self.climatology_model.predict(eval_data)
        delta_y = self.predict_residual(eval_data, batch_size=batch_size)
        y_pred = y_clim + delta_y
        y_true = eval_data["Y"]
        mask = eval_data["mask"]
        
        # Per-depth RMSE averaged across depth levels that have valid points
        depth_rmses = []
        for d in range(self.out_features):
            m_d = mask[:, d]
            if np.any(m_d):
                diff = y_pred[m_d, d] - y_true[m_d, d]
                depth_rmses.append(np.sqrt(np.mean(diff ** 2)))
        return float(np.mean(depth_rmses))

    def get_embedding(self, data, batch_size=2048):
        """Extracts latent spatiotemporal bottleneck embeddings [N, embed_dim]."""
        self.net.eval()
        X_c = self._prepare_cubes(data)
        loader = DataLoader(TensorDataset(X_c), batch_size=batch_size, shuffle=False)
        embeds = []
        with torch.no_grad():
            for (bx,) in loader:
                bx = bx.to(self.device)
                emb = self.net.encode(bx).cpu().numpy()
                embeds.append(emb)
        return np.vstack(embeds)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

    def metadata(self) -> dict:
        meta = super().metadata()
        meta.update({
            "backend": "torch",
            "model_id": "B9",
            "model_name": "Climatology-Guided Residual Embedding Model",
            "hypothesis": "Hypothesis 1: Climatology-Guided Residual Learning",
            "embed_dim": self.embed_dim,
            "patch_size": self.patch_size,
            "window_size": self.window_size,
            "parameters": self.parameter_count(),
            "device": self.device,
            "residual_target": "Y - Y_clim",
            "reconstruction_formula": "Y_hat = Y_clim + Delta_Y_hat",
            "seed": self.seed
        })
        return meta
