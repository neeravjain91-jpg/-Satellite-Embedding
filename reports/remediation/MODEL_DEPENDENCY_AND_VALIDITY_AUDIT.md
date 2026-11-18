# Model Dependency and Historical Validity Audit (Phase 2 Remediation)

**Remediation Branch:** `research/pipeline-remediation`  
**Machine-Readable Matrix:** [`results/remediation/model_dependency_matrix.json`](../../results/remediation/model_dependency_matrix.json)

---

## 1. Dependency Graph of the Climatology Serialization Defect

```mermaid
flowchart TD
    Z["2020 Train GLORYS Zarr (Days 0..252)<br/>CLEAN"] --> B1["models/baselines.py: B1_Climatology<br/>(Defective float-hash keys; collision-free in memory)"]
    B1 -->|"In-memory B1.predict(): max|diff| = 0.0 C"| TR["2020 Training, Val & Test<br/>B9, B10, Hybrid D1, B11 (CLEAN residuals)"]
    B1 -->|"train_b9_residual.py L98-104 true (lat,lon) lookup"| NPZ["b9_train_climatology.npz<br/>CORRUPTED: 75.69% active ocean cells -> global_depth_clim"]
    NPZ -->|"Loaded by evaluate_2019/2021_generalization.py"| OOY["2019 Eval A, 2021 Eval A, 2021 Full Year<br/>& ARGO Validation for B1, B10, Hybrid D1, B11<br/>INVALIDATED"]
    B8["Persisted B8 Checkpoint (c8c6a073...)<br/>Zero climatology dependency"] -->|"UNAFFECTED predictions"| OOYB8["B8 2020/2019/2021 Predictions (Valid)<br/>Cross-model ranking vs B10/HybD1/B11 (INVALID)"]
```

---

## 2. Key Forensic Finding: Training Targets vs. Out-of-Year Inference

Direct comparison of legacy `B1_Climatology.predict()` against the corrected index-based `CorrectedSpatialClimatology` (`results/remediation/climatology_integrity_audit.json`) proved:
- **2020 Train (Days 0–252):** `max|diff| = 0.000e+00 °C` on all valid targets.
- **2020 Validation (Days 259–306):** `max|diff| = 0.000e+00 °C` on all valid targets.
- **2020 Test (Days 313–365):** `max|diff| = 0.000e+00 °C` on all valid targets.

Therefore, **historical 2020 training targets, residual definitions, monotonicity penalties (`L_mono`), interface transition penalties (`L_trans`), and 2020 Test inferences were NOT trained on corrupted residuals**. Corruption occurred strictly when `train_b9_residual.py` serialized `b9_train_climatology.npz` and out-of-year evaluation scripts reloaded it.

Notwithstanding this proof, **Phase 3 does not rely on repairing historical inference artifacts alone**: per remediation governance, every affected residual/hybrid model (`B9_corr`, `B10_corr`, `Hybrid_D1_corr`, `B11_corr`) is retrained from scratch across three independent deterministic seeds (`42, 123, 456`) directly against `corrected_training_climatology.npz` using strictly validation-only selection.

---

## 3. Model-by-Model Dependency and Validity Classification Table

| Model / Historical Artifact | Training Targets | Residual Definition | Input Features | Loss Function | 2020 Test Inference | 2019 / 2021 & ARGO Inference | Formal Validity Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **B8 Historical Benchmark** (`results/B8.json`, `0.9800 °C`) | None (direct $\theta$) | None | 7 sat. channels | Masked MSE | Clean (unpersisted) | Not evaluated (no `.pt` saved) | **Not independently reproducible** |
| **B8 Persisted Canonical** (`b8_checkpoint.pt`, `c8c6a073...`) | None (direct $\theta$) | None | 7 sat. channels | Masked MSE | Clean ($\le 1.14\times 10^{-5}\,^\circ\text{C}$) | Own preds clean; **historical comparative ranking invalid**; ARGO needs TEOS-10 | **Unaffected** *(own GLORYS predictions)* |
| **B1 Climatology Baseline** (`b9_train_climatology.npz`) | Defines $\bar{\theta}_{2020}$ | N/A | None | None | Clean in-memory (`1.2582 °C`) | **Corrupted** (75.69% active cells replaced by `global_depth_clim`) | **Invalid for corrected model claims** |
| **B9 Residual** (`b9_checkpoint.pt`, `b4c127d0...`) | Clean in-memory `B1.predict` (`0.0 °C` diff) | $\Delta\theta$ on 0–1,000 m | 7 sat. channels | Unweighted residual MSE | Clean in-memory | Not evaluated out of year; script wrote corrupted `.npz` | **Affected but diagnostically recoverable** *(retrained in Phase 3)* |
| **B10 Depth-Aware Residual** (`b10_checkpoint.pt`, `70c5d0ca...`) | Clean in-memory `B1.predict` (`0.0 °C` diff) | $\Delta\theta$ on 0–1,000 m | 7 sat. channels | Residual MSE + `L_mono` ($z \ge 100$ m) | Clean (`0.8672 °C`) | **Catastrophically corrupted** (+0.41 to +0.54 °C artificial RMSE inflation) | **Invalid for corrected model claims** *(retrained in Phase 3)* |
| **Hybrid D1 Locked Blend** (`hybrid_d1_locked_config.json`) | None (post-hoc blend) | Inherits B10 for $z \ge 20$ m ($\alpha_d = 1$ for $z \ge 75$ m) | None | Selected on 2020 Val | Clean (`0.7927 °C`) | **Catastrophically corrupted** via B10 (+0.33 to +0.48 °C inflation) | **Invalid for corrected model claims** *(rebuilt in Phase 3)* |
| **B11 Unified Dual-Branch** (`b11_checkpoint.pt`, `4108ec6b...`) | 0–30 m direct; 50–1,000 m clean in-memory `B1.predict` | Residual on 50–1,000 m | 7 sat. channels | Masked MSE + `L_mono` + `L_trans` | Clean (`0.8015 °C`) | **Catastrophically corrupted** on 50–1,000 m (+0.31 to +0.47 °C inflation) | **Invalid for corrected model claims** *(retrained in Phase 3)* |
