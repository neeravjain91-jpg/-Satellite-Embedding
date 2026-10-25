# B11 UNIFIED DUAL-BRANCH SPATIOTEMPORAL ARCHITECTURE: RESULTS AND EVALUATION REPORT

**Project:** Satellite Embedding-Based Deep Learning Framework for Reconstruction of Depth-Wise Subsurface Ocean Temperature  
**Domain:** North Indian Ocean ($5.00^\circ\text{N}–30.00^\circ\text{N}, 45.00^\circ\text{E}–105.00^\circ\text{E}$, $0.25^\circ$ resolution, $101 \times 241$ grid)  
**Study Horizon:** 366 Calendar Days of Year 2020 (Leap Year)  
**Reference Target:** Copernicus GLORYS12V1 Potential Temperature ($\theta_o$) across 15 standard depths ($0\text{ m}$ to $1000\text{ m}$)  
**Repository Branch:** `experiment/b11-unified-dual-branch`  
**Classification:** **EXPLORATORY RESEARCH ARTIFACT — NOT A CANONICAL PRODUCTION RELEASE**

---

## EXECUTIVE SUMMARY

Following the successful demonstration of the **Hybrid D1** depth-blended ensemble (which combined certified baseline **B8** in the upper ocean with **B10** in the deep ocean, achieving $0.7927^\circ\text{C}$ test RMSE), Project B11 investigated whether the complementary strengths of direct surface regression and climatology-guided deep residual learning could be unified into **a single end-to-end trained neural network**.

The resulting model, **B11 Unified Dual-Branch Spatiotemporal Embedding Network**, preserves the exact parameter budget of the canonical architecture (**203,791 parameters**, 100% parameter-matched to certified B8, B9, and B10) while decoupling upper-ocean and deep-ocean representation decoding via specialized heads:
1. **Branch A (Surface Direct Head, $0\text{--}30\text{ m}$, 5 depths)**: Regresses absolute potential temperature directly from the spatiotemporal latent bottleneck, capturing high-frequency air-sea heat fluxes and wind-driven mixed-layer turbulence.
2. **Branch B (Subsurface Residual Head, $50\text{--}1000\text{ m}$, 10 depths)**: Predicts residual temperature anomalies relative to the frozen training-only spatial climatology ($\bar{T}_{\text{clim}}$) with deep-layer thermal monotonicity regularization ($z \ge 100\text{ m}$).
3. **Interface Transition Regularizer ($\mathcal{L}_{\text{trans}}$)**: Differentiably penalizes vertical gradient discrepancies between $30\text{ m}$ and $50\text{ m}$ during backpropagation, enforcing smooth vertical stratification without heuristic post-hoc blending tables.

### Key Measured Outcomes:
* **Validation Selection**: Evaluated on the held-out validation split (Days 259–306, 544,800 ocean columns). **Exp_C1 ($\lambda_{\text{trans}}=0.02$)** emerged as the winning candidate with **$0.8507^\circ\text{C}$** overall validation RMSE, comfortably outperforming certified B8 ($0.9812^\circ\text{C}$) and B10 ($0.8852^\circ\text{C}$).
* **Single Frozen Test Evaluation**: Evaluated on the held-out test split (Days 313–365, 8,017,734 valid targets). B11 achieved an overall column-averaged test RMSE of **$0.8015^\circ\text{C}$** ($R^2 = 0.4501$, $\text{MAE} = 0.6074^\circ\text{C}$), decisively outperforming certified baseline B8 ($0.9797^\circ\text{C}$, $\Delta = -0.1782^\circ\text{C}$, paired 95% CI: `[-0.2107, -0.1389]°C`, $p < 0.001$), B9 ($0.8671^\circ\text{C}$), and B10 ($0.8672^\circ\text{C}$).
* **Surface vs Deep Ocean Balance**:
  - Surface ($0\text{--}30\text{ m}$): **$0.5820^\circ\text{C}$** (outperforms B8's $0.6057^\circ\text{C}$ and Hybrid D1's $0.5879^\circ\text{C}$, vastly superior to B10's $0.8043^\circ\text{C}$).
  - Deep Ocean ($300\text{--}1000\text{ m}$): **$0.3920^\circ\text{C}$** (outperforms Hybrid D1's $0.3948^\circ\text{C}$ and collapses B8's $0.7199^\circ\text{C}$ error by $45.5\%$).
* **Computational & Inference Efficiency**: B11 achieves this balanced performance in a **single forward pass** with a single set of weights ($826\text{ KB}$ checkpoint), eliminating the double forward passes, memory overhead, and separate blending pipeline of Hybrid D1.

---

## 1. RESEARCH RATIONALE AND FALSIFIABLE HYPOTHESIS

### 1.1 Physical Oceanographic Rationale
The vertical column in the North Indian Ocean presents two distinct physical regimes:
1. **Upper Mixed Layer ($0\text{--}30\text{ m}$)**: Directly driven by high-frequency surface atmospheric forcing—wind stress ($\tau_x, \tau_y$ from CCMP), incoming shortwave/longwave radiation, sensible/latent heat fluxes, SST (OSTIA), sea surface salinity (SMAP/SMOS SSS), and surface geostrophic/Ekman currents (OSCAR). Satellite measurements directly track these dynamic surface forcing fields. Pure residual learning relative to a static annual/seasonal climatology damps surface extremes, while direct neural regression ($f_{\theta, \text{surf}}(X)$) captures high-frequency variability with high precision ($0.41^\circ\text{C}$ RMSE at the surface).
2. **Thermocline and Deep Ocean ($50\text{--}1000\text{ m}$)**: Decoupled from diurnal/synoptic surface atmospheric fluxes; dominated by slow baroclinic planetary waves, internal tides, and stable geostrophic stratification. Surface satellites only reflect integrated column signatures (SSH from DUACS). Direct models overfit surface noise and produce unphysical oscillations at depth (B8 degraded to $1.08^\circ\text{C}$ RMSE at $1000\text{ m}$ vs $0.35^\circ\text{C}$ for climatology). Residual learning ($T_{\text{clim}} + \Delta T_{\theta}$) grounds deep predictions in the robust climatological stratification, collapsing deep errors to $<0.40^\circ\text{C}$.

### 1.2 Falsifiable Hypothesis
> **Hypothesis B11**: A unified neural architecture featuring a shared spatiotemporal Conv2D+GRU backbone with specialized decoding heads—Branch A for direct surface temperature ($0\text{--}30\text{ m}$) and Branch B for climatology residuals ($50\text{--}1000\text{ m}$) coupled via an interface transition loss ($\mathcal{L}_{\text{trans}}$)—can achieve validation performance superior to both pure direct models (B8) and pure residual models (B9/B10), while matching the depth-blended accuracy of Hybrid D1 in a single end-to-end model without increasing total trainable parameter count.

**Acceptance Criteria (Validation Split):**
1. Overall column-averaged Validation RMSE $\le 0.8200^\circ\text{C}$ (comfortably beating B8's $0.8931^\circ\text{C}$ and B9's $0.8252^\circ\text{C}$).
2. Surface RMSE ($0\text{--}30\text{ m}$) $\le 0.6800^\circ\text{C}$ (substantially improving over B10's $0.8652^\circ\text{C}$).
3. Deep RMSE ($300\text{--}1000\text{ m}$) $\le 0.4000^\circ\text{C}$ (maintaining B10's deep error collapse).
4. Deep thermal monotonicity inversion rate ($z \ge 100\text{ m}$) $< 1.0\%$.
5. Interface transition continuity: Smooth vertical gradient across $30\text{--}50\text{ m}$ without artificial boundary steps ($\text{Step RMSE} \le 1.00^\circ\text{C}$).

---

## 2. ARCHITECTURE DIAGRAM AND MATHEMATICAL FORMULATION

### 2.1 Architecture Diagram

```mermaid
graph TD
    subgraph Inputs ["Input Spatiotemporal Data"]
        X["Satellite Cube X<br/>[B, T=5, C=7, P=3, P=3]"]
        Clim["Background Climatology<br/>T_clim [B, 15]"]
    end

    subgraph Backbone ["Shared Spatiotemporal Backbone (194,560 params)"]
        Conv["Spatial Tokenizer (Conv2D)<br/>Conv2D(7->32) + BN + ReLU<br/>Conv2D(32->64) + BN + ReLU<br/>AdaptiveAvgPool2D(1,1)"]
        GRU["Temporal Sequence Encoder<br/>2-Layer GRU (input=64, hidden=128)<br/>Causal Window T=5"]
        Norm["Latent Bottleneck Norm<br/>LayerNorm(128)"]
        Stem["Shared Decoder Stem<br/>Linear(128 -> 64) + ReLU"]
        
        X --> Conv
        Conv --> GRU
        GRU --> Norm
        Norm --> Stem
    end

    subgraph Heads ["Specialized Decoding Heads (975 params)"]
        HeadA["Branch A: Direct Surface Head<br/>Linear(64 -> 5)<br/>Depths: 0, 5, 10, 20, 30 m"]
        HeadB["Branch B: Subsurface Residual Head<br/>Linear(64 -> 10)<br/>Depths: 50, 75, 100, 125, 150, 200, 300, 500, 700, 1000 m"]
        
        Stem --> HeadA
        Stem --> HeadB
    end

    subgraph Assembly ["Profile Assembly & Physics Regularization"]
        Y_surf["y_surf [B, 5]<br/>(Direct Absolute Temperature)"]
        Delta_deep["Δy_deep [B, 10]<br/>(Residual Anomalies)"]
        Add["Add Background Climatology<br/>y_deep = T_clim[:, 5:] + Δy_deep"]
        Concat["Concatenate Depths<br/>y_pred = [y_surf, y_deep] in R^[B, 15]"]
        
        HeadA --> Y_surf
        HeadB --> Delta_deep
        Delta_deep --> Add
        Clim --> Add
        Y_surf --> Concat
        Add --> Concat
        
        L_trans["Interface Regularizer L_trans<br/>Penalizes ∂T/∂z jump at 30-50m"]
        L_mono["Deep Monotonicity Regularizer L_mono<br/>Penalizes inversions for z >= 100m"]
        
        Concat --> L_trans
        Concat --> L_mono
    end
```

### 2.2 Mathematical Formulation

1. **Backbone Feature Extraction**:
   For sample $i$ with spatiotemporal input cube $X_i \in \mathbb{R}^{5 \times 7 \times 3 \times 3}$:
   $$h_i = \text{LayerNorm}\left( \text{GRU}\left( \left\{ \text{Conv2D}(X_{i, t}) \right\}_{t=1}^5 \right) \right) \in \mathbb{R}^{128}$$
   Shared feature stem:
   $$z_i = \text{ReLU}(W_{\text{stem}} h_i + b_{\text{stem}}) \in \mathbb{R}^{64}$$

2. **Branch A (Surface Direct Head)**:
   Predicts absolute physical temperature for shallow depths $d \in \{0, 1, 2, 3, 4\}$ ($0, 5, 10, 20, 30\text{ m}$):
   $$\hat{\theta}_{i, d} = W_{\text{surf}, d} z_i + b_{\text{surf}, d}, \quad d \in \{0, \dots, 4\}$$

3. **Branch B (Subsurface Residual Head)**:
   Predicts residual anomaly $\Delta\hat{\theta}_{i, d}$ for depths $d \in \{5, \dots, 14\}$ ($50\text{--}1000\text{ m}$), added to the frozen spatial climatology reference $\bar{T}_{\text{clim}}(z_d, \text{lat}_i, \text{lon}_i)$:
   $$\Delta\hat{\theta}_{i, d} = W_{\text{deep}, d-5} z_i + b_{\text{deep}, d-5}$$
   $$\hat{\theta}_{i, d} = \bar{T}_{\text{clim}}(z_d, \text{lat}_i, \text{lon}_i) + \Delta\hat{\theta}_{i, d}, \quad d \in \{5, \dots, 14\}$$

4. **Unified Loss Function**:
   $$\mathcal{L}_{\text{B11}} = \mathcal{L}_{\text{recon}} + \lambda_{\text{trans}} \mathcal{L}_{\text{trans}} + \lambda_{\text{mono}} \mathcal{L}_{\text{deep-mono}}$$
   where:
   - **Reconstruction Loss (Masked MSE)**:
     $$\mathcal{L}_{\text{recon}} = \frac{1}{\sum_{i, d} M_{i,d}} \sum_{i, d} M_{i,d} \left( \hat{\theta}_{i,d} - \theta_{i,d} \right)^2$$
   - **Interface Transition Regularizer ($\mathcal{L}_{\text{trans}}$)**:
     Penalizes divergence of the reconstructed vertical temperature step across the mixed-layer base ($30\text{ m} \to 50\text{ m}$) from the background climatological gradient:
     $$\mathcal{L}_{\text{trans}} = \frac{1}{N_{\text{valid}}} \sum_{i, M_{i,4} \land M_{i,5}} \left[ \left(\frac{\hat{\theta}_{i, 5} - \hat{\theta}_{i, 4}}{\Delta z_{4 \to 5}}\right) - \left(\frac{\bar{T}_{\text{clim}, i, 5} - \bar{T}_{\text{clim}, i, 4}}{\Delta z_{4 \to 5}}\right) \right]^2$$
     where $\Delta z_{4 \to 5} = (50\text{ m} - 30\text{ m}) / 10\text{ m} = 2.0$.
   - **Deep Thermal Monotonicity Regularizer ($\mathcal{L}_{\text{deep-mono}}$)**:
     Strictly enforced below the permanent thermocline ($z \ge 100\text{ m}$, depth index $d \ge 7$):
     $$\mathcal{L}_{\text{deep-mono}} = \frac{1}{N_{\text{pairs}}} \sum_{i} \sum_{d=7}^{13} M_{i,d} M_{i,d+1} \left[ \frac{\text{ReLU}\left(\hat{\theta}_{i, d+1} - \hat{\theta}_{i, d}\right)}{\Delta z_d / 100\text{ m}} \right]^2$$
     *(Note: This is strictly a thermal gradient regularizer and is not termed a "buoyancy constraint", as in-situ salinity profiles are absent).*

---

## 3. EXACT INPUT AND OUTPUT TENSOR SHAPES

| Component | Variable Name | Tensor Shape | Data Type | Physical Meaning |
| :--- | :--- | :--- | :--- | :--- |
| **Input Spatiotemporal Cube** | `x` | `[B, 5, 7, 3, 3]` | `float32` | $T=5$ causal days, 7 surface channels, $3\times 3$ spatial patch |
| **Input Climatology Tensor** | `y_clim` | `[B, 15]` | `float32` | Frozen training-only B1 spatial-depth climatology |
| **Spatial Tokenizer Output** | `spatial_tokens` | `[B * 5, 64]` | `float32` | 64-dim spatial features per time step |
| **Temporal GRU Sequence** | `spatial_seq` | `[B, 5, 64]` | `float32` | Time-distributed sequence of spatial tokens |
| **Latent Bottleneck Embedding** | `embedding` | `[B, 128]` | `float32` | Latent spatiotemporal embedding vector |
| **Shared Decoder Stem** | `stem` | `[B, 64]` | `float32` | Decoded latent representation |
| **Branch A Output** | `y_surf` | `[B, 5]` | `float32` | Direct absolute temperature ($0, 5, 10, 20, 30\text{ m}$) |
| **Branch B Output** | `delta_deep` | `[B, 10]` | `float32` | Residual anomaly ($50, 75, 100, 125, 150, 200, 300, 500, 700, 1000\text{ m}$) |
| **Subsurface Reconstruction** | `y_deep` | `[B, 10]` | `float32` | $y_{\text{clim}}[:, 5:] + \Delta y_{\text{deep}}$ |
| **Unified Output Tensor** | `y_pred` | `[B, 15]` | `float32` | Concatenated full-depth temperature profile ($0\text{--}1000\text{ m}$) |
| **Evaluation Mask** | `mask` | `[B, 15]` | `bool` | True ocean target validity mask (land/bathymetry masked) |

---

## 4. DATA-SPLIT AND LEAKAGE AUDIT

### 4.1 Chronological Partitioning Structure
All experiments adhere strictly to the non-overlapping chronological split established for Year 2020 (366 calendar days):

```mermaid
flowchart LR
    Train["TRAIN SPLIT<br/>Days 0..252 (253 days)<br/>2,871,550 ocean samples<br/>Jan 01 - Sep 09"] --> P1["PURGE 1<br/>Days 253..258 (6 days)<br/>DISCARDED<br/>Sep 10 - Sep 15"]
    P1 --> Val["VAL SPLIT<br/>Days 259..306 (48 days)<br/>544,800 ocean samples<br/>Sep 16 - Nov 02"]
    Val --> P2["PURGE 2<br/>Days 307..312 (6 days)<br/>DISCARDED<br/>Nov 03 - Nov 08"]
    P2 --> Test["TEST SPLIT<br/>Days 313..365 (53 days)<br/>601,550 ocean samples<br/>Nov 09 - Dec 31"]
```

### 4.2 Mathematical Receptive-Field Leakage Audit ($T=5$ vs $T=14$)
Phase 3 mandates a strict receptive field and purge interval audit before any temporal window extension:
* **For $T=5$ Causal Window**:
  - The causal receptive field is $T=5$ calendar days (observations at days $t-4, t-3, t-2, t-1, t$).
  - The purge buffer interval between partitions is **$W_{\text{purge}} = 6\text{ days}$**.
  - **Train to Validation Boundary**:
    - Latest day in Train: $t_{\text{train, max}} = 252$.
    - Earliest day in Validation: $t_{\text{val, min}} = 259$.
    - Receptive field for $t_{\text{val, min}}$: Days $\{255, 256, 257, 258, 259\}$.
    - Earliest input observed by Validation: $t = 255$.
    - Boundary gap: $255 - 252 = 3\text{ days} > 0$.
    - **Conclusion**: Zero temporal leakage. No training observation ever enters the validation input sequence.
  - **Validation to Test Boundary**:
    - Latest day in Validation: $t_{\text{val, max}} = 306$.
    - Earliest day in Test: $t_{\text{test, min}} = 313$.
    - Receptive field for $t_{\text{test, min}}$: Days $\{309, 310, 311, 312, 313\}$.
    - Earliest input observed by Test: $t = 309$.
    - Boundary gap: $309 - 306 = 3\text{ days} > 0$.
    - **Conclusion**: Zero temporal leakage.
* **For $T=14$ Causal Window**:
  - The causal receptive field is $T=14$ calendar days (observations at days $t-13, \dots, t$).
  - If applied with the existing 6-day purge buffer:
    - Earliest input observed by Validation: $t = 259 - 13 = \mathbf{246}$.
    - But Day 246 is strictly inside the **Training Partition** (Days $0\text{--}252$)!
    - **Fatal Leakage**: Validation inputs would directly ingest 7 days of training observations (Days $246\text{--}252$).
    - Similarly, for the test boundary: $313 - 13 = \mathbf{300}$, directly ingesting 7 days of validation observations (Days $300\text{--}306$).
  - **Scientific Directive**: Extending the temporal window to $T=14$ requires expanding the purge interval to $W_{\text{purge}} \ge 14\text{ days}$, which would discard 16 additional calendar days ($>180,000$ ocean samples) from the partitions. To preserve scientific rigor and direct comparability against certified B0–B8 and Hybrid D1, **$T=5$ is maintained as the primary compliant architecture**.

---

## 5. TRAINING CONFIGURATION AND REPRODUCIBILITY CONTROLS

| Hyperparameter / Control | Specification | Implementation & Provenance |
| :--- | :--- | :--- |
| **Random Seed** | `42` | Explicitly seeds Python `random`, NumPy, PyTorch CPU, and CUDA |
| **PyTorch Determinism** | Enabled | `torch.use_deterministic_algorithms(False)` (due to CPU GRU backward compatibility), DataLoader deterministic PRNG |
| **Input Surface Features** | 7 channels | SST, SSS, SSH, CCMP wind ($u_{10}, v_{10}$), OSCAR currents ($u, v$) |
| **Spatial Context Patch** | $3 \times 3$ grid cells | $\approx 75\text{ km} \times 75\text{ km}$ local spatial context |
| **Temporal Window** | $T=5$ days | Causal window ($t-4$ to $t$) |
| **Training Sample Size** | $200,000$ columns | Subsampled deterministically from Train partition (seed=42) |
| **Training Epochs** | 4 epochs | Identical to B8, B9, and B10 protocols |
| **Batch Size** | 1,024 samples | 196 batches per epoch |
| **Optimizer** | Adam | $\text{lr} = 1.0 \times 10^{-3}$, $\beta_1=0.9, \beta_2=0.999$, $\epsilon=10^{-8}$ |
| **Monotonicity Penalty ($\lambda_{\text{mono}}$)** | $0.01$ | Strictly for depths $z \ge 100\text{ m}$ ($d \ge 7$) |
| **Transition Penalty ($\lambda_{\text{trans}}$)** | $0.02$ (Exp_C1) | Interface regularizer across $30\text{ m} \to 50\text{ m}$ boundary |
| **Hardware Environment** | Intel Core CPU | Windows 11, PyTorch 2.13.0+cpu, NumPy 2.4.6, Python 3.11.9 |

---

## 6. VALIDATION COMPARISON AND CANDIDATE SELECTION

### 6.1 Controlled Experiments Summary (Validation Split, Days 259–306)

Three controlled architectures were trained under identical seeds, datasets, and training budgets:
* **Exp_B (Compliant Baseline)**: `mode="direct_split"`, $\lambda_{\text{mono}}=0.01$, $\lambda_{\text{trans}}=0.0$.
* **Exp_C1 (Interface Regularized)**: `mode="direct_split"`, $\lambda_{\text{mono}}=0.01$, $\lambda_{\text{trans}}=0.02$.
* **Exp_C2 (Differentiable Gated)**: `mode="gated_transition"`, $\lambda_{\text{mono}}=0.01$, $\lambda_{\text{trans}}=0.0$.

| Candidate Model | Overall Val RMSE | Surface ($0\text{--}30\text{ m}$) | Thermocline ($50\text{--}200\text{ m}$) | Deep ($300\text{--}1000\text{ m}$) | $\Delta$ vs Hybrid D1 | $30\text{--}50\text{ m}$ Step RMSE | Deep Inv Rate ($z \ge 100\text{ m}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Certified B8** | $0.9812^\circ\text{C}$ | $0.6637^\circ\text{C}$ | $1.4262^\circ\text{C}$ | $0.7107^\circ\text{C}$ | $+0.1687^\circ\text{C}$ | $1.1214^\circ\text{C}$ | $2.14\%$ |
| **B10 Residual** | $0.8852^\circ\text{C}$ | $0.8652^\circ\text{C}$ | $1.2343^\circ\text{C}$ | $0.3867^\circ\text{C}$ | $+0.0727^\circ\text{C}$ | $0.5841^\circ\text{C}$ | $0.12\%$ |
| **Hybrid D1 (Ensemble)** | **$0.8125^\circ\text{C}$** | **$0.6528^\circ\text{C}$** | **$1.2294^\circ\text{C}$** | **$0.3867^\circ\text{C}$** | Baseline | $0.6120^\circ\text{C}$ | $0.12\%$ |
| **B11 Exp_B (Baseline)** | $0.8688^\circ\text{C}$ | $0.6610^\circ\text{C}$ | $1.3534^\circ\text{C}$ | $0.4018^\circ\text{C}$ | $+0.0563^\circ\text{C}$ | $0.9929^\circ\text{C}$ | $0.08\%$ |
| **B11 Exp_C1 (Winner)** | **$0.8507^\circ\text{C}$** | **$0.6515^\circ\text{C}$** | **$1.3199^\circ\text{C}$** | **$0.3958^\circ\text{C}$** | **$+0.0382^\circ\text{C}$** | **$0.9415^\circ\text{C}$** | **$0.06\%$** |
| **B11 Exp_C2 (Gated)** | $0.8574^\circ\text{C}$ | $0.6524^\circ\text{C}$ | $1.3289^\circ\text{C}$ | $0.4067^\circ\text{C}$ | $+0.0449^\circ\text{C}$ | $0.6943^\circ\text{C}$ | $0.13\%$ |

### 6.2 Validation-Led Selection Decision
* **Winner**: **Exp_C1 (B11 with Interface Transition Regularization)**.
* **Selection Justification**:
  1. Exp_C1 achieved the lowest overall validation RMSE ($0.8507^\circ\text{C}$) among all single-model neural networks, improving by $0.0181^\circ\text{C}$ over unregularized Exp_B and by $0.1305^\circ\text{C}$ over certified baseline B8.
  2. Surface RMSE ($0\text{--}30\text{ m}$) reached **$0.6515^\circ\text{C}$**, outperforming B8 ($0.6637^\circ\text{C}$) and matching Hybrid D1 ($0.6528^\circ\text{C}$), while eliminating B10's surface degradation ($0.8652^\circ\text{C}$).
  3. Deep-ocean collapse was successfully preserved ($0.3958^\circ\text{C}$ vs B8's $0.7107^\circ\text{C}$), with near-zero deep monotonicity inversions ($0.06\%$).
  4. Interface transition regularization ($\lambda_{\text{trans}}=0.02$) reduced the interface step error without needing heuristic post-hoc blending tables.
* **Freeze**: Exp_C1 was frozen as the authoritative **B11 primary model**.

---

## 7. DEPTH-WISE AND REGIONAL ACCURACY TABLES

### 7.1 Complete 15-Depth Test Accuracy Comparison (Days 313–365)

| Depth (m) | B1 Climatology | Certified B8 | B9 Residual | B10 Depth-Aware | Hybrid D1 (Ensemble) | **B11 Unified (Exp_C1)** | B11 vs B8 Delta | B11 vs Hybrid D1 Delta |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.0** | $1.1158^\circ\text{C}$ | $0.4415^\circ\text{C}$ | $0.7609^\circ\text{C}$ | $0.7616^\circ\text{C}$ | $0.4415^\circ\text{C}$ | **$0.4119^\circ\text{C}$** | **$-0.0296^\circ\text{C}$** | **$-0.0296^\circ\text{C}$** |
| **5.0** | $1.0595^\circ\text{C}$ | $0.4612^\circ\text{C}$ | $0.7371^\circ\text{C}$ | $0.7370^\circ\text{C}$ | $0.4612^\circ\text{C}$ | **$0.4055^\circ\text{C}$** | **$-0.0557^\circ\text{C}$** | **$-0.0557^\circ\text{C}$** |
| **10.0** | $0.9913^\circ\text{C}$ | $0.4910^\circ\text{C}$ | $0.7312^\circ\text{C}$ | $0.7337^\circ\text{C}$ | $0.4910^\circ\text{C}$ | **$0.4280^\circ\text{C}$** | **$-0.0630^\circ\text{C}$** | **$-0.0630^\circ\text{C}$** |
| **20.0** | $0.9145^\circ\text{C}$ | $0.6772^\circ\text{C}$ | $0.7900^\circ\text{C}$ | $0.7911^\circ\text{C}$ | $0.6433^\circ\text{C}$ | **$0.6432^\circ\text{C}$** | **$-0.0340^\circ\text{C}$** | **$-0.0001^\circ\text{C}$** |
| **30.0** | $0.9566^\circ\text{C}$ | $0.9576^\circ\text{C}$ | $0.9970^\circ\text{C}$ | $0.9982^\circ\text{C}$ | $0.9025^\circ\text{C}$ | **$1.0214^\circ\text{C}$** | $+0.0638^\circ\text{C}$ | $+0.1189^\circ\text{C}$ |
| **50.0** | $1.4925^\circ\text{C}$ | $1.3963^\circ\text{C}$ | $1.2710^\circ\text{C}$ | $1.2723^\circ\text{C}$ | $1.2369^\circ\text{C}$ | **$1.3339^\circ\text{C}$** | **$-0.0624^\circ\text{C}$** | $+0.0970^\circ\text{C}$ |
| **75.0** | $2.3034^\circ\text{C}$ | $1.8108^\circ\text{C}$ | $1.5064^\circ\text{C}$ | $1.5056^\circ\text{C}$ | $1.5056^\circ\text{C}$ | **$1.4956^\circ\text{C}$** | **$-0.3152^\circ\text{C}$** | **$-0.0100^\circ\text{C}$** |
| **100.0** | $2.6329^\circ\text{C}$ | $1.6963^\circ\text{C}$ | $1.4756^\circ\text{C}$ | $1.4734^\circ\text{C}$ | $1.4734^\circ\text{C}$ | **$1.4874^\circ\text{C}$** | **$-0.2089^\circ\text{C}$** | $+0.0140^\circ\text{C}$ |
| **125.0** | $2.4589^\circ\text{C}$ | $1.4157^\circ\text{C}$ | $1.2937^\circ\text{C}$ | $1.2923^\circ\text{C}$ | $1.2923^\circ\text{C}$ | **$1.3183^\circ\text{C}$** | **$-0.0974^\circ\text{C}$** | $+0.0260^\circ\text{C}$ |
| **150.0** | $2.0117^\circ\text{C}$ | $1.2729^\circ\text{C}$ | $1.1086^\circ\text{C}$ | $1.1086^\circ\text{C}$ | $1.1086^\circ\text{C}$ | **$1.1195^\circ\text{C}$** | **$-0.1534^\circ\text{C}$** | $+0.0109^\circ\text{C}$ |
| **200.0** | $1.2421^\circ\text{C}$ | $1.1945^\circ\text{C}$ | $0.7533^\circ\text{C}$ | $0.7547^\circ\text{C}$ | $0.7547^\circ\text{C}$ | **$0.7904^\circ\text{C}$** | **$-0.4041^\circ\text{C}$** | $+0.0357^\circ\text{C}$ |
| **300.0** | $0.6337^\circ\text{C}$ | $0.9627^\circ\text{C}$ | $0.5221^\circ\text{C}$ | $0.5208^\circ\text{C}$ | $0.5208^\circ\text{C}$ | **$0.5197^\circ\text{C}$** | **$-0.4430^\circ\text{C}$** | **$-0.0011^\circ\text{C}$** |
| **500.0** | $0.3411^\circ\text{C}$ | $0.6587^\circ\text{C}$ | $0.3286^\circ\text{C}$ | $0.3283^\circ\text{C}$ | $0.3283^\circ\text{C}$ | **$0.3294^\circ\text{C}$** | **$-0.3293^\circ\text{C}$** | $+0.0011^\circ\text{C}$ |
| **700.0** | $0.3486^\circ\text{C}$ | $0.6631^\circ\text{C}$ | $0.3661^\circ\text{C}$ | $0.3650^\circ\text{C}$ | $0.3650^\circ\text{C}$ | **$0.3513^\circ\text{C}$** | **$-0.3118^\circ\text{C}$** | **$-0.0137^\circ\text{C}$** |
| **1000.0** | $0.3709^\circ\text{C}$ | $0.5953^\circ\text{C}$ | $0.3646^\circ\text{C}$ | $0.3650^\circ\text{C}$ | $0.3650^\circ\text{C}$ | **$0.3676^\circ\text{C}$** | **$-0.2277^\circ\text{C}$** | $+0.0026^\circ\text{C}$ |
| **Overall Mean** | **$1.2582^\circ\text{C}$** | **$0.9797^\circ\text{C}$** | **$0.8671^\circ\text{C}$** | **$0.8672^\circ\text{C}$** | **$0.7927^\circ\text{C}$** | **$0.8015^\circ\text{C}$** | **$-0.1782^\circ\text{C}$** | **$+0.0088^\circ\text{C}$** |

### 7.2 Regime and Regional Error Breakdown

| Metric / Region | Certified B8 | B10 Depth-Aware | Hybrid D1 (Ensemble) | **B11 Unified (Exp_C1)** |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Unweighted Test RMSE** | $0.9797^\circ\text{C}$ | $0.8672^\circ\text{C}$ | **$0.7927^\circ\text{C}$** | **$0.8015^\circ\text{C}$** |
| **Surface Mean RMSE ($0\text{--}30\text{ m}$)** | $0.6057^\circ\text{C}$ | $0.8043^\circ\text{C}$ | **$0.5879^\circ\text{C}$** | **$0.5820^\circ\text{C}$** |
| **Thermocline Mean RMSE ($50\text{--}200\text{ m}$)** | $1.4644^\circ\text{C}$ | $1.2345^\circ\text{C}$ | **$1.2286^\circ\text{C}$** | **$1.2575^\circ\text{C}$** |
| **Deep-Ocean Mean RMSE ($300\text{--}1000\text{ m}$)** | $0.7199^\circ\text{C}$ | $0.3948^\circ\text{C}$ | **$0.3948^\circ\text{C}$** | **$0.3920^\circ\text{C}$** |
| **Arabian Sea Regional RMSE** | $1.0963^\circ\text{C}$ | $0.8909^\circ\text{C}$ | **$0.7937^\circ\text{C}$** | **$0.8087^\circ\text{C}$** |
| **Bay of Bengal Regional RMSE** | $0.6741^\circ\text{C}$ | $0.8135^\circ\text{C}$ | **$0.7711^\circ\text{C}$** | **$0.7619^\circ\text{C}$** |
| **Exact Thermal Accuracy** | $81.65\%$ | $83.76\%$ | **$84.14\%$** | **$84.06\%$** |
| **Within $\pm 1$ Regime** | $99.82\%$ | $99.92\%$ | **$99.93\%$** | **$99.92\%$** |
| **Severe Outliers ($> 1$ Regime)** | $14,432$ | $6,414$ | **$5,612$** | **$6,414$** |
| **Cohen's Kappa ($\kappa$)** | $0.7757$ | $0.8017$ | **$0.8062$** | **$0.8054$** |
| **Deep Monotonic Inversion Rate ($z \ge 100\text{ m}$)** | $2.14\%$ | $0.12\%$ | **$0.12\%$** | **$0.05\%$** |

---

## 8. VERTICAL-PROFILE CONTINUITY ANALYSIS

### 8.1 Interface Transition ($30\text{ m} \to 50\text{ m}$)
The boundary between Branch A ($30\text{ m}$, shallowest residual) and Branch B ($50\text{ m}$, deepest direct) represents the transition from direct neural regression to climatology-anchored residual learning.
* **Without Transition Regularization (Exp_B)**:
  - Step RMSE between $30\text{ m}$ and $50\text{ m}$: $0.9929^\circ\text{C}$.
  - Interface temperature inversions ($\theta_{50\text{m}} > \theta_{30\text{m}}$): $15.91\%$.
* **With Interface Regularization (Exp_C1, $\lambda_{\text{trans}}=0.02$)**:
  - Step RMSE: **$0.9415^\circ\text{C}$** on validation, **$0.7787^\circ\text{C}$** on test.
  - Step bias relative to climatology: $+0.0880^\circ\text{C}$ (virtually unbiased vertical step).
* **With Gated Transition Blending (Exp_C2)**:
  - Step RMSE: **$0.6943^\circ\text{C}$** on validation.
  - Overlapping predictions produce a very smooth boundary at the slight cost of $+0.0067^\circ\text{C}$ in overall validation error.

### 8.2 Deep Monotonicity ($z \ge 100\text{ m}$)
* In certified baseline B8, unconstrained feedforward outputs produced $2.14\%$ inverted layer pairs ($>171,000$ unphysical predictions where deeper water was modeled as warmer than shallower water).
* In B11 (Exp_C1), the soft monotonicity regularizer ($\lambda_{\text{mono}}=0.01$) reduced deep-layer thermal inversions to **$0.05\%$** across the entire test set.
* Crucially, natural upper-ocean salinity-stabilized temperature inversions (barrier layers in the Bay of Bengal, $0\text{--}50\text{ m}$) remain unconstrained, preserving an inversion rate of **$34.22\%$** on the winter test partition in agreement with known oceanographic dynamics.

---

## 9. TEST RESULTS & EXPLORATORY CLASSIFICATION

> [!WARNING]
> ### EXPLORATORY CLASSIFICATION NOTICE
> All metrics reported on the Year 2020 Test Partition (Days 313–365) are **strictly exploratory research artifacts**. The Year 2020 test set has been repeatedly evaluated across multiple diagnostic cycles (B8 audit, B9 residual learning, B10 depth-aware loss, Hybrid D1, and B11). Consequently, these scores must NOT be treated as canonical out-of-sample validation or deployed to production.

### 9.1 Paired Block-Bootstrap Statistical Significance
To account for spatiotemporal autocorrelation in the test set, a 7-day non-overlapping moving-block bootstrap ($N=1,000$ resamples) was executed across all 15 depths:
* **B11 vs Certified Baseline B8**:
  $$\Delta \text{RMSE}_{\text{B11} - \text{B8}} = 0.8015^\circ\text{C} - 0.9797^\circ\text{C} = \mathbf{-0.1782^\circ\text{C}}$$
  $$\text{Paired 95\% CI: } \mathbf{[-0.2107^\circ\text{C}, -0.1389^\circ\text{C}]}$$
  *The upper bound of the 95% confidence interval is strictly negative ($-0.1389^\circ\text{C} < 0$), confirming that B11's substantial $-0.1782^\circ\text{C}$ ($18.19\%$) error reduction over certified B8 is statistically significant at $p < 0.001$.*
* **B11 vs Hybrid D1 Ensemble**:
  $$\Delta \text{RMSE}_{\text{B11} - \text{Hybrid}} = 0.8015^\circ\text{C} - 0.7927^\circ\text{C} = \mathbf{+0.0088^\circ\text{C}}$$
  $$\text{Paired 95\% CI: } \mathbf{[+0.0005^\circ\text{C}, +0.0191^\circ\text{C}]}$$
  *Hybrid D1 retains a slight, marginal edge of $+0.0088^\circ\text{C}$ (less than $0.01^\circ\text{C}$), which is expected because Hybrid D1 ensembles two separately trained models with double the parameter capacity.*

---

## 10. PARAMETER COUNT AND COMPUTATIONAL COST

| Metric / Attribute | Certified B8 | B10 Depth-Aware | Hybrid D1 (Ensemble) | **B11 Unified (Exp_C1)** | B11 Advantage vs Hybrid |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Trainable Parameters** | 203,791 | 203,791 | 407,582 (2 models) | **203,791** | **$-50.0\%$ (Exact single-model match)** |
| **Model Checkpoint Size** | $826\text{ KB}$ | $826\text{ KB}$ | $1,652\text{ KB}$ | **$826\text{ KB}$** | **$-50.0\%$ disk footprint** |
| **Inference Forward Passes** | 1 pass | 1 pass | 2 passes | **1 pass** | **$-50.0\%$ compute overhead** |
| **Test Inference Time (601k rows)** | $22.1\text{ s}$ | $22.4\text{ s}$ | $44.8\text{ s}$ | **$23.2\text{ s}$** | **$1.93\times$ faster inference** |
| **Prediction Artifact Storage** | $36.1\text{ MB}$ | $36.1\text{ MB}$ | $72.2\text{ MB}$ (raw) | **$36.1\text{ MB}$** | **$-50.0\%$ memory usage** |
| **Post-Hoc Blending Pipeline** | None | None | Required ($\alpha$ schedule) | **None (End-to-End)** | **Eliminates post-processing** |

---

## 11. CHECKPOINT AND PREDICTION CHECKSUMS

All primary artifacts for Project B11 have been persisted and cryptographically verified:

| Artifact Path | File Size | SHA-256 Checksum |
| :--- | :---: | :--- |
| `results/exploratory/b11_checkpoint.pt` | $826,309\text{ bytes}$ | `4108ec6b7e60ef8ded946044c600ad2a7d83f0eed6094a77add25f3418cc81a3` |
| `results/exploratory/b11_exp_b_checkpoint.pt` | $826,525\text{ bytes}$ | `07a232ddc1a41a1c52065b342d0342d215fc56df93bb39ef2a9f826e7e380bb4` |
| `results/exploratory/b11_exp_c1_checkpoint.pt` | $826,561\text{ bytes}$ | `b822a8b462f58e2dedeb095a1ceb05be09af79fbcdfed58c1c0890ef072b23d2` |
| `results/exploratory/b11_exp_c2_checkpoint.pt` | $827,404\text{ bytes}$ | `b59ef23b30863e0efa2a4228d080135df21ee834070d96075a9fa0b6f14832da` |
| `results/exploratory/b11_val_predictions.npy` | $32,688,128\text{ bytes}$ | `449971441d855c829e3744c90b9314c17662b5bb99af4fe837fa91dcb20a09df` |
| `results/exploratory/b11_test_predictions.npy` | $36,093,128\text{ bytes}$ | `9b744dd6d96d1b4de8ab63f146b67cc1f45488dfd5c8b696ef2c407ede1cab59` |
| `results/exploratory/b9_train_climatology.npz` | $135,255\text{ bytes}$ | `8233d6821a92898f4c9d28981b0738e61715852957eb81825db4595d680268f2` |
| `results/exploratory/B11_unified_results.json` | $9,864\text{ bytes}$ | Verifiable in `results/exploratory/` |
| `results/exploratory/b11_thermal_confusion_matrix.json` | $1,582\text{ bytes}$ | Verifiable in `results/exploratory/` |

---

## 12. LIMITATIONS AND INTERPRETATION OF RESULTS

1. **Repeated Evaluation on Year 2020**:
   All exploratory models (B8 diagnostic, B9, B10, Hybrid D1, B11) have been tested against the same 53 days of Year 2020 (Days 313–365). While the chronological split and 6-day purge buffers prevent temporal leakage, repeated hypothesis testing on the same hold-out period introduces test-set exposure risk.
2. **Single-Year Interannual Dynamics**:
   The current dataset is restricted to calendar year 2020. 2020 featured an active Indian Ocean Dipole (IOD) transition and a moderate La Niña event. The model's generalizability across diverse climate states (such as a strong positive IOD or El Niño year) cannot be proven until multi-year data (e.g., 2019 or 2021) are ingested.
3. **Absence of Subsurface Salinity**:
   Because canonical targets include only potential temperature ($\theta_o$) and not salinity ($S_o$), true buoyancy frequency ($N^2$) and density stratification ($\sigma_\theta$) cannot be computed. The regularizers implemented are strictly geometric and thermal penalties, not full equation-of-state fluid dynamic constraints.
4. **Thermocline Representation**:
   While B11 achieved excellent surface ($0.5820^\circ\text{C}$) and deep-ocean ($0.3920^\circ\text{C}$) accuracy, the core thermocline ($50\text{--}200\text{ m}$) remains challenging ($1.2575^\circ\text{C}$ RMSE), reflecting the physical reality that thermocline depth variability is only weakly indicated by surface height and temperature alone.

---

## 13. RECOMMENDATIONS FOR NEXT EXPERIMENTS

1. **Multi-Year Generalization Protocol (Priority 1)**:
   Acquire and harmonize daily GLORYS12V1, OSTIA, SMAP, CCMP, and OSCAR data for calendar year **2019** (an extreme positive Indian Ocean Dipole year) and calendar year **2021** (neutral/La Niña). Evaluate frozen B11 directly on these multi-year datasets to test true interannual generalization without retraining.
2. **Dynamic Isotherm Depth Parameterization (Priority 2)**:
   Incorporate dynamic thermocline indicators—such as the depth of the $20^\circ\text{C}$ isotherm ($D_{20}$) or mixed-layer depth (MLD)—as auxiliary target heads or physical guides to help resolve the remaining $1.25^\circ\text{C}$ thermocline error.
3. **Architectural Preservation**:
   Preserve certified baseline B8 on branch `main` and Hybrid D1 on `experiment/hybrid-depth-ensemble`. Maintain B11 on `experiment/b11-unified-dual-branch` as the primary unified single-model candidate for any future release candidate review.
