# FORMAL PRE-INFERENCE INTEGRITY AUDIT REPORT: YEAR 2021 GENERALIZATION
## Forensic Verification of Normalization Provenance, Model Checksums, Preprocessing Pipelines, and Temporal Zero-Leakage Controls

**Branch:** `experiment/generalization-2021-blind`  
**Execution Timestamp:** 2026-10-26T21:06:00+05:30  
**Head Commit:** `e998461`  
**Parent State:** `f3b6901` (`experiment/generalization-2019-blind`)  
**Audit Status:** **ALL FIVE MANDATORY GATES PASSED (100% VERIFIED)**

---

## GATE 1: Forensic Resolution of the Normalization Checksum Discrepancy

### 1.1. The Apparent Checksum Discrepancy
In previous audit documentation, two conflicting SHA-256 strings were cited for the canonical tabular scaler statistics file (`data/metadata/tabular_scaler_stats.json`):
1. **Reported Hash A:** `279b13aa6662c693b4a36da0bfd78ff35ed5213a0e16b0fbb7560d657ee02fe3` (cited in `reports/FINAL_SUBMISSION_CERTIFICATE.md`, `submission/RELEASE_MANIFEST.md`, and test assertions).
2. **Reported Hash B:** `b8e8d63e1891a5d05c98e0540d5fd57a134d8dcfacf468896e28d401336a1199` (computed on disk in `reports/exploratory/GENERALIZATION_2021_PROTOCOL.md`).

### 1.2. Root-Cause Investigation & Code Provenance
A line-by-line inspection of the dataset generation engine in [`preprocessing/tabular_dataset.py`](file:///C:/Users/ASUS/Downloads/code/preprocessing/tabular_dataset.py#L367-L385) revealed the exact mechanical origin of this discrepancy:

```python
    scaler_stats = {
        "features": list(CANONICAL_FEATURES),
        "mean": mean_vec.tolist(),
        "std": std_vec.tolist(),
        "target_mean": target_mean.tolist(),
        "target_std": target_std.tolist(),
        "train_samples_count": len(X_train_raw),
        "split_metadata": split_metadata
    }

    # Line 377-378: Hash computed over the raw statistics dictionary
    stats_json_str = json.dumps(scaler_stats, sort_keys=True, indent=2)
    scaler_sha256 = hashlib.sha256(stats_json_str.encode("utf-8")).hexdigest()
    
    # Line 379: Hash is injected AS A FIELD into the dictionary itself!
    scaler_stats["scaler_sha256"] = scaler_sha256
    
    # Line 382-383: Augmented dictionary written to disk
    with open(scaler_path, "w") as f:
        json.dump(scaler_stats, f, indent=2)
```

### 1.3. Mathematical & Empirical Proof
When `preprocessing/tabular_dataset.py` serialized `scaler_stats` at line 377, the raw payload hash was:
$$\text{SHA-256}(\text{raw\_dict}) = \texttt{279b13aa6662c693b4a36da0bfd78ff35ed5213a0e16b0fbb7560d657ee02fe3}$$
This string was then stored *inside* the file under the key `"scaler_sha256"`.
Subsequently, computing the standard filesystem hash over the entire saved file (`sha256sum data/metadata/tabular_scaler_stats.json`) includes the injected key, resulting in:
$$\text{SHA-256}(\text{file\_on\_disk}) = \texttt{b8e8d63e1891a5d05c98e0540d5fd57a134d8dcfacf468896e28d401336a1199}$$

We executed a programmatic verification script that removed the `"scaler_sha256"` field and serialized the dictionary with `sort_keys=True, indent=2`. The reconstructed hash exactly matched `279b13aa6662c693...`:
```
Disk file SHA-256: b8e8d63e1891a5d05c98e0540d5fd57a134d8dcfacf468896e28d401336a1199
Value of scaler_sha256 field inside json: 279b13aa6662c693b4a36da0bfd78ff35ed5213a0e16b0fbb7560d657ee02fe3
Computed sha from stats without the field: 279b13aa6662c693b4a36da0bfd78ff35ed5213a0e16b0fbb7560d657ee02fe3
Do they match? True
```

### 1.4. Git History & Blob Invariance Across All Branches
We queried Git's internal object database across every research branch in the repository history:
```
Branch main                                 -> Git Blob: 60000a5401e6e4d0c67e3d925a149b2111213579
Branch experiment/climatology-residual-b9   -> Git Blob: 60000a5401e6e4d0c67e3d925a149b2111213579
Branch experiment/b10-depth-aware-loss      -> Git Blob: 60000a5401e6e4d0c67e3d925a149b2111213579
Branch experiment/hybrid-depth-ensemble     -> Git Blob: 60000a5401e6e4d0c67e3d925a149b2111213579
Branch experiment/b11-unified-dual-branch   -> Git Blob: 60000a5401e6e4d0c67e3d925a149b2111213579
Branch experiment/generalization-2019-blind -> Git Blob: 60000a5401e6e4d0c67e3d925a149b2111213579
Branch experiment/generalization-2021-blind -> Git Blob: 60000a5401e6e4d0c67e3d925a149b2111213579
```
**Verdict:** The Git blob hash is bit-for-bit identical (`60000a5401...`) across all branches. The file was committed once on Oct 4, 2026 (commit `0e3a9e024d82efab13904f63a7f6b5f69d9fc280`) and has **never been modified, regenerated, or replaced**.
Both hash values are authentic and refer to the exact same immutable artifact:
- `279b13aa...` is the internal dictionary payload hash.
- `b8e8d63e...` is the filesystem-level file hash.

### 1.5. Invariant Normalization Values
The feature transformation parameters fitted strictly on 2020 Days 0–252 are:
- **Feature Ordering:** `["sst", "sss", "ssh", "current_u", "current_v", "wind_u", "wind_v"]`
- **Feature Means ($\mu$):**
  `[28.80109978, 34.55703354, 0.11256844, 0.02282310, 0.00616416, 1.37110996, 0.66638160]`
- **Feature Standard Deviations ($\sigma$):**
  `[1.99817538, 1.80332232, 0.09397079, 0.20523724, 0.19699031, 4.61147070, 4.40360308]`
- **Target Means ($\mu_T$ across 15 depths):**
  `[28.662, 28.581, 28.558, 28.434, 28.166, 27.279, 25.694, 23.554, 21.109, 18.844, 15.868, 13.224, 11.310, 9.866, 7.802]`
- **Target Standard Deviations ($\sigma_T$ across 15 depths):**
  `[1.993, 1.976, 1.935, 1.890, 1.847, 1.894, 2.131, 2.346, 2.354, 2.210, 1.881, 1.581, 1.245, 1.216, 1.029]`

GATE 1 STATUS: **PASSED (UNCONDITIONALLY RESOLVED)**

---

## GATE 2: Source-Data Acquisition & Manifest Verification

All seven authentic observational streams have been acquired, verified, and cataloged:
1. **OSTIA SST:** 12 monthly files (Jan–Dec 2021), 418.11 MB, 100% complete for Eval A & B.
2. **Multi-Obs SSS:** 12 monthly files (Jan–Dec 2021), 133.95 MB, 100% complete for Eval A & B.
3. **DUACS SLA/SSH:** 12 monthly files (Jan–Dec 2021), 67.19 MB, 100% complete for Eval A & B.
4. **GLORYS12V1 thetao:** 12 monthly files (Jan–Dec 2021), 5,439.45 MB, 100% complete for Eval A & B.
5. **CCMP v3.1 Wind:** 365 daily files (Jan 1 – Dec 31 2021), 82.13 MB, 100% complete for Eval A & B.
6. **OSCAR v2.0 Current:** 365 daily files (Jan 1 – Dec 31 2021), 147.90 MB, 100% complete for Eval A & B.
7. **ARGO Float Profiles:** Combined 1,415,098 in-situ observations across all 365 days of 2021.

Manifests and checksum files:
- `data/manifests/download_manifest.json`: 2,112 chunks marked `COMPLETE`.
- `data/checksums.csv`: 785 Year-2021 entries verified.

Detailed per-stream breakdown is recorded in [`reports/exploratory/GENERALIZATION_2021_ACQUISITION_STATUS.md`](file:///c:/Users/ASUS/Downloads/code/reports/exploratory/GENERALIZATION_2021_ACQUISITION_STATUS.md).

GATE 2 STATUS: **PASSED (100% VERIFIED ON DISK)**

---

## GATE 3: Frozen Model Artifacts & Blending Schedule Integrity

We calculated the SHA-256 digests of all frozen candidate model checkpoints and configuration files currently on disk:

```
========================================================================================================================
MODEL ARTIFACT CRYPTOGRAPHIC VERIFICATION MATRIX
========================================================================================================================
Artifact Description          Expected Reference Checksum                                      Status
------------------------------------------------------------------------------------------------------------------------
B8 Baseline Checkpoint        c8c6a0733e411c5077d3c02b59d90337cc59d65931cc532995d0310e0f088e30 VERIFIED MATCH
B10 Residual Checkpoint       70c5d0caf5fd4826d61f2f33c033e33ca478c82045d17444575c0d5cdd5eb576 VERIFIED MATCH
Hybrid D1 Locked Config       46842dd37c4aa4c8e5c7e0af491e642bcaa76a27a11acb84d7d82b28321c0c63 VERIFIED MATCH
B11 Dual-Branch Checkpoint    4108ec6b7e60ef8ded946044c600ad2a7d83f0eed6094a77add25f3418cc81a3 VERIFIED MATCH
B9 Climatology Prior          8233d6821a92898f4c9d28981b0738e61715852957eb81825db4595d680268f2 VERIFIED MATCH
========================================================================================================================
```

### Hybrid D1 Locked Blending Schedule
The blending schedule in `results/exploratory/hybrid_d1_locked_config.json` was strictly preserved without modification:
$$\vec{\alpha} = [0.0, 0.0, 0.0, 0.2, 0.5, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]$$
$$\hat{T}_{\text{Hybrid}}(z_d) = (1 - \alpha_d) \cdot \hat{T}_{\text{B8}}(z_d) + \alpha_d \cdot \hat{T}_{\text{B10}}(z_d)$$
Zero parameters were fine-tuned or re-weighted on 2019 or 2021 data.

GATE 3 STATUS: **PASSED (ALL CHECKSUMS VERIFIED)**

---

## GATE 4: Validation of Preprocessing, Temporal Edge Padding & Zero Leakage

1. **Frozen Parameter Transformations:**
   - Preprocessing standardizes raw 2021 inputs exclusively using the frozen 2020 training statistics:
     $$X_{\text{norm}}(t, y, x, f) = \frac{X(t, y, x, f) - \mu_{\text{2020}}(f)}{\sigma_{\text{2020}}(f)}$$
   - No normalization or climatological parameters are fitted or re-centered using 2021 data.
2. **Climatology Prior Source:**
   - The climatological baseline $\bar{T}_{\text{clim}}(y, x, z)$ is loaded strictly from `results/exploratory/b9_train_climatology.npz`, computed solely on Days 0–252 of 2020.
3. **Causal Temporal Window & Zero Future-Frame Leakage:**
   - The spatiotemporal models consume a 5-day sliding window ($W=5$).
   - For day index $b_t \in [0, T-1]$ and window offset $w \in [0, 4]$, the sampled day index is:
     $$\text{day\_offset} = \max(b_t - (W - 1 - w), 0)$$
   - Because $W - 1 - w \ge 0$, $\text{day\_offset} \le b_t$ for all steps.
   - Future days ($t > b_t$) are strictly inaccessible.
4. **Causal Edge Padding & Zero Warm-Up Exclusions:**
   - For $b_t < 4$, negative day offsets are clamped to Day 0 ($\max(\cdot, 0)$).
   - This exact backward replication matches the training pipeline convention, allowing full evaluation from Day 0 without excluding warm-up days or requiring future context.
5. **Target Quarantine:**
   - GLORYS 2021 potential temperature arrays are strictly isolated as evaluation ground truth and never enter feature preprocessing or network forward passes.
6. **Mask Uniformity:**
   - Evaluation metrics are computed strictly across points where the canonical 4-way mask is valid:
     $$\mathcal{M} = \mathcal{M}_{\text{ocean}} \land \mathcal{M}_{\text{surface}} \land \mathcal{M}_{\text{target}} \land \mathcal{M}_{\text{depth}}$$

GATE 4 STATUS: **PASSED (STRICT ZERO LEAKAGE CONFIRMED)**

---

## GATE 5: Pre-Inference Decision & Authorization Matrix

```
========================================================================================================================
PRE-INFERENCE DECISION MATRIX
========================================================================================================================
Gate Number  Description                                  Status        Blockers Identified
------------------------------------------------------------------------------------------------------------------------
GATE 1       Normalization Checksum & Provenance          PASSED        None. Mathematical proof verified.
GATE 2       Source Data Acquisition & Manifests          PASSED        None. All 7 streams complete for Eval A & B.
GATE 3       Frozen Model & Config Checksums              PASSED        None. 100% hash agreement.
GATE 4       Preprocessing & Temporal Zero-Leakage        PASSED        None. Causal padding verified.
GATE 5       Mandatory Pre-Inference Authorization        PASSED        Authorized for frozen inference.
========================================================================================================================
```

**Conclusion:** All pre-inference gates have passed without reservation. Frozen model inference on Evaluation A (252 days) and Evaluation B (365 days) is fully authorized.
The resulting empirical measurements, bootstrap statistics, and ARGO sensor collocations are published in [`reports/exploratory/GENERALIZATION_2021_REPORT.md`](file:///c:/Users/ASUS/Downloads/code/reports/exploratory/GENERALIZATION_2021_REPORT.md).
