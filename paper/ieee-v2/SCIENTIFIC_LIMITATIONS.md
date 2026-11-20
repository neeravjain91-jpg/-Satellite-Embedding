# IEEE Manuscript V2: Scientific Limitations and Methodological Disclosures

This document provides a transparent, exhaustive disclosure of all scientific qualifications, computational limitations, and experimental constraints governing the findings presented in IEEE Manuscript V2.

---

## 1. Provenance and Seed Reporting Disclosures

### Disclosure 1: Master Table Provenance (Seed 42)
All primary numbers presented in the master performance table (Table IV) and main text reflect models trained with **Seed 42**. 
- Seed 42 is the evaluated instance chosen during original research development.
- For all stochastic neural models (B9, B10, Hybrid D1, B11), Seed 42 numbers are presented alongside the 3-seed mean and sample standard deviation ($s$, with $N=3$).
- On the authoritative 2021 Full Year benchmark, the multi-seed mean for Hybrid D1 actually yields a slightly lower (superior) unweighted RMSE ($0.8405 \pm 0.0088^\circ\text{C}$) than Seed 42 ($0.8501^\circ\text{C}$).
- Seed 42 results must never be cited or described as multi-seed averages.

### Disclosure 2: Parentage of Hybrid D1
Hybrid D1 is an ensemble composite model that dynamically blends:
1. The certified frozen Baseline B8 checkpoint (`c8c6a073...`), and
2. The corrected Baseline B10 Seed 42 checkpoint (`d7098cc6...`).
Its depth-dependent sigmoidal blending function:
$$\alpha(z) = \frac{1}{1 + \exp\left(-\frac{z - 35\,\text{m}}{15\,\text{m}}\right)}$$
was chosen strictly on the 2020 Validation split (Days 259–305) to minimize validation RMSE ($0.8125^\circ\text{C}$) before evaluating any test horizon.

---

## 2. Chronological and Overlap Disclosures

### Disclosure 3: Holdout Reclassification (2021 Late-Year Period)
The 53-day evaluation window spanning November 9 to December 31, 2021 (Days 312–364) was previously described in exploratory reports as a *"pristine blind holdout"*. Forensic audit of repository history (Git commits `e998461` and `5e55dbb`) disproved this claim, demonstrating that 2021 data had been downloaded, preprocessed, and evaluated weeks before remediation began. 
- In Manuscript V2, this period is strictly designated as a **"Separately reported late-year 2021 evaluation period"**.
- It serves as a calendar-matched seasonal control against the 2020 Test period (Days 313–365), not an unexposed holdout.

### Disclosure 4: Non-Independence of 2021 Evaluation Horizons
The three 2021 evaluation periods:
- 2021 Eval A (Days 0–251, 252 d),
- 2021 Late-Year (Days 312–364, 53 d), and
- 2021 Full Year (Days 0–364, 365 d)
are not three independent experimental replications. Eval A and Late-Year are strict subsets of Full Year. They are reported to facilitate seasonal comparisons, but must be treated as nested intervals within the single annual cycle parent.

---

## 3. Observational and Thermodynamic Disclosures

### Disclosure 5: Assimilation In-Sample Nature of GLORYS12V1 (Comparison A)
In Table VIII, Comparison A evaluates GLORYS12V1 ocean reanalysis against in-situ ARGO profiles ($0.7357^\circ\text{C}$ point RMSE in 2021). 
- GLORYS12V1 assimilates along-track altimetry, satellite SST, and in-situ ARGO temperature and salinity profiles.
- Consequently, Comparison A represents an **in-sample data assimilation-consistency residual**, not an independent observational prediction.
- Comparison B (ML Models vs. ARGO, $0.9507^\circ\text{C}$ for Hybrid D1) represents true out-of-sample observational validation.
- Conflating Comparison A and Comparison B would be scientifically invalid.

### Disclosure 6: Hydrostatic Pressure Bracket Reconciliation (35,521 Records)
The 35,521-record difference between early exploratory audits ($1,452,380$ raw ERDDAP records) and the remediation dataset ($1,487,901$ records) was audited down to the single observation:
- Early audit scripts queried hydrostatic pressure $p \in [0.0, 1000.0]\,\text{dbar}$.
- The remediation pipeline expanded the query to $p \in [0.0, 1050.0]\,\text{dbar}$ to symmetrically bracket $1,000\,\text{m}$ geometric depth (which corresponds to $\sim 1008.3\,\text{dbar}$ at $15^\circ\text{N}$, with $\pm 30\,\text{m}$ tolerance reaching $1038\,\text{dbar}$).
- Exactly 35,521 records have $p \in (1000.0, 1050.0]\,\text{dbar}$.

---

## 4. Statistical Resampling Limitations

### Disclosure 7: 4-Block Degeneracy in 53-Day Bootstrap Testing
In 53-day evaluation windows (2020 Test and 2021 Late-Year), moving-block bootstrap testing with block length $L=14\,\text{days}$ yields an effective sample size of:
$$K = \frac{53}{14} \approx 3.79 \implies 4\text{ effective blocks}.$$
With only four blocks, the number of non-overlapping multiset combinations is severely constrained, establishing an exact two-sided sign-test floor of:
$$p \geq 2 \times \left(\frac{1}{2}\right)^4 = 0.1250.$$
Under this configuration, no candidate model can achieve statistical significance at $\alpha = 0.05$. Therefore, claims of domain generalization must prioritize the 365-day Full Year evaluation and float-clustered ARGO resampling ($G=67$ and $G=113$ independent clusters).

---

## 5. Physical and Theoretical Interpretations

### Disclosure 8: Planetary Waves as Hypotheses, Not Demonstrated Mechanisms
In physical discussion of thermocline heave in the North Indian Ocean, westward-propagating Rossby waves and equatorial Kelvin waves are recognized dynamic drivers. However:
- The deep learning models evaluate point-wise or local 1D convolutional receptive fields.
- The framework does not perform 2D Radon transforms, continuous-wavelet decomposition, or modal dynamical decomposition to isolate specific wave numbers.
- Connecting model thermocline sensitivity to planetary wave dynamics represents a **theoretically consistent physical hypothesis**, not an experimentally demonstrated or isolated mechanism.

### Disclosure 9: Regional Barrier Layer Sensitivity
The superiority of unconditioned altimetric CNNs (Baseline B8, $0.8124^\circ\text{C}$) over reference-conditioned models (Hybrid D1, $0.9898^\circ\text{C}$) in the Bay of Bengal highlights that climatology conditioning can be counterproductive in regions with strong freshwater stratification and ephemeral barrier layers. Future architectures operating in river-dominated basins should incorporate dynamic salinity stratification embeddings rather than static thermal climatologies.
