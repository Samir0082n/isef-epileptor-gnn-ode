# Connectome-Constrained Graph Neural Differential Equations with Epileptor Bifurcation Dynamics for Personalized Seizure Onset Zone (SOZ) Localization

Official research repository and reproducible evaluation pipeline for the **Regeneron ISEF (CBIO)** project.

![Waveform Reconstruction](outputs/isef_poster/fig1_architecture_wave.png)

## Cohort Selection (`OpenNeuro ds004100`)
- **58** raw surgical patients audited (`src/00_audit_bids.py`, `0/58` individual DWI/T1w available in open dataset).
- **57** subjects with confirmed clinical ictal onset/offset events (`sub-HUP165` excluded: 0 annotated seizures).
- **56** subjects evaluated in strict Leave-One-Patient-Out cross-validation (`sub-HUP132` excluded due to memory streaming bounds: continuous 5.06 GB / 22-h recording).

## Key Verified Results (`N = 56`, Strict LOPO)
- **Multi-Metric SOZ Localization:** 
  - Whole-brain 82-ROI `AUROC = 0.909 ± 0.144` (`95% CI [0.864, 0.943]`), Implanted `AUROC = 0.813`, Contact-level `AUROC = 0.791` (`AUPRC = 0.447`, **#1 across all models**).
  - Statistically significantly outperforms clinical standard Epileptogenicity Index (`0.859`, `p = 9.15e-03`) and Pure VEP (`0.726`, `p = 4.42e-09`).
  - High subgroup performance: `ECoG AUROC = 0.957`, `SEEG AUROC = 0.882`, `Temporal/MTL = 0.922`, `Extratemporal = 0.876`.
- **Generative Seizure Waveform Dynamics:**
  - `Hybrid ODE` achieves spatiotemporal waveform correlation `r = 0.547` (median `0.634`), outperforming unconstrained `BlackBox Neural ODE` (`r = 0.434`, `p = 4.44e-07`).
- **Partial Observability Stress Tests:**
  - `Masked-SOZ` (SOZ contacts zeroed at test time, `N = 56`): `AUROC = 0.858`, significantly exceeding `EI` (`0.793`, `p = 6.48e-03`) and `Pure VEP` (`0.667`, `p = 4.65e-09`).
  - `Masked-ROI 20mm` (all contacts in SOZ-ROI and within 20 mm radius zeroed, `N = 55`): `AUROC = 0.684` (`AUPRC = 0.124`), **#1 overall**, statistically significantly outperforming all four baselines: `BlackBox ODE` (`0.667`, `p = 9.01e-04`), `EncoderOnly GNN` (`0.658`, `p = 4.51e-03`), `EI` (`0.631`, `p = 2.01e-02`), and `Pure VEP` (`0.611`, `p = 1.20e-02`).
- **Counterfactual Virtual Resection & Surgical Outcome:**
  - Residual non-resected excitability above bifurcation (`x₀ > -2.06`) separates seizure-free from recurrent surgical cases (`Engel 1A vs III–IV AUROC = 0.664`, `p = 0.121`).
  - Full virtual resection simulation yields `AUROC = 0.656` (`Engel 1A vs III–IV`).
- **Retrained Structural Connectome Ablation:**
  - Full retraining on `Real HCP Connectome` (`0.909 / 0.684`), `Euclidean Distance Matrix` (`0.911 / 0.690`), and `Random Graph` (`0.911 / 0.685`).
  - Demonstrates that in the absence of patient-specific DWI, the **2D Epileptor bifurcation dynamics** (rather than group-averaged normative tractography) acts as the primary invariant inductive bias providing robustness under sparse electrode coverage.

![3D Case Studies](outputs/isef_poster/fig4_3d_brain_cases.png)

## Pipeline Architecture
- `src/00_audit_bids.py`, `src/00b_verify_labels_and_atlas.py` — Automated empirical BIDS metadata audit & coordinate system checks.
- `src/01_build_connectome.py` — Parcellation mapping (Cammoun-2012, 82 ROIs) and normative structural connectome $W$.
- `src/01_preprocess_stream.py` — Out-of-core streaming preprocessor (`preload=False`, 60/120 Hz notch, 10–50 Hz log-Hilbert envelope downsampled to 2 Hz, Lead-Field $G$, and notch-filtered Epileptogenicity Index).
- `src/02_epileptor_sancheck.py` — Numerical verification of 2D Reduced Epileptor vector field, bifurcation threshold ($x_{0,\text{crit}} = -2.06$), and M4 Apple Silicon compute benchmarks.
- `src/03_models.py` — Implementations of `HybridEpileptorODE`, unconstrained `PureBlackBoxGNN_ODE`, `EncoderOnlyGNN`, and multi-seizure `Pure VEP` baselines.
- `src/04_train_lopo.py` — Leak-free 56-fold Leave-One-Patient-Out (LOPO) training framework.
- `src/04b_update_blackbox_only.py` — Fast incremental updater for unconstrained baseline comparisons.
- `src/05_evaluate_all.py` — Rigorous statistical evaluation (Mann-Whitney U, two-sided Wilcoxon signed-rank, 2000-sample bootstrap 95% CIs).
- `src/06_make_isef_figures.py` — Vector figure generator (`PDF` and 300 DPI `PNG`), 3D glass brain visualizations, and LaTeX summary tables.

## Reproduction
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Phase 0: BIDS Audit
python src/00_audit_bids.py --bids-dir ./data/ds004100_meta

# Phase 1: Atlas, Connectome & Streaming Preprocessing
python src/01_build_connectome.py
python src/01_preprocess_stream.py

# Phase 2: Dynamical Sanity Checks
python src/02_epileptor_sancheck.py

# Phase 3: LOPO Training & Ablations
python src/04_train_lopo.py --threads 2 --n-refine 10 --vep-steps 35
python src/04_train_lopo.py --connectome-mode distance --hybrid-only --threads 2 --n-refine 10
python src/04_train_lopo.py --connectome-mode random --hybrid-only --threads 2 --n-refine 10

# Phase 4: Statistical Evaluation & ISEF Poster Figures
python src/05_evaluate_all.py
python src/06_make_isef_figures.py