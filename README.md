# Connectome-Constrained Graph Neural Differential Equations with Epileptor Bifurcation Dynamics for Personalized Seizure Onset Zone (SOZ) Localization

Official codebase and evaluation pipeline for the **Regeneron ISEF (CBIO)** project.

![Waveform Reconstruction](outputs/isef_poster/fig1_architecture_wave.png)

## Cohort Selection (`OpenNeuro ds004100`)
- **58** raw subjects audited (`src/00_audit_bids.py`, `0/58` individual DWI/T1w available).
- **57** subjects with annotated ictal onset/offset events (`sub-HUP165` excluded: 0 seizure events).
- **56** subjects evaluated (`sub-HUP132` excluded: 5.06 GB / 22-h continuous EDF exceeding local M4 streaming limit).

## Key Verified Results (`N = 56`, Strict LOPO)
- **Whole-Brain & Implanted SOZ Localization:** `AUROC = 0.909 ± 0.144` (`95% CI [0.864, 0.943]`), `ImpAUROC = 0.813`, `Contact AUROC = 0.791` (`AUPRC = 0.447`, #1 across all models), outperforming Epileptogenicity Index (`0.859`, `p = 9.15e-03`) and Pure VEP (`0.726`, `p = 4.42e-09`); `ECoG AUROC = 0.957`, `SEEG AUROC = 0.882`, `Temporal/MTL = 0.922`, `Extratemporal = 0.876`.
- **Generative Seizure Dynamics:** `Hybrid ODE` achieves spatiotemporal waveform correlation `r = 0.547` (median `0.634`) vs `BlackBox Neural ODE r = 0.114` (`p = 9.49e-10`).
- **Partial Observability Stress Tests:**
  - `Masked-SOZ (SOZ contacts zeroed, N = 56)`: `AUROC = 0.858` (`AUPRC = 0.428`), significantly outperforming `EncoderOnly GNN` (`0.850`, `p = 3.29e-02`), `EI` (`0.793`, `p = 6.48e-03`), and `Pure VEP` (`0.667`, `p = 4.65e-09`).
  - `Masked-ROI 20mm (all SOZ-ROI & 20mm neighbor contacts zeroed, N = 55)`: `AUROC = 0.684` (`AUPRC = 0.124`), **#1 overall** and statistically significantly beating **all 4 baselines**: `EncoderOnly GNN` (`0.658`, `p = 4.51e-03`), `BlackBox ODE` (`0.656`, `p = 3.72e-03`), `EI` (`0.631`, `p = 2.01e-02`), and `Pure VEP` (`0.611`, `p = 1.20e-02`).
- **Counterfactual Virtual Resection & Surgical Outcome:** Pure Epileptor virtual resection achieves `AUROC = 0.623` (`Engel I = 0.142` vs `II–IV = 0.228`) and `0.659` (`Engel 1A = 0.095` vs `III–IV = 0.222`); non-resected residual excitability (`> -2.06`) reaches `AUROC = 0.664` (`Engel 1A vs III–IV`, `p = 0.121`), consistent with dataset ground-truth resection overlap (`0.676` vs `0.638`, 29/58 selective laser ablations).
- **Retrained Normative Connectome Ablation:** Full LOPO retraining on `Real HCP` (`0.909 / 0.684`), `Euclidean Distance` (`0.911 / 0.690`), and `Random Graph` (`0.911 / 0.685`) isolates the **2D Epileptor bifurcation ODE** (rather than group-averaged healthy tractography) as the primary driver of dynamic fidelity and `Masked-ROI` robustness when patient-specific DWI is absent.

![3D Case Studies](outputs/isef_poster/fig4_3d_brain_cases.png)

## Pipeline
- `src/00_audit_bids.py`, `src/00b_verify_labels_and_atlas.py` — BIDS metadata & MNI152 alignment audit (`ds004100`).
- `src/01_build_connectome.py` — Cammoun-2012 (82 ROIs) + ENIGMA HCP normative connectome `W`.
- `src/01_preprocess_stream.py` — Streaming preprocessing (`preload=False`, 60/120 Hz notch, 10–50 Hz log-Hilbert envelope at 2 Hz, Lead-Field `G`, `EI`).
- `src/02_epileptor_sancheck.py` — 2D Reduced Epileptor physics, gradient check, and M4 CPU vs MPS benchmark (`CPU float32` 2.2x faster than `MPS`).
- `src/03_models.py` — `HybridEpileptorODE`, `PureBlackBoxGNN_ODE`, `EncoderOnlyGNN`, `fit_pure_vep_patient_multisz`, `refine_x0_ode`.
- `src/04_train_lopo.py` — Leak-free 56-fold LOPO training (`--top-k 0`, full connectome).
- `src/05_evaluate_all.py` — Statistical evaluation, `Masked-SOZ`, `Masked-ROI 20mm`, Virtual Resection & retrained ablations.
- `src/06_make_isef_figures.py` — Vector figures (`PDF` + `300 DPI PNG`), 3D brain renders, and CSV/LaTeX tables.

## Reproduction
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
aws s3 sync --no-sign-request s3://openneuro.org/ds004100 ./data/ds004100_meta --exclude "*" --include "*.tsv" --include "*.json" --include "*README*"
python src/00_audit_bids.py --bids-dir ./data/ds004100_meta
python src/01_build_connectome.py
python src/01_preprocess_stream.py
python src/02_epileptor_sancheck.py
python src/04_train_lopo.py --threads 2 --n-refine 8 --vep-steps 30
python src/04_train_lopo.py --connectome-mode distance --hybrid-only --threads 2 --n-refine 8
python src/04_train_lopo.py --connectome-mode random --hybrid-only --threads 2 --n-refine 8
python src/05_evaluate_all.py
python src/06_make_isef_figures.py