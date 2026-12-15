# Connectome-Constrained Graph Neural Differential Equations with Epileptor Bifurcation Dynamics for Personalized Seizure Onset Zone (SOZ) Localization

Official codebase and evaluation pipeline for the **Regeneron ISEF (CBIO)** project.

![Waveform Reconstruction](outputs/isef_poster/fig1_architecture_wave.png)

## Key Verified Results (OpenNeuro `ds004100`, N = 56, Strict LOPO)
- **Whole-Brain SOZ Localization:** `AUROC = 0.918 ± 0.125` (`95% CI [0.881, 0.947]`), outperforming Epileptogenicity Index (`0.859`, `p = 3.45e-03`) and Pure VEP (`0.794`, `p = 4.15e-08`).
- **Implanted-Only & Contact Localization:** `ImpAUROC = 0.823`, `Contact AUROC = 0.790` (vs EI `0.743` / `0.691`), `ECoG AUROC = 0.962` (`P@5 = 0.794`), `Extratemporal AUROC = 0.892`.
- **Generative Seizure Dynamics:** `Hybrid ODE` achieves `r = 0.495` vs `BlackBox Neural ODE r = 0.222` (`p = 1.05e-07`).
- **Masked-SOZ Stress Test:** `AUROC = 0.856` when all SOZ electrodes are zeroed at inference (vs EI `0.793`, `p = 4.89e-03`).
- **Surgical Outcome Prediction (`Engel 1A vs III–IV`):** non-resected residual excitability (`> -2.06`) reaches `AUROC = 0.700` (`p = 0.065`); virtual resection yields `AUROC = 0.617` (`Engel I vs II–IV`) vs `BlackBox = 0.408`.

![3D Case Studies](outputs/isef_poster/fig4_3d_brain_cases.png)

## Pipeline
- `src/00_audit_bids.py`, `src/00b_verify_labels_and_atlas.py` — BIDS metadata audit (`ds004100`).
- `src/01_build_connectome.py` — Cammoun-2012 (82 ROIs) + ENIGMA HCP normative connectome `W`.
- `src/01_preprocess_stream.py` — Streaming preprocessing (`preload=False`, 60 Hz notch, 10–50 Hz log-Hilbert envelope at 2 Hz, Lead-Field `G`, `EI`).
- `src/02_epileptor_sancheck.py` — 2D Reduced Epileptor physics & gradient verification.
- `src/03_models.py` — `HybridEpileptorODE`, `PureBlackBoxGNN_ODE`, `EncoderOnlyGNN`, `PureVEP`, `refine_x0_ode`.
- `src/04_train_lopo.py` — Leak-free 56-fold LOPO training.
- `src/05_evaluate_all.py` — Statistical evaluation, Masked-SOZ, Virtual Resection & ablations.
- `src/06_make_isef_figures.py` — Vector figures, 3D brain renders, and CSV/LaTeX tables.

## Reproduction
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
aws s3 sync --no-sign-request s3://openneuro.org/ds004100 ./data/ds004100_meta --exclude "*" --include "*.tsv" --include "*.json" --include "*README*"
python src/00_audit_bids.py --bids-dir ./data/ds004100_meta
python src/01_build_connectome.py
python src/01_preprocess_stream.py
python src/04_train_lopo.py --threads 2 --top-k 15
python src/05_evaluate_all.py --fold-dir ./outputs/lopo_folds_v3 --top-k 15
python src/06_make_isef_figures.py
