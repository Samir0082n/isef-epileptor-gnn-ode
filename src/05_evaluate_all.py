#!/usr/bin/env python3
"""
Phase 4 (v8.2 Final): Leak-Free Statistical Evaluation across all 56 LOPO folds.
Additions over v8.1:
  - Reports ODE Refinement effect (Amortized -> Refined) on Standard, Masked-SOZ, AND Masked-ROI (20mm).
  - Evaluates Virtual Resection consistently for both Full Hybrid ODE (res=True + adaptive tau)
    and Pure Epileptor core (res=False), and uses centered ictal_node_activity() for v2 BlackBox ODE.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


M = load_module(Path(__file__).resolve().parent / "03_models.py", "epilepsy_models")
T_MOD = load_module(Path(__file__).resolve().parent / "04_train_lopo.py", "train_lopo")


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(y_score)[::-1][:k]
    return float(y_true[order].sum() / min(k, int(y_true.sum())))


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(y_true) == 0 or y_true.sum() == 0:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0 or a.std() < 1e-8 or b.std() < 1e-8:
        return float("nan")
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float, float]:
    v = vals[~np.isnan(vals)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    return float(v.mean()), float(v.std()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_wilcoxon_two_sided(a: np.ndarray, b: np.ndarray) -> float:
    mask = (~np.isnan(a)) & (~np.isnan(b))
    if mask.sum() < 5 or np.allclose(a[mask] - b[mask], 0.0):
        return float("nan")
    try:
        _, p = wilcoxon(a[mask], b[mask], alternative="two-sided")
        return float(p)
    except Exception:
        return float("nan")


def safe_mwu(g1: np.ndarray, g0: np.ndarray) -> float:
    if len(g1) < 2 or len(g0) < 2:
        return float("nan")
    try:
        _, p = mannwhitneyu(g1, g0, alternative="two-sided")
        return float(p)
    except Exception:
        return float("nan")


def compute_ei_region(pt: dict, mask_mode: str = "none") -> np.ndarray:
    obs = T_MOD.build_obs_mask(pt, mask_mode=mask_mode, radius_mm=20.0)
    if not obs.any():
        return np.zeros(82, dtype=np.float32)
    ei_obs = pt["ei_scores"][obs]
    g_obs = pt["G"][obs]
    w_proj = g_obs.t()
    cov = w_proj.sum(dim=1)
    return (torch.matmul(w_proj, ei_obs) / (cov + 0.25)).numpy()


def simulate_virtual_resection(
    model_cls,
    state_dict: dict,
    w_norm: torch.Tensor,
    x0_hat: torch.Tensor,
    resect_regions: torch.Tensor,
    pt: dict,
    is_hybrid: bool,
    use_residual: bool = False,
    use_adaptive_tau: bool = False,
    legacy_bb: bool = False,
) -> float:
    """
    Counterfactual Virtual Resection:
      - Computes patient-specific tau_scale on the intact connectome encoder first (if enabled).
      - Zeroes structural connections to/from resect_regions and clamps resected x0 = -2.55.
      - Measures mean ictal excess activity over [0s, +55s] in the top-3 non-resected regions.
    """
    if is_hybrid:
        model = model_cls(w_norm=w_norm.clone(), use_residual=use_residual)
    else:
        model = model_cls(w_norm=w_norm.clone())
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    with torch.no_grad():
        tau_mean = None
        if use_adaptive_tau:
            env_obs_list = [w[pt["good_mask"]] for w in pt["sz_wins"]]
            g_obs_list = [pt["G"][pt["good_mask"]]] * len(env_obs_list)
            _, _, _, _, (tau_scale, _) = model.encoder(env_obs_list, g_obs_list)
            tau_mean = tau_scale.mean(dim=0, keepdim=True)

        w_vr = w_norm.clone()
        w_vr[resect_regions, :] = 0.0
        w_vr[:, resect_regions] = 0.0
        model.W.copy_(w_vr)
        if is_hybrid:
            model.deg.copy_(w_vr.sum(dim=1))

        x0_vr = x0_hat.clone().unsqueeze(0)
        x0_vr[:, resect_regions] = -2.55
        x_init = torch.full((1, w_norm.shape[0]), M.X_PREICTAL_START)
        z_init = torch.full((1, w_norm.shape[0]), M.Z_PREICTAL_START)

        x_traj = model.integrate(x0_vr, x_init, z_init, tau_scale=tau_mean)
        if legacy_bb:
            excess = torch.clamp(M.ictal_readout_activation(x_traj[:, 0, :]), min=0.0)
        else:
            excess = model.ictal_node_activity(x_traj[:, 0, :])

        non_res = ~resect_regions
        if not non_res.any():
            return 0.0
        return float(excess[13:, non_res].mean(dim=0).topk(min(3, int(non_res.sum()))).values.mean().item())


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v8.2 LOPO folds + retrained connectome ablations.")
    parser.add_argument("--fold-dir", type=str, default="./outputs/lopo_folds_v4")
    parser.add_argument("--dist-dir", type=str, default="./outputs/lopo_folds_v4_distance")
    parser.add_argument("--rand-dir", type=str, default="./outputs/lopo_folds_v4_random")
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--min-mroi-contacts", type=int, default=5)
    args = parser.parse_args()

    torch.set_num_threads(2)
    atlas = torch.load("./data/atlas_connectome.pt", weights_only=False)
    dist_mm = atlas["dist_mm"].numpy()
    w_real = T_MOD.build_connectome_variant(atlas, "real", top_k=args.top_k, seed=42)

    patients = T_MOD.load_cached_cohort(Path("./data/cache"))
    fold_dir = Path(args.fold_dir)
    dist_dir = Path(args.dist_dir)
    rand_dir = Path(args.rand_dir)

    rows: list[dict[str, Any]] = []
    lines: list[str] = []

    def log(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    log("=" * 88)
    log(f"PHASE 4 (v8.2 FINAL): FULL LOPO STATISTICAL EVALUATION ({fold_dir})")
    log("=" * 88)

    for pt in patients:
        sub = pt["subject_id"]
        f_path = fold_dir / f"fold_{sub}.pt"
        if not f_path.exists():
            continue
        fold = torch.load(f_path, weights_only=False)

        clin = pt["clinical"]
        outcome = clin.get("outcome", "")
        engel = str(clin.get("engel", ""))
        engel_fail_34 = 1 if engel.startswith(("3", "4")) else (0 if engel.startswith("1") else np.nan)
        engel_1a_vs_34 = 1 if engel.startswith(("3", "4")) else (0 if engel == "1A" else np.nan)
        engel_fail_24 = 1 if outcome == "F" else 0
        target = str(clin.get("target", "")).upper()
        lobe_group = "Temporal" if target in {"TEMPORAL", "MTL"} else "Extratemporal"

        good = pt["good_mask"].numpy()
        soz_c = pt["soz_mask"].numpy()
        soz_r = pt["soz_regions"].numpy()
        res_r = pt["resect_regions"].numpy()
        res_r_t = pt["resect_regions"]
        samp_r = pt["sampled_regions"].numpy()

        ei_c = pt["ei_scores"].numpy()
        ei_r = compute_ei_region(pt, "none")
        ei_msk_r = compute_ei_region(pt, "soz_contacts")
        ei_roi_r = compute_ei_region(pt, "soz_roi_20mm")

        vep_r = fold["vep_std"]["x0"].numpy()
        vep_c = fold["vep_std"]["contact_scores"].numpy()
        vep_msk_r = fold["vep_masked"]["x0"].numpy()
        vep_roi_r = fold["vep_masked_roi"]["x0"].numpy()

        enc_r = fold["enc_std"]["x0_refined"].numpy()
        enc_c = fold["enc_std"]["contact_scores"].numpy()
        enc_msk_r = fold["enc_masked"]["x0_refined"].numpy()
        enc_roi_r = fold["enc_masked_roi"]["x0_refined"].numpy()

        bb_r = fold["bb_std"]["x0_refined"].numpy()
        bb_c = fold["bb_std"]["contact_scores"].numpy()
        bb_msk_r = fold["bb_masked"]["x0_refined"].numpy()
        bb_roi_r = fold["bb_masked_roi"]["x0_refined"].numpy()

        hyb_r = fold["hyb_std"]["x0_refined"].numpy()
        hyb_amort_r = fold["hyb_std"].get("x0_amortized", fold["hyb_std"]["x0_refined"]).numpy()
        hyb_c = fold["hyb_std"]["contact_scores"].numpy()
        hyb_msk_r = fold["hyb_masked"]["x0_refined"].numpy()
        hyb_msk_amort_r = fold["hyb_masked"].get("x0_amortized", fold["hyb_masked"]["x0_refined"]).numpy()
        hyb_roi_r = fold["hyb_masked_roi"]["x0_refined"].numpy()
        hyb_roi_amort_r = fold["hyb_masked_roi"].get("x0_amortized", fold["hyb_masked_roi"]["x0_refined"]).numpy()
        n_mroi_ch = int(fold["hyb_masked_roi"]["n_obs_contacts"])
        mroi_valid = n_mroi_ch >= args.min_mroi_contacts

        yh_hyb = fold["hyb_std"]["y_hat_sz0"].numpy()
        y_obs0 = M.downsample_target(pt["sz_wins"][0][pt["good_mask"]], target_t=yh_hyb.shape[0]).numpy()
        hyb_corr = safe_corr(yh_hyb, y_obs0)
        bb_corr = safe_corr(fold["bb_std"]["y_hat_sz0"].numpy(), y_obs0)
        vep_corr = safe_corr(fold["vep_std"]["y_hat_sz0"].numpy(), y_obs0)

        d_to_res = dist_mm[:, res_r].min(axis=1) if res_r.any() else np.full(82, 999.0)
        far_non_res = (~res_r) & (d_to_res > 25.0)
        hyb_max_far = float(hyb_r[far_non_res].max()) if far_non_res.any() else -2.6
        hyb_n_above_far = int((hyb_r[far_non_res] > -2.06).sum()) if far_non_res.any() else 0
        gt_soz_frac_res = float((soz_r & res_r).sum() / max(1, soz_r.sum()))

        def surgical_biomarkers(r_scores: np.ndarray, is_x0: bool = True) -> dict[str, float]:
            in_res = r_scores[res_r] if res_r.any() else np.array([np.nan])
            out_res = r_scores[~res_r] if (~res_r).any() else np.array([np.nan])
            top3_out = float(np.sort(out_res)[-min(3, len(out_res)) :].mean())
            max_out = float(np.max(out_res))
            max_in = float(np.max(in_res))
            excess_out = float(np.maximum(out_res - (-2.06), 0.0).sum()) if is_x0 else float(np.sum(np.maximum(out_res, 0.0)))
            return {
                "resid_max": max_out,
                "resid_top3": top3_out,
                "resid_excess": excess_out,
                "neg_margin": max_out - max_in,
            }

        sb_hyb = surgical_biomarkers(hyb_r, is_x0=True)
        sb_bb = surgical_biomarkers(bb_r, is_x0=True)
        sb_enc = surgical_biomarkers(enc_r, is_x0=True)
        sb_vep = surgical_biomarkers(vep_r, is_x0=True)

        vr_hyb_phys = simulate_virtual_resection(
            M.HybridEpileptorODE, fold["hybrid_state_dict"], w_real,
            fold["hyb_std"]["x0_refined"], res_r_t, pt=pt,
            is_hybrid=True, use_residual=False, use_adaptive_tau=False
        )
        vr_hyb_full = simulate_virtual_resection(
            M.HybridEpileptorODE, fold["hybrid_state_dict"], w_real,
            fold["hyb_std"]["x0_refined"], res_r_t, pt=pt,
            is_hybrid=True, use_residual=True, use_adaptive_tau=True
        )
        is_new_bb = (fold.get("bb_version") == "v2_centered")
        vr_bb = simulate_virtual_resection(
            M.PureBlackBoxGNN_ODE, fold["bb_state_dict"], w_real,
            fold["bb_std"]["x0_refined"], res_r_t, pt=pt,
            is_hybrid=False, use_residual=False, use_adaptive_tau=is_new_bb, legacy_bb=not is_new_bb
        )

        dist_p = dist_dir / f"fold_{sub}.pt"
        rand_p = rand_dir / f"fold_{sub}.pt"

        if dist_p.exists():
            fd = torch.load(dist_p, weights_only=False)
            d_std = safe_auc(soz_r, fd["hyb_std"]["x0_refined"].numpy())
            d_msk = safe_auc(soz_r, fd["hyb_masked"]["x0_refined"].numpy())
            d_roi = safe_auc(soz_r, fd["hyb_masked_roi"]["x0_refined"].numpy()) if mroi_valid else float("nan")
        else:
            d_std = d_msk = d_roi = float("nan")

        if rand_p.exists():
            fr = torch.load(rand_p, weights_only=False)
            r_std = safe_auc(soz_r, fr["hyb_std"]["x0_refined"].numpy())
            r_msk = safe_auc(soz_r, fr["hyb_masked"]["x0_refined"].numpy())
            r_roi = safe_auc(soz_r, fr["hyb_masked_roi"]["x0_refined"].numpy()) if mroi_valid else float("nan")
        else:
            r_std = r_msk = r_roi = float("nan")

        row = {
            "subject_id": sub,
            "implant": pt["implant"],
            "outcome": outcome,
            "engel": engel,
            "engel_fail_24": engel_fail_24,
            "engel_fail_34": engel_fail_34,
            "engel_1a_vs_34": engel_1a_vs_34,
            "target": target,
            "lobe_group": lobe_group,
            "gt_soz_frac_res": gt_soz_frac_res,
            "n_mroi_contacts": n_mroi_ch,
            "mroi_valid": mroi_valid,
            "hyb_wave_corr": hyb_corr,
            "bb_wave_corr": bb_corr,
            "vep_wave_corr": vep_corr,
            "EI_reg_auc": safe_auc(soz_r, ei_r), "EI_reg_ap": safe_ap(soz_r, ei_r),
            "EI_reg_p3": precision_at_k(soz_r, ei_r, 3), "EI_reg_p5": precision_at_k(soz_r, ei_r, 5),
            "VEP_reg_auc": safe_auc(soz_r, vep_r), "VEP_reg_ap": safe_ap(soz_r, vep_r),
            "VEP_reg_p3": precision_at_k(soz_r, vep_r, 3), "VEP_reg_p5": precision_at_k(soz_r, vep_r, 5),
            "Enc_reg_auc": safe_auc(soz_r, enc_r), "Enc_reg_ap": safe_ap(soz_r, enc_r),
            "Enc_reg_p3": precision_at_k(soz_r, enc_r, 3), "Enc_reg_p5": precision_at_k(soz_r, enc_r, 5),
            "BB_reg_auc": safe_auc(soz_r, bb_r), "BB_reg_ap": safe_ap(soz_r, bb_r),
            "BB_reg_p3": precision_at_k(soz_r, bb_r, 3), "BB_reg_p5": precision_at_k(soz_r, bb_r, 5),
            "Hyb_amort_auc": safe_auc(soz_r, hyb_amort_r),
            "Hyb_amort_ap": safe_ap(soz_r, hyb_amort_r),
            "Hyb_reg_auc": safe_auc(soz_r, hyb_r), "Hyb_reg_ap": safe_ap(soz_r, hyb_r),
            "Hyb_reg_p3": precision_at_k(soz_r, hyb_r, 3), "Hyb_reg_p5": precision_at_k(soz_r, hyb_r, 5),
            "EI_imp_auc": safe_auc(soz_r[samp_r], ei_r[samp_r]),
            "VEP_imp_auc": safe_auc(soz_r[samp_r], vep_r[samp_r]),
            "Enc_imp_auc": safe_auc(soz_r[samp_r], enc_r[samp_r]),
            "BB_imp_auc": safe_auc(soz_r[samp_r], bb_r[samp_r]),
            "Hyb_amort_imp_auc": safe_auc(soz_r[samp_r], hyb_amort_r[samp_r]),
            "Hyb_imp_auc": safe_auc(soz_r[samp_r], hyb_r[samp_r]),
            "EI_cnt_auc": safe_auc(soz_c[good], ei_c[good]), "EI_cnt_ap": safe_ap(soz_c[good], ei_c[good]),
            "VEP_cnt_auc": safe_auc(soz_c[good], vep_c[good]), "VEP_cnt_ap": safe_ap(soz_c[good], vep_c[good]),
            "Enc_cnt_auc": safe_auc(soz_c[good], enc_c[good]), "Enc_cnt_ap": safe_ap(soz_c[good], enc_c[good]),
            "BB_cnt_auc": safe_auc(soz_c[good], bb_c[good]), "BB_cnt_ap": safe_ap(soz_c[good], bb_c[good]),
            "Hyb_cnt_auc": safe_auc(soz_c[good], hyb_c[good]), "Hyb_cnt_ap": safe_ap(soz_c[good], hyb_c[good]),
            "EI_msk_auc": safe_auc(soz_r, ei_msk_r), "EI_msk_ap": safe_ap(soz_r, ei_msk_r),
            "VEP_msk_auc": safe_auc(soz_r, vep_msk_r), "VEP_msk_ap": safe_ap(soz_r, vep_msk_r),
            "Enc_msk_auc": safe_auc(soz_r, enc_msk_r), "Enc_msk_ap": safe_ap(soz_r, enc_msk_r),
            "BB_msk_auc": safe_auc(soz_r, bb_msk_r), "BB_msk_ap": safe_ap(soz_r, bb_msk_r),
            "Hyb_msk_amort_auc": safe_auc(soz_r, hyb_msk_amort_r),
            "Hyb_msk_auc": safe_auc(soz_r, hyb_msk_r), "Hyb_msk_ap": safe_ap(soz_r, hyb_msk_r),
            "EI_mroi_auc": safe_auc(soz_r, ei_roi_r) if mroi_valid else float("nan"),
            "EI_mroi_ap": safe_ap(soz_r, ei_roi_r) if mroi_valid else float("nan"),
            "VEP_mroi_auc": safe_auc(soz_r, vep_roi_r) if mroi_valid else float("nan"),
            "VEP_mroi_ap": safe_ap(soz_r, vep_roi_r) if mroi_valid else float("nan"),
            "Enc_mroi_auc": safe_auc(soz_r, enc_roi_r) if mroi_valid else float("nan"),
            "Enc_mroi_ap": safe_ap(soz_r, enc_roi_r) if mroi_valid else float("nan"),
            "BB_mroi_auc": safe_auc(soz_r, bb_roi_r) if mroi_valid else float("nan"),
            "BB_mroi_ap": safe_ap(soz_r, bb_roi_r) if mroi_valid else float("nan"),
            "Hyb_mroi_amort_auc": safe_auc(soz_r, hyb_roi_amort_r) if mroi_valid else float("nan"),
            "Hyb_mroi_auc": safe_auc(soz_r, hyb_roi_r) if mroi_valid else float("nan"),
            "Hyb_mroi_ap": safe_ap(soz_r, hyb_roi_r) if mroi_valid else float("nan"),
            "Hyb_dist_auc": d_std,
            "Hyb_dist_msk_auc": d_msk,
            "Hyb_dist_mroi_auc": d_roi,
            "Hyb_rand_auc": r_std,
            "Hyb_rand_msk_auc": r_msk,
            "Hyb_rand_mroi_auc": r_roi,
            "Hyb_resid_max": sb_hyb["resid_max"],
            "Hyb_resid_top3": sb_hyb["resid_top3"],
            "Hyb_resid_excess": sb_hyb["resid_excess"],
            "Hyb_neg_margin": sb_hyb["neg_margin"],
            "Hyb_vr_resid": vr_hyb_phys,
            "Hyb_vr_full_resid": vr_hyb_full,
            "Hyb_max_far_x0": hyb_max_far,
            "Hyb_n_above_far": hyb_n_above_far,
            "BB_resid_max": sb_bb["resid_max"],
            "BB_neg_margin": sb_bb["neg_margin"],
            "BB_vr_resid": vr_bb,
            "Enc_resid_max": sb_enc["resid_max"],
            "VEP_resid_max": sb_vep["resid_max"],
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No fold_*.pt files found in {fold_dir}")

    log(f"Evaluated folds: N={len(df)} | Valid Masked-ROI (>= {args.min_mroi_contacts} ch): {int(df['mroi_valid'].sum())}/{len(df)}")
    p_wave_bb = paired_wilcoxon_two_sided(df["hyb_wave_corr"].to_numpy(), df["bb_wave_corr"].to_numpy())
    p_wave_vep = paired_wilcoxon_two_sided(df["hyb_wave_corr"].to_numpy(), df["vep_wave_corr"].to_numpy())
    log(
        f"Waveform corr(y_hat, y_obs) | Hybrid={df['hyb_wave_corr'].mean():.3f} (med={df['hyb_wave_corr'].median():.3f}), "
        f"BlackBox={df['bb_wave_corr'].mean():.3f}, PureVEP={df['vep_wave_corr'].mean():.3f} "
        f"| p(Hyb vs BB)={p_wave_bb:.2e}, p(Hyb vs VEP)={p_wave_vep:.2e}"
    )

    p_ref_std = paired_wilcoxon_two_sided(df["Hyb_reg_auc"].to_numpy(), df["Hyb_amort_auc"].to_numpy())
    p_ref_msk = paired_wilcoxon_two_sided(df["Hyb_msk_auc"].to_numpy(), df["Hyb_msk_amort_auc"].to_numpy())
    p_ref_roi = paired_wilcoxon_two_sided(df["Hyb_mroi_auc"].to_numpy(), df["Hyb_mroi_amort_auc"].to_numpy())
    log(
        f"ODE Refine (Std N={len(df)})       | Amortized={df['Hyb_amort_auc'].mean():.3f} (Imp={df['Hyb_amort_imp_auc'].mean():.3f}) "
        f"-> Refined={df['Hyb_reg_auc'].mean():.3f} (Imp={df['Hyb_imp_auc'].mean():.3f}) | p_2sided={p_ref_std:.3e}"
    )
    log(
        f"ODE Refine (Masked-SOZ)     | Amortized={df['Hyb_msk_amort_auc'].mean():.3f} "
        f"-> Refined={df['Hyb_msk_auc'].mean():.3f} | p_2sided={p_ref_msk:.3e}"
    )
    log(
        f"ODE Refine (Masked-ROI 20mm)| Amortized={df['Hyb_mroi_amort_auc'].mean():.3f} "
        f"-> Refined={df['Hyb_mroi_auc'].mean():.3f} | p_2sided={p_ref_roi:.3e}"
    )

    def summarize_cohort(sub_df: pd.DataFrame, label: str) -> dict[str, Any]:
        log(f"\n--- {label} (N={len(sub_df)}) ---")
        res_dict: dict[str, Any] = {"N": len(sub_df)}
        models_reg = [
            ("EI", "EI_reg", "EI_imp_auc"),
            ("Pure VEP", "VEP_reg", "VEP_imp_auc"),
            ("EncoderOnly GNN", "Enc_reg", "Enc_imp_auc"),
            ("BlackBox ODE", "BB_reg", "BB_imp_auc"),
            ("Hybrid ODE (Ours)", "Hyb_reg", "Hyb_imp_auc"),
        ]
        log("  [Region SOZ Localization: Whole-Brain 82-ROI & Implanted-Only]")
        hyb_arr = sub_df["Hyb_reg_auc"].to_numpy()
        for mname, pref, imp_col in models_reg:
            auc_m, auc_s, auc_lo, auc_hi = bootstrap_ci(sub_df[f"{pref}_auc"].to_numpy())
            ap_m, ap_s, _, _ = bootstrap_ci(sub_df[f"{pref}_ap"].to_numpy())
            imp_m, _, _, _ = bootstrap_ci(sub_df[imp_col].to_numpy())
            p3 = sub_df[f"{pref}_p3"].mean()
            p5 = sub_df[f"{pref}_p5"].mean()
            pv = paired_wilcoxon_two_sided(hyb_arr, sub_df[f"{pref}_auc"].to_numpy()) if mname != "Hybrid ODE (Ours)" else np.nan
            p_str = f" | p_2sided={pv:.2e}" if not np.isnan(pv) else ""
            log(f"    {mname:18s}: AUROC={auc_m:.3f}+/-{auc_s:.3f} [{auc_lo:.3f},{auc_hi:.3f}] | ImpAUROC={imp_m:.3f} | AUPRC={ap_m:.3f} | P@3={p3:.3f} P@5={p5:.3f}{p_str}")
            res_dict[f"{pref}_auc"] = [auc_m, auc_s, auc_lo, auc_hi]
            res_dict[f"{pref}_ap"] = [ap_m, ap_s]
            res_dict[imp_col] = imp_m

        log("  [Contact SOZ Localization]")
        for mname, pref in [("EI", "EI_cnt"), ("Pure VEP", "VEP_cnt"), ("EncoderOnly GNN", "Enc_cnt"), ("BlackBox ODE", "BB_cnt"), ("Hybrid ODE (Ours)", "Hyb_cnt")]:
            auc_m, auc_s, auc_lo, auc_hi = bootstrap_ci(sub_df[f"{pref}_auc"].to_numpy())
            ap_m, ap_s, _, _ = bootstrap_ci(sub_df[f"{pref}_ap"].to_numpy())
            log(f"    {mname:18s}: AUROC={auc_m:.3f}+/-{auc_s:.3f} [{auc_lo:.3f},{auc_hi:.3f}] | AUPRC={ap_m:.3f}+/-{ap_s:.3f}")
        return res_dict

    tables: dict[str, Any] = {"full": summarize_cohort(df, "1A. FULL COHORT")}
    tables["seeg"] = summarize_cohort(df[df["implant"] == "SEEG"], "1B. SEEG COHORT")
    tables["ecog"] = summarize_cohort(df[df["implant"] == "ECOG"], "1C. ECoG COHORT")
    tables["engel1"] = summarize_cohort(df[df["outcome"] == "S"], "1D. ENGEL I COHORT")

    log("\n" + "=" * 88)
    log("2. SURGICAL OUTCOME PREDICTION (ENGEL I / 1A vs II-IV / III-IV)")
    log("=" * 88)
    log(
        f"Dataset ground-truth SOZ resected fraction: Engel_I={df[df['outcome']=='S']['gt_soz_frac_res'].mean():.3f} "
        f"vs Fail={df[df['outcome']=='F']['gt_soz_frac_res'].mean():.3f}"
    )
    for cname, sub_s, y_col in [
        ("Engel I vs II-IV", df, "engel_fail_24"),
        ("Engel I vs III-IV", df[df["engel_fail_34"].notna()], "engel_fail_34"),
        ("Engel 1A vs III-IV", df[df["engel_1a_vs_34"].notna()], "engel_1a_vs_34"),
    ]:
        y_out = sub_s[y_col].to_numpy(dtype=int)
        n0, n1 = int((y_out == 0).sum()), int((y_out == 1).sum())
        log(f"\n--- {cname} (Engel_I/1A n={n0} vs Fail n={n1}) ---")
        for mlabel, col in [
            ("Hybrid: Distant (>25mm) Nodes > -2.06", "Hyb_n_above_far"),
            ("Hybrid: Distant (>25mm) Max x0", "Hyb_max_far_x0"),
            ("Hybrid: Residual Excess (> -2.06)", "Hyb_resid_excess"),
            ("Hybrid: Residual Non-Resected Top3 x0", "Hyb_resid_top3"),
            ("Hybrid: VR Activity (Pure Epileptor)", "Hyb_vr_resid"),
            ("Hybrid: VR Activity (Full Hybrid ODE)", "Hyb_vr_full_resid"),
            ("BlackBox: VR Activity", "BB_vr_resid"),
            ("EncoderOnly: Residual Non-Resected Max", "Enc_resid_max"),
            ("Pure VEP: Residual Non-Resected Max", "VEP_resid_max"),
        ]:
            s_vals = sub_s[col].to_numpy()
            valid = ~np.isnan(s_vals)
            auc = safe_auc(y_out[valid], s_vals[valid])
            g0 = s_vals[valid & (y_out == 0)]
            g1 = s_vals[valid & (y_out == 1)]
            p_2s = safe_mwu(g1, g0)
            log(f"  {mlabel:40s}: AUROC={auc:.3f} | Engel_I={g0.mean():.3f} vs Fail={g1.mean():.3f} | p_2sided={p_2s:.4f}")

    log("\n" + "=" * 88)
    log("3A. STRESS TEST 1: MASKED-SOZ (ONLY SOZ CONTACTS ZEROED AT INFERENCE)")
    log("=" * 88)
    for lbl, sub_m in [("Engel I Cohort", df[df["outcome"] == "S"]), ("Full Cohort", df)]:
        log(f"\n--- {lbl} (N={len(sub_m)}) ---")
        hyb_m_arr = sub_m["Hyb_msk_auc"].to_numpy()
        for mname, std_col, msk_col, ap_col in [
            ("EI (remaining -> G^T)", "EI_reg_auc", "EI_msk_auc", "EI_msk_ap"),
            ("Pure VEP", "VEP_reg_auc", "VEP_msk_auc", "VEP_msk_ap"),
            ("EncoderOnly GNN", "Enc_reg_auc", "Enc_msk_auc", "Enc_msk_ap"),
            ("BlackBox ODE", "BB_reg_auc", "BB_msk_auc", "BB_msk_ap"),
            ("Hybrid ODE (Ours)", "Hyb_reg_auc", "Hyb_msk_auc", "Hyb_msk_ap"),
        ]:
            s_m, _, _, _ = bootstrap_ci(sub_m[std_col].to_numpy())
            m_m, m_s, m_lo, m_hi = bootstrap_ci(sub_m[msk_col].to_numpy())
            ap_m, _, _, _ = bootstrap_ci(sub_m[ap_col].to_numpy())
            pv = paired_wilcoxon_two_sided(hyb_m_arr, sub_m[msk_col].to_numpy()) if mname != "Hybrid ODE (Ours)" else np.nan
            p_str = f" | p={pv:.2e}" if not np.isnan(pv) else ""
            log(f"  {mname:22s}: Std={s_m:.3f} -> Masked={m_m:.3f}+/-{m_s:.3f} [{m_lo:.3f},{m_hi:.3f}] (Delta={m_m - s_m:+.3f}) | AUPRC={ap_m:.3f}{p_str}")

    log("\n" + "=" * 88)
    log("3B. STRESS TEST 2: MASKED-ROI (ALL SOZ-ROI & 20MM NEIGHBOR CONTACTS ZEROED)")
    log("=" * 88)
    df_roi = df[df["mroi_valid"]]
    for lbl, sub_m in [("Engel I Cohort", df_roi[df_roi["outcome"] == "S"]), ("Full Cohort", df_roi)]:
        log(f"\n--- {lbl} (N={len(sub_m)}) ---")
        hyb_m_arr = sub_m["Hyb_mroi_auc"].to_numpy()
        for mname, std_col, msk_col, ap_col in [
            ("EI (remaining -> G^T)", "EI_reg_auc", "EI_mroi_auc", "EI_mroi_ap"),
            ("Pure VEP", "VEP_reg_auc", "VEP_mroi_auc", "VEP_mroi_ap"),
            ("EncoderOnly GNN", "Enc_reg_auc", "Enc_mroi_auc", "Enc_mroi_ap"),
            ("BlackBox ODE", "BB_reg_auc", "BB_mroi_auc", "BB_mroi_ap"),
            ("Hybrid ODE (Ours)", "Hyb_reg_auc", "Hyb_mroi_auc", "Hyb_mroi_ap"),
        ]:
            s_m, _, _, _ = bootstrap_ci(sub_m[std_col].to_numpy())
            m_m, m_s, m_lo, m_hi = bootstrap_ci(sub_m[msk_col].to_numpy())
            ap_m, _, _, _ = bootstrap_ci(sub_m[ap_col].to_numpy())
            pv = paired_wilcoxon_two_sided(hyb_m_arr, sub_m[msk_col].to_numpy()) if mname != "Hybrid ODE (Ours)" else np.nan
            p_str = f" | p={pv:.2e}" if not np.isnan(pv) else ""
            log(f"  {mname:22s}: Std={s_m:.3f} -> MaskedROI={m_m:.3f}+/-{m_s:.3f} [{m_lo:.3f},{m_hi:.3f}] (Delta={m_m - s_m:+.3f}) | AUPRC={ap_m:.3f}{p_str}")

    log("\n" + "=" * 88)
    log("4. RETRAINED ABLATIONS: CONNECTOME W vs DISTANCE vs RANDOM & TEMPORAL vs EXTRATEMPORAL")
    log("=" * 88)
    log("\n--- 4A. Honestly Retrained Connectome Ablation ---")
    for lbl, col, ref_col in [
        ("Real HCP Connectome (Std)", "Hyb_reg_auc", None),
        ("Distance Matrix W_dist (Std)", "Hyb_dist_auc", "Hyb_reg_auc"),
        ("Random Graph W_rand (Std)", "Hyb_rand_auc", "Hyb_reg_auc"),
        ("Real HCP Connectome (Masked-SOZ)", "Hyb_msk_auc", None),
        ("Distance Matrix W_dist (Masked-SOZ)", "Hyb_dist_msk_auc", "Hyb_msk_auc"),
        ("Random Graph W_rand (Masked-SOZ)", "Hyb_rand_msk_auc", "Hyb_msk_auc"),
        ("Real HCP Connectome (Masked-ROI 20mm)", "Hyb_mroi_auc", None),
        ("Distance Matrix W_dist (Masked-ROI)", "Hyb_dist_mroi_auc", "Hyb_mroi_auc"),
        ("Random Graph W_rand (Masked-ROI)", "Hyb_rand_mroi_auc", "Hyb_mroi_auc"),
    ]:
        m, s, lo, hi = bootstrap_ci(df[col].to_numpy())
        p_str = ""
        if ref_col is not None:
            pv = paired_wilcoxon_two_sided(df[ref_col].to_numpy(), df[col].to_numpy())
            if not np.isnan(pv):
                p_str = f" | p_vs_real={pv:.3e}"
        log(f"  {lbl:40s}: AUROC={m:.3f}+/-{s:.3f} [{lo:.3f},{hi:.3f}]{p_str}")

    log("\n--- 4B. Temporal/MTL vs Extratemporal ---")
    for lobe in ["Temporal", "Extratemporal"]:
        sub_l = df[df["lobe_group"] == lobe]
        log(f"\n  [{lobe} (N={len(sub_l)})]")
        for mname, col, mcol, rcol, p3col in [
            ("EI", "EI_reg_auc", "EI_msk_auc", "EI_mroi_auc", "EI_reg_p3"),
            ("Pure VEP", "VEP_reg_auc", "VEP_msk_auc", "VEP_mroi_auc", "VEP_reg_p3"),
            ("EncoderOnly GNN", "Enc_reg_auc", "Enc_msk_auc", "Enc_mroi_auc", "Enc_reg_p3"),
            ("BlackBox ODE", "BB_reg_auc", "BB_msk_auc", "BB_mroi_auc", "BB_reg_p3"),
            ("Hybrid ODE (Ours)", "Hyb_reg_auc", "Hyb_msk_auc", "Hyb_mroi_auc", "Hyb_reg_p3"),
        ]:
            m, s, _, _ = bootstrap_ci(sub_l[col].to_numpy())
            mm, ms, _, _ = bootstrap_ci(sub_l[mcol].to_numpy())
            mr, mrs, _, _ = bootstrap_ci(sub_l[rcol].to_numpy())
            p3 = sub_l[p3col].mean()
            log(f"    {mname:18s}: Std={m:.3f}+/-{s:.3f} (P@3={p3:.3f}) | MaskedSOZ={mm:.3f} | MaskedROI={mr:.3f}")

    log("\n" + "=" * 88)
    log("5. TOP CASE STUDY CANDIDATES FOR STEP 7 FIGURES (ENGEL I vs ENGEL III-IV)")
    log("=" * 88)
    cols_show = ["subject_id", "implant", "engel", "target", "Hyb_reg_auc", "hyb_wave_corr", "Hyb_vr_resid", "Hyb_max_far_x0", "Hyb_n_above_far"]
    e1_best = df[(df["outcome"] == "S") & (df["hyb_wave_corr"] > 0.50)].sort_values(["Hyb_reg_auc", "Hyb_vr_resid", "hyb_wave_corr"], ascending=[False, True, False]).head(5)
    e34_best = df[(df["engel_fail_34"] == 1)].sort_values(["Hyb_reg_auc", "Hyb_vr_resid", "Hyb_n_above_far"], ascending=[False, False, False]).head(5)
    log("\n  [Top Engel I Candidates (clean resection + low VR + strong wave fit)]")
    log(e1_best[cols_show].to_string(index=False))
    log("\n  [Top Engel III-IV Candidates (non-resected focus + high VR)]")
    log(e34_best[cols_show].to_string(index=False))

    out_dir = Path("./outputs")
    df.to_csv(out_dir / "05_eval_per_patient_v4.csv", index=False)
    (out_dir / "05_eval_summary_v4.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "05_eval_tables_v4.json").write_text(json.dumps(tables, indent=2), encoding="utf-8")
    print(f"\n[SAVED] outputs/05_eval_summary_v4.txt, outputs/05_eval_per_patient_v4.csv, outputs/05_eval_tables_v4.json")


if __name__ == "__main__":
    main()