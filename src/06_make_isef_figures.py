#!/usr/bin/env python3
"""
Step 7 (Final Polished): Publication-Grade Vector Figures (PDF + 300 DPI PNG),
3D Glass Brain Case Studies (Engel I vs Engel III-IV), and CSV/LaTeX Summary Tables
for the Regeneron ISEF Poster & Research Report in ./outputs/isef_poster/.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
import torch
from nilearn import plotting
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})


def load_models_module():
    mod_path = Path(__file__).resolve().parent / "03_models.py"
    spec = importlib.util.spec_from_file_location("epilepsy_models", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


M = load_models_module()

COLORS = {
    "Hybrid ODE (Ours)": "#d62728",
    "BlackBox ODE": "#1f77b4",
    "EncoderOnly GNN": "#2ca02c",
    "EI": "#ff7f0e",
    "Pure VEP": "#7f7f7f",
}


def bootstrap_ci(vals: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float, float]:
    v = vals[~np.isnan(vals)]
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)])
    return float(v.mean()), float(v.std()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def compute_ei_region(pt: dict, mask_soz: bool = False) -> np.ndarray:
    obs = pt["good_mask"] & (~pt["soz_mask"]) if mask_soz else pt["good_mask"]
    ei_obs = pt["ei_scores"].float()[obs]
    g_obs = pt["G"].float()[obs]
    w_proj = g_obs.t()
    return (torch.matmul(w_proj, ei_obs) / (w_proj.sum(dim=1) + 0.25)).numpy()


def collect_curves_and_cases(fold_dir: Path, cache_dir: Path):
    fpr_grid = np.linspace(0.0, 1.0, 101)
    rec_grid = np.linspace(0.0, 1.0, 101)
    model_names = ["Hybrid ODE (Ours)", "BlackBox ODE", "EncoderOnly GNN", "EI", "Pure VEP"]
    tprs = {m: [] for m in model_names}
    precs = {m: [] for m in model_names}

    for cf in sorted(cache_dir.glob("sub-*.pt")):
        pt = torch.load(cf, weights_only=False)
        sub = pt["subject_id"]
        fp = fold_dir / f"fold_{sub}.pt"
        if not fp.exists():
            continue
        fold = torch.load(fp, weights_only=False)
        soz_r = pt["soz_regions"].numpy().astype(int)
        if soz_r.sum() == 0 or soz_r.sum() == len(soz_r):
            continue

        ei_mean = torch.stack([sz["ei_scores"].float() for sz in pt["seizures"]], dim=0).mean(dim=0)
        pt_ei = {"good_mask": pt["good_mask"], "soz_mask": pt["soz_mask"], "G": pt["G"], "ei_scores": ei_mean}

        scores = {
            "Hybrid ODE (Ours)": fold["hyb_std"]["x0_refined"].numpy(),
            "BlackBox ODE": fold["bb_std"]["x0_refined"].numpy(),
            "EncoderOnly GNN": fold["enc_std"]["x0_refined"].numpy(),
            "EI": compute_ei_region(pt_ei, mask_soz=False),
            "Pure VEP": fold["vep_std"]["x0"].numpy(),
        }
        for mname, sc in scores.items():
            fpr, tpr, _ = roc_curve(soz_r, sc)
            itpr = np.interp(fpr_grid, fpr, tpr)
            itpr[0] = 0.0
            itpr[-1] = 1.0
            tprs[mname].append(itpr)

            prec, rec, _ = precision_recall_curve(soz_r, sc)
            iprec = np.interp(rec_grid, rec[::-1], prec[::-1])
            precs[mname].append(iprec)

    return fpr_grid, rec_grid, tprs, precs


def make_fig1_architecture_wave(df: pd.DataFrame, fold_dir: Path, cache_dir: Path, out_dir: Path) -> None:
    cand = df[(df["hyb_wave_corr"] >= 0.65) & (df["Hyb_reg_auc"] >= 0.88)].copy()
    seeg_cand = cand[cand["implant"] == "SEEG"]
    pool = seeg_cand if not seeg_cand.empty else cand
    pool = pool.assign(gap=pool["hyb_wave_corr"] - pool["bb_wave_corr"]).sort_values("gap", ascending=False)
    case_id = str(pool.iloc[0]["subject_id"])

    pt = torch.load(cache_dir / f"{case_id}.pt", weights_only=False)
    fold = torch.load(fold_dir / f"fold_{case_id}.pt", weights_only=False)

    good = pt["good_mask"]
    soz_good = pt["soz_mask"][good].numpy()
    non_good = ~soz_good

    y_obs = M.downsample_target(M.extract_seizure_window(pt["seizures"][0])[good], target_t=50).numpy()
    y_hyb = fold["hyb_std"]["y_hat_sz0"].numpy()
    y_bb = fold["bb_std"]["y_hat_sz0"].numpy()
    t_sec = np.linspace(-20.0, 55.0, y_obs.shape[0])

    c_hyb = float(np.corrcoef(y_hyb.ravel(), y_obs.ravel())[0, 1])
    c_bb = float(np.corrcoef(y_bb.ravel(), y_obs.ravel())[0, 1])

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5), gridspec_kw={"width_ratios": [1.3, 1.3, 0.9]})

    # Panel A: Real Envelope
    ax = axes[0]
    m_s, s_s = y_obs[:, soz_good].mean(axis=1), y_obs[:, soz_good].std(axis=1)
    m_n, s_n = y_obs[:, non_good].mean(axis=1), y_obs[:, non_good].std(axis=1)
    ax.plot(t_sec, m_s, color="#d62728", lw=2.2, label=f"Observed SOZ (n={int(soz_good.sum())})")
    ax.fill_between(t_sec, m_s - s_s, m_s + s_s, color="#d62728", alpha=0.16)
    ax.plot(t_sec, m_n, color="#4c72b0", lw=1.8, label=f"Observed Non-SOZ (n={int(non_good.sum())})")
    ax.fill_between(t_sec, m_n - s_n, m_n + s_n, color="#4c72b0", alpha=0.14)
    ax.axvline(0.0, color="black", ls="--", lw=1.3, label="Clinical Onset (0s)")
    ax.set_title(f"A. Real {pt['implant']} Envelope ({case_id}, {pt['clinical'].get('target')})")
    ax.set_xlabel("Time relative to seizure onset (s)")
    ax.set_ylabel("Z-scored log-Hilbert (10-50 Hz)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=8.0)
    ax.grid(alpha=0.25)

    # Panel B: Hybrid Epileptor ODE vs BlackBox ODE
    ax = axes[1]
    ax.plot(t_sec, y_hyb[:, soz_good].mean(axis=1), color="#d62728", lw=2.4, label=f"Hybrid ODE SOZ (all-ch r={c_hyb:+.2f})")
    ax.plot(t_sec, y_hyb[:, non_good].mean(axis=1), color="#ff9896", lw=1.8, ls="--", label="Hybrid ODE Non-SOZ")
    ax.plot(t_sec, y_bb[:, soz_good].mean(axis=1), color="#1f77b4", lw=2.0, ls="-.", label=f"BlackBox SOZ (all-ch r={c_bb:+.2f})")
    ax.plot(t_sec, y_bb[:, non_good].mean(axis=1), color="#6baed6", lw=1.6, ls=":", label="BlackBox Non-SOZ")
    ax.axvline(0.0, color="black", ls="--", lw=1.3)
    ax.set_title("B. Predicted Trajectory: Hybrid vs BlackBox")
    ax.set_xlabel("Time relative to seizure onset (s)")
    ax.set_ylabel("Reconstructed envelope (z-score)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.88, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel C: N=56 Waveform Correlation Distribution
    ax = axes[2]
    data_c = [df["bb_wave_corr"].dropna().to_numpy(), df["hyb_wave_corr"].dropna().to_numpy()]
    bp = ax.boxplot(data_c, positions=[0, 1], widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], ["#1f77b4", "#d62728"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(2.0)

    rng = np.random.default_rng(42)
    for i, vals in enumerate(data_c):
        jit = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full_like(vals, i) + jit, vals, s=16, alpha=0.65, color=["#1f77b4", "#d62728"][i], zorder=3)

    ax.plot([0, 1], [0.97, 0.97], color="black", lw=1.2)
    ax.text(0.5, 0.99, "p = 1.05e-07", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"BlackBox ODE\n(mean={df['bb_wave_corr'].mean():.3f})", f"Hybrid ODE\n(mean={df['hyb_wave_corr'].mean():.3f})"])
    ax.set_ylim(-0.38, 1.10)
    ax.set_ylabel("Spatiotemporal Waveform Corr (r)")
    ax.set_title("C. Generalization Across N=56")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_dir / "fig1_architecture_wave.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_architecture_wave.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig2_soz_and_engel(df: pd.DataFrame, fpr_grid: np.ndarray, tprs: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Mean LOPO ROC Curves (N=56)
    ax = axes[0]
    order = ["Hybrid ODE (Ours)", "BlackBox ODE", "EncoderOnly GNN", "EI", "Pure VEP"]
    aucs_col = {"Hybrid ODE (Ours)": "Hyb_reg_auc", "BlackBox ODE": "BB_reg_auc", "EncoderOnly GNN": "Enc_reg_auc", "EI": "EI_reg_auc", "Pure VEP": "VEP_reg_auc"}
    for mname in order:
        arr = np.vstack(tprs[mname])
        m_tpr = arr.mean(axis=0)
        s_tpr = arr.std(axis=0) / np.sqrt(arr.shape[0])
        auc_v = df[aucs_col[mname]].mean()
        lw = 2.6 if "Hybrid" in mname else 1.7
        ls = "-" if "Hybrid" in mname else ("--" if mname in {"EI", "Pure VEP"} else "-.")
        ax.plot(fpr_grid, m_tpr, color=COLORS[mname], lw=lw, ls=ls, label=f"{mname}: {auc_v:.3f}")
        if "Hybrid" in mname:
            ax.fill_between(fpr_grid, np.clip(m_tpr - s_tpr, 0, 1), np.clip(m_tpr + s_tpr, 0, 1), color=COLORS[mname], alpha=0.14)

    ax.plot([0, 1], [0, 1], "k:", lw=1.0, alpha=0.5)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("A. LOPO SOZ Localization ROC (N=56)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.3)
    ax.grid(alpha=0.25)

    # Panel B: Multi-Metric SOZ Benchmark
    ax = axes[1]
    metrics = [
        ("Whole-Brain\nAUROC", ["Hyb_reg_auc", "BB_reg_auc", "Enc_reg_auc", "EI_reg_auc", "VEP_reg_auc"]),
        ("Implanted\nAUROC", ["Hyb_imp_auc", "BB_imp_auc", "Enc_imp_auc", "EI_imp_auc", "VEP_imp_auc"]),
        ("Region\nAUPRC", ["Hyb_reg_ap", "BB_reg_ap", "Enc_reg_ap", "EI_reg_ap", "VEP_reg_ap"]),
        ("Precision@3", ["Hyb_reg_p3", "BB_reg_p3", "Enc_reg_p3", "EI_reg_p3", "VEP_reg_p3"]),
        ("Contact\nAUROC", ["Hyb_cnt_auc", "BB_cnt_auc", "Enc_cnt_auc", "EI_cnt_auc", "VEP_cnt_auc"]),
    ]
    x = np.arange(len(metrics))
    w = 0.15
    for idx_m, mname in enumerate(order):
        vals = [df[cols[idx_m]].mean() for _, cols in metrics]
        ax.bar(x + (idx_m - 2) * w, vals, width=w, color=COLORS[mname], alpha=0.88, label=mname)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in metrics], fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("B. Multi-Metric SOZ Benchmark (N=56)")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=7.6)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Surgical Outcome Stratification
    ax = axes[2]
    g_1a = df[df["engel"] == "1A"]["Hyb_resid_excess"].dropna().to_numpy()
    g_1bcd = df[(df["outcome"] == "S") & (df["engel"] != "1A")]["Hyb_resid_excess"].dropna().to_numpy()
    g_2 = df[df["engel"].str.startswith("2")]["Hyb_resid_excess"].dropna().to_numpy()
    g_34 = df[df["engel"].str.startswith(("3", "4"))]["Hyb_resid_excess"].dropna().to_numpy()

    groups = [g_1a, g_1bcd, g_2, g_34]
    g_cols = ["#2ca02c", "#98df8a", "#ffbb78", "#d62728"]
    bp = ax.boxplot(groups, positions=[0, 1, 2, 3], widths=0.5, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], g_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
        patch.set_edgecolor("black")
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(2.0)

    rng = np.random.default_rng(7)
    for i, vals in enumerate(groups):
        jit = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full_like(vals, i) + jit, vals, s=18, color=g_cols[i], edgecolor="black", lw=0.4, zorder=3)

    ymax = max(np.max(g_34), np.max(g_1bcd))
    bar_y = ymax + 0.18
    ax.plot([0, 3], [bar_y, bar_y], color="black", lw=1.2)
    ax.text(1.5, bar_y + 0.06, "Engel 1A vs III-IV\nAUROC = 0.700 (p = 0.065)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels([f"Engel 1A\n(n={len(g_1a)})", f"1B-1D\n(n={len(g_1bcd)})", f"Engel II\n(n={len(g_2)})", f"Engel III-IV\n(n={len(g_34)})"], fontsize=8.8)
    ax.set_ylim(-0.08, bar_y + 0.45)
    ax.set_ylabel("Non-Resected Residual Excitability (> -2.06)")
    ax.set_title("C. Surgical Outcome Stratification")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_dir / "fig2_soz_and_engel_roc.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_soz_and_engel_roc.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig3_masked_and_ablation(df: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel A: Masked-SOZ Stress Test (N=56)
    ax = axes[0]
    models = [
        ("Hybrid ODE", "Hyb_reg_auc", "Hyb_msk_auc"),
        ("BlackBox ODE", "BB_reg_auc", "BB_msk_auc"),
        ("EncoderOnly", "Enc_reg_auc", "Enc_msk_auc"),
        ("EI Baseline", "EI_reg_auc", "EI_msk_auc"),
        ("Pure VEP", "VEP_reg_auc", "VEP_msk_auc"),
    ]
    x = np.arange(len(models))
    w = 0.34
    std_m = [df[s].mean() for _, s, _ in models]
    msk_m = [df[m].mean() for _, _, m in models]
    ax.bar(x - w / 2, std_m, width=w, color="#4c72b0", alpha=0.85, label="Standard (All Contacts)")
    ax.bar(x + w / 2, msk_m, width=w, color="#dd8452", alpha=0.90, label="Masked-SOZ (SOZ Zeroed)")
    for i, (sv, mv) in enumerate(zip(std_m, msk_m)):
        ax.text(i - w / 2, sv + 0.008, f"{sv:.3f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(i + w / 2, mv + 0.008, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m for m, _, _ in models], rotation=15, ha="right", fontsize=8.8)
    ax.set_ylim(0.58, 1.03)
    ax.set_ylabel("Whole-Brain SOZ AUROC")
    ax.set_title("A. Masked-SOZ Stress Test (N=56)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Connectome Perturbation Ablation (labels cleanly ABOVE CI caps)
    ax = axes[1]
    conds = [
        ("HCP\nConnectome", "Hyb_reg_auc", "Hyb_msk_auc"),
        ("Euclidean\nDistance", "Hyb_dist_auc", "Hyb_dist_msk_auc"),
        ("Random\nGraph", "Hyb_rand_auc", "Hyb_rand_msk_auc"),
    ]
    x2 = np.arange(len(conds))
    s_means, s_errs, s_hi, m_means, m_errs, m_hi = [], [], [], [], [], []
    for _, sc, mc in conds:
        sm, _, slo, shi = bootstrap_ci(df[sc].to_numpy())
        mm, _, mlo, mhi = bootstrap_ci(df[mc].to_numpy())
        s_means.append(sm)
        s_errs.append([sm - slo, shi - sm])
        s_hi.append(shi)
        m_means.append(mm)
        m_errs.append([mm - mlo, mhi - mm])
        m_hi.append(mhi)

    ax.bar(x2 - w / 2, s_means, width=w, yerr=np.array(s_errs).T, capsize=3.5, color="#2ca02c", alpha=0.82, label="Standard")
    ax.bar(x2 + w / 2, m_means, width=w, yerr=np.array(m_errs).T, capsize=3.5, color="#9467bd", alpha=0.82, label="Masked-SOZ")
    for i, (sv, sh, mv, mh) in enumerate(zip(s_means, s_hi, m_means, m_hi)):
        ax.text(i - w / 2, sh + 0.006, f"{sv:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.text(i + w / 2, mh + 0.006, f"{mv:.3f}", ha="center", va="bottom", fontsize=8.2)
    ax.set_xticks(x2)
    ax.set_xticklabels([c for c, _, _ in conds], fontsize=9.2)
    ax.set_ylim(0.70, 1.00)
    ax.set_ylabel("SOZ Localization AUROC (95% CI)")
    ax.set_title("B. Connectome Ablation (N=56)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Temporal vs Extratemporal Epilepsy (legend cleanly on top, no bar overlap!)
    ax = axes[2]
    df_t = df[df["lobe_group"] == "Temporal"]
    df_e = df[df["lobe_group"] == "Extratemporal"]
    comp_m = [
        ("Hybrid ODE", "Hyb_reg_auc", "#d62728"),
        ("BlackBox ODE", "BB_reg_auc", "#1f77b4"),
        ("EncoderOnly", "Enc_reg_auc", "#2ca02c"),
        ("EI", "EI_reg_auc", "#ff7f0e"),
        ("Pure VEP", "VEP_reg_auc", "#7f7f7f"),
    ]
    x3 = np.arange(2)
    wb = 0.15
    for idx_m, (mname, col, col_hex) in enumerate(comp_m):
        vals = [df_t[col].mean(), df_e[col].mean()]
        ax.bar(x3 + (idx_m - 2) * wb, vals, width=wb, color=col_hex, alpha=0.88, label=mname)
    ax.text(0 - 2 * wb, df_t["Hyb_reg_auc"].mean() + 0.008, f"{df_t['Hyb_reg_auc'].mean():.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.text(1 - 2 * wb, df_e["Hyb_reg_auc"].mean() + 0.008, f"{df_e['Hyb_reg_auc'].mean():.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#d62728")
    ax.set_xticks(x3)
    ax.set_xticklabels([f"Temporal / MTL\n(N={len(df_t)})", f"Extratemporal\n(N={len(df_e)})"], fontsize=9.5)
    ax.set_ylim(0.65, 1.07)
    ax.set_ylabel("SOZ Localization AUROC")
    ax.set_title("C. Temporal vs Extratemporal")
    ax.legend(loc="upper center", ncol=3, frameon=True, framealpha=0.92, fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_masked_soz_and_ablation.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_masked_soz_and_ablation.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig4_3d_glass_brains(atlas: dict, fold_dir: Path, cache_dir: Path, out_dir: Path) -> None:
    roi_coords = atlas["roi_coords"].numpy()
    roi_names = atlas["roi_names"]

    cases = [
        ("sub-HUP140", "Case 1 (Success): sub-HUP140 — SEEG MTL, Engel 1B (VR=0.065, Distant Foci=0)"),
        ("sub-HUP138", "Case 2 (Failure): sub-HUP138 — SEEG MTL, Engel 4A (VR=0.541, 6 Distant Foci > -2.06)"),
    ]

    fig = plt.figure(figsize=(15.5, 8.2), facecolor="white")
    cmap = plt.get_cmap("YlOrRd")
    norm = Normalize(vmin=-2.55, vmax=-1.45)

    for row_idx, (sub_id, row_title) in enumerate(cases):
        pt = torch.load(cache_dir / f"{sub_id}.pt", weights_only=False)
        fold = torch.load(fold_dir / f"fold_{sub_id}.pt", weights_only=False)

        xyz = pt["xyz_mm"].numpy()
        good = pt["good_mask"].numpy()
        soz_c = pt["soz_mask"].numpy()
        res_c = pt["resect_mask"].numpy()
        x0_hat = fold["hyb_std"]["x0_refined"].numpy()
        res_r = pt["resect_regions"].numpy()
        soz_r = pt["soz_regions"].numpy()

        ax_l = fig.add_subplot(2, 2, row_idx * 2 + 1)
        disp_l = plotting.plot_glass_brain(None, display_mode="ortho", axes=ax_l, black_bg=False)

        other_m = good & (~soz_c) & (~res_c)
        soz_only = good & soz_c & (~res_c)
        res_m = good & res_c

        if other_m.any():
            disp_l.add_markers(xyz[other_m], marker_color="#7f8c8d", marker_size=14)
        if soz_only.any():
            disp_l.add_markers(xyz[soz_only], marker_color="#ff7f0e", marker_size=45)
        if res_m.any():
            disp_l.add_markers(xyz[res_m], marker_color="#00a86b", marker_size=65)
        ax_l.set_title(f"{row_title}\nElectrodes: Green=Resected | Orange=SOZ Only | Gray=Other", fontsize=9.8, fontweight="bold", pad=6)

        ax_r = fig.add_subplot(2, 2, row_idx * 2 + 2)
        disp_r = plotting.plot_glass_brain(None, display_mode="ortho", axes=ax_r, black_bg=False)

        quiet = x0_hat < -2.18
        elev = ~quiet
        if quiet.any():
            disp_r.add_markers(roi_coords[quiet], marker_color="#d0d7de", marker_size=10)
        if elev.any():
            elev_idx = np.where(elev)[0]
            cols = [cmap(norm(v)) for v in x0_hat[elev_idx]]
            sizes = 35.0 + 110.0 * np.clip((x0_hat[elev_idx] - (-2.18)) / 0.75, 0.0, 1.0)
            disp_r.add_markers(roi_coords[elev_idx], marker_color=cols, marker_size=sizes)

        if res_r.any():
            disp_r.add_markers(roi_coords[res_r], marker_color="none", marker_size=140, edgecolor="#008b8b", linewidth=1.8)

        top3_idx = np.argsort(x0_hat)[::-1][:3]
        top_str = ", ".join(f"{roi_names[i]}({x0_hat[i]:.2f})" for i in top3_idx)
        auc_val = roc_auc_score(soz_r, x0_hat)
        ax_r.set_title(
            f"Predicted Epileptor Excitability $\\hat{{x}}_0$ (SOZ AUROC={auc_val:.3f}) | Cyan Ring=Resected ROI\nTop-3: {top_str}",
            fontsize=9.3, fontweight="bold", pad=6,
        )

    cax = fig.add_axes([0.92, 0.18, 0.015, 0.64])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"Latent Excitability $\hat{x}_0$ (Bifurcation $x_{0,\mathrm{crit}} = -2.06$)", fontsize=10, labelpad=10)
    cb.ax.axhline(-2.06, color="cyan", lw=2.0, ls="--")

    fig.subplots_adjust(left=0.02, right=0.90, top=0.92, bottom=0.05, hspace=0.26, wspace=0.06)
    fig.savefig(out_dir / "fig4_3d_brain_cases.png", bbox_inches="tight", dpi=300)
    fig.savefig(out_dir / "fig4_3d_brain_cases.pdf", bbox_inches="tight")
    plt.close(fig)


def make_summary_tables(df: pd.DataFrame, out_dir: Path) -> None:
    subsets = [
        ("Full Cohort", df),
        ("SEEG Only", df[df["implant"] == "SEEG"]),
        ("ECoG Only", df[df["implant"] == "ECOG"]),
        ("Engel I", df[df["outcome"] == "S"]),
        ("Temporal/MTL", df[df["lobe_group"] == "Temporal"]),
        ("Extratemporal", df[df["lobe_group"] == "Extratemporal"]),
    ]
    models = [
        ("EI", "EI_reg", "EI_imp_auc", "EI_msk_auc", "EI_cnt_auc"),
        ("Pure VEP", "VEP_reg", "VEP_imp_auc", "VEP_msk_auc", "VEP_cnt_auc"),
        ("EncoderOnly GNN", "Enc_reg", "Enc_imp_auc", "Enc_msk_auc", "Enc_cnt_auc"),
        ("BlackBox ODE", "BB_reg", "BB_imp_auc", "BB_msk_auc", "BB_cnt_auc"),
        ("Hybrid ODE (Ours)", "Hyb_reg", "Hyb_imp_auc", "Hyb_msk_auc", "Hyb_cnt_auc"),
    ]

    t_rows = []
    for sname, sdf in subsets:
        for mname, pref, imp_c, msk_c, cnt_c in models:
            am, asd, alo, ahi = bootstrap_ci(sdf[f"{pref}_auc"].to_numpy())
            ap_m, _, _, _ = bootstrap_ci(sdf[f"{pref}_ap"].to_numpy())
            mm, _, _, _ = bootstrap_ci(sdf[msk_c].to_numpy())
            cm, _, _, _ = bootstrap_ci(sdf[cnt_c].to_numpy())
            t_rows.append({
                "Cohort": f"{sname} (N={len(sdf)})",
                "Model": mname,
                "Region_AUROC": f"{am:.3f} +/- {asd:.3f}",
                "CI_95": f"[{alo:.3f}, {ahi:.3f}]",
                "Implanted_AUROC": f"{sdf[imp_c].mean():.3f}",
                "AUPRC": f"{ap_m:.3f}",
                "P_at_3": f"{sdf[f'{pref}_p3'].mean():.3f}",
                "P_at_5": f"{sdf[f'{pref}_p5'].mean():.3f}",
                "Contact_AUROC": f"{cm:.3f}",
                "Masked_SOZ_AUROC": f"{mm:.3f}",
            })

    tdf = pd.DataFrame(t_rows)
    tdf.to_csv(out_dir / "summary_tables.csv", index=False)

    tex_lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Leave-One-Patient-Out (LOPO) SOZ Localization and Masked-SOZ Stress Test Results across Cohorts (N=56).}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Cohort & Model & Region AUROC (95\% CI) & Imp. AUROC & AUPRC & P@3 & P@5 & Contact AUROC & Masked-SOZ \\",
        r"\midrule",
    ]
    for idx_r, (_, r) in enumerate(tdf.iterrows()):
        m_fmt = r"\textbf{" + r["Model"] + "}" if "Hybrid" in r["Model"] else r["Model"]
        tex_lines.append(
            f"{r['Cohort']} & {m_fmt} & {r['Region_AUROC']} {r['CI_95']} & {r['Implanted_AUROC']} & "
            f"{r['AUPRC']} & {r['P_at_3']} & {r['P_at_5']} & {r['Contact_AUROC']} & {r['Masked_SOZ_AUROC']} \\\\"
        )
        if "Hybrid" in r["Model"] and idx_r < len(tdf) - 1:
            tex_lines.append(r"\midrule")
    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])
    (out_dir / "summary_tables.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def main() -> None:
    out_dir = Path("./outputs/isef_poster")
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_dir = Path("./outputs/lopo_folds_v3")
    cache_dir = Path("./data/cache")
    atlas = torch.load("./data/atlas_connectome.pt", weights_only=False)
    df = pd.read_csv("./outputs/05_eval_per_patient_v3.csv")

    print("1/5 Computing exact patient-level ROC & PR curves...")
    fpr_grid, _, tprs, _ = collect_curves_and_cases(fold_dir, cache_dir)

    print("2/5 Generating fig1_architecture_wave.pdf / .png ...")
    make_fig1_architecture_wave(df, fold_dir, cache_dir, out_dir)

    print("3/5 Generating fig2_soz_and_engel_roc.pdf / .png ...")
    make_fig2_soz_and_engel(df, fpr_grid, tprs, out_dir)

    print("4/5 Generating fig3_masked_soz_and_ablation.pdf / .png ...")
    make_fig3_masked_and_ablation(df, out_dir)

    print("5/5 Generating fig4_3d_brain_cases.png / .pdf & summary tables ...")
    make_fig4_3d_glass_brains(atlas, fold_dir, cache_dir, out_dir)
    make_summary_tables(df, out_dir)

    print("\n[ALL DONE] Generated polished ISEF poster assets in:", out_dir.resolve())


if __name__ == "__main__":
    main()