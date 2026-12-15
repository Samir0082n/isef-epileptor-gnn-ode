#!/usr/bin/env python3
"""
Phase 3B (v6 - Calibrated Precision@K & Sparse Focal Bifurcation):
  - Full normative connectome W (top_k=0 by default, preserves long-range tracts!)
  - All-82-ROI calibrated BCE (pos_weight=1.5) + Hard-Negative Top-8 Ranking Loss
  - Strict non-SOZ suppression below -2.15 for clean Virtual Resection (Engel I vs III-IV)
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def load_models_module():
    mod_path = Path(__file__).resolve().parent / "03_models.py"
    spec = importlib.util.spec_from_file_location("epilepsy_models", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


M = load_models_module()
X0_CRIT = M.X0_CRIT


def get_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024.0 ** 2)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_cached_cohort(cache_dir: Path) -> list[dict[str, Any]]:
    patients = []
    for p in sorted(cache_dir.glob("sub-*.pt")):
        d = torch.load(p, weights_only=False)
        sz_wins = [M.extract_seizure_window(sz, target_len=150) for sz in d["seizures"]]
        ei_mean = torch.stack([sz["ei_scores"].float() for sz in d["seizures"]], dim=0).mean(dim=0)
        patients.append(
            {
                "subject_id": d["subject_id"],
                "implant": d["implant"],
                "clinical": d["clinical"],
                "xyz_mm": d["xyz_mm"].float(),
                "G": d["G"].float(),
                "nearest_roi": d["nearest_roi"].long(),
                "good_mask": d["good_mask"].bool(),
                "soz_mask": d["soz_mask"].bool(),
                "resect_mask": d["resect_mask"].bool(),
                "sampled_regions": d["sampled_regions"].bool(),
                "soz_regions": d["soz_regions"].bool(),
                "resect_regions": d["resect_regions"].bool(),
                "sz_wins": sz_wins,
                "ei_scores": ei_mean,
            }
        )
    return patients


def sparsify_and_normalize(w_raw: torch.Tensor, top_k: int = 0) -> torch.Tensor:
    w = w_raw.clone()
    w.fill_diagonal_(0.0)
    if top_k > 0 and top_k < w.shape[0]:
        vals, idx = torch.topk(w, k=top_k, dim=1)
        mask = torch.zeros_like(w, dtype=torch.bool)
        mask.scatter_(1, idx, vals > 0)
        mask = mask | mask.t()
        w = w * mask.float()
    deg = w.sum(dim=1)
    d_inv = torch.where(deg > 0, 1.0 / torch.sqrt(deg + 1e-8), torch.zeros_like(deg))
    w_norm = (d_inv[:, None] * w) * d_inv[None, :]
    w_norm.fill_diagonal_(0.0)
    return w_norm


def build_connectome_variant(atlas: dict, mode: str, top_k: int = 0, seed: int = 42) -> torch.Tensor:
    w_log = atlas["W_log"].float().clone()
    if mode == "real":
        return sparsify_and_normalize(w_log, top_k=top_k)
    if mode == "distance":
        dist = atlas["dist_mm"].float()
        w_d = torch.exp(-dist / 25.0)
        return sparsify_and_normalize(w_d, top_k=top_k)
    if mode == "random":
        rng = np.random.default_rng(seed)
        w_sp = w_log.clone()
        w_sp.fill_diagonal_(0.0)
        if top_k > 0 and top_k < w_sp.shape[0]:
            vals, idx = torch.topk(w_sp, k=top_k, dim=1)
            mask = torch.zeros_like(w_sp, dtype=torch.bool)
            mask.scatter_(1, idx, vals > 0)
            mask = mask | mask.t()
            w_sp = w_sp * mask.float()
        w_np = w_sp.numpy()
        triu_idx = np.triu_indices(w_np.shape[0], k=1)
        edge_vals = w_np[triu_idx].copy()
        rng.shuffle(edge_vals)
        w_r = np.zeros_like(w_np)
        w_r[triu_idx] = edge_vals
        w_r = w_r + w_r.T
        deg = w_r.sum(axis=1)
        d_inv = np.where(deg > 0, 1.0 / np.sqrt(deg + 1e-8), 0.0)
        w_r = (d_inv[:, None] * w_r) * d_inv[None, :]
        np.fill_diagonal(w_r, 0.0)
        return torch.tensor(w_r, dtype=torch.float32)
    raise ValueError(f"Unknown connectome mode: {mode}")


def sample_spatial_obs_mask(pt: dict, rng: random.Random) -> torch.Tensor:
    good = pt["good_mask"].clone()
    r = rng.random()
    if r < 0.50:
        return good

    good_idx = torch.where(good)[0]
    if r < 0.85 and len(good_idx) >= 10:
        anchor = good_idx[rng.randrange(len(good_idx))]
        d = torch.norm(pt["xyz_mm"] - pt["xyz_mm"][anchor], dim=1)
        radius = rng.uniform(15.0, 30.0)
        obs = good & (d > radius)
        if int(obs.sum()) >= 6:
            return obs

    obs = good.clone()
    for idx in good_idx.tolist():
        if rng.random() < 0.25:
            obs[idx] = False
    return obs if int(obs.sum()) >= 6 else good


def compute_loss_batch(
    model: nn.Module,
    batch_pts: list[dict],
    sz_indices: list[int],
    rng: random.Random,
    has_ode: bool = True,
    w_recon: float = 0.50,
    w_soz: float = 1.5,
    w_rank: float = 1.6,
    w_prior: float = 0.20,
    w_bifurc: float = 0.55,
    w_res: float = 5e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    env_obs_list, g_obs_list, y_obs_list = [], [], []
    soz_reg_targets, sampled_masks, train_weights = [], [], []

    for pt, s_idx in zip(batch_pts, sz_indices):
        obs_mask = sample_spatial_obs_mask(pt, rng)
        env_obs = pt["sz_wins"][s_idx][obs_mask]
        g_obs = pt["G"][obs_mask]

        env_obs_list.append(env_obs)
        g_obs_list.append(g_obs)
        y_obs_list.append(M.downsample_target(env_obs, target_t=50))
        soz_reg_targets.append(pt["soz_regions"].float())
        sampled_masks.append(pt["sampled_regions"])
        train_weights.append(1.0 if pt["clinical"].get("outcome") == "S" else 0.4)

    x0_hat, u_logits, y_hats, _, _ = model(env_obs_list, g_obs_list)

    loss_recon = torch.tensor(0.0)
    if has_ode and y_hats:
        for yh, yo in zip(y_hats, y_obs_list):
            corr_l = M.spatiotemporal_corr_loss(yh, yo)
            mse_l = F.mse_loss(yh, yo)
            loss_recon = loss_recon + (0.75 * corr_l + 0.25 * mse_l)
        loss_recon = loss_recon / len(y_hats)

    y_soz = torch.stack(soz_reg_targets, dim=0)
    s_mask = torch.stack(sampled_masks, dim=0)
    bce_logits = u_logits + 0.31

    loss_soz = torch.tensor(0.0)
    loss_rank = torch.tensor(0.0)
    w_sum = 0.0
    for b in range(len(batch_pts)):
        m = s_mask[b]
        yb = y_soz[b]
        pos_mask = yb > 0.5
        neg_all = ~pos_mask
        neg_samp = m & neg_all
        wt = train_weights[b]
        if pos_mask.any() and neg_samp.any():
            # Supervise ALL 82 regions with calibrated pos_weight=1.5 so only genuine SOZ crosses -2.06
            reg_w = torch.where(m, torch.ones_like(yb), torch.full_like(yb, 0.35))
            reg_w = torch.where(pos_mask, torch.full_like(yb, 1.5), reg_w)
            bce_per = F.binary_cross_entropy_with_logits(bce_logits[b], yb, weight=reg_w, reduction="mean")

            u_pos = u_logits[b, pos_mask]
            u_neg_s = u_logits[b, neg_samp]
            u_neg_all = u_logits[b, neg_all]
            # Hard-negative top-8 ranking (directly boosts P@3, P@5, AUPRC!)
            k_hard = min(8, u_neg_all.numel())
            u_hard = torch.topk(u_neg_all, k=k_hard).values

            r_samp = F.softplus(u_neg_s[:, None] - u_pos[None, :] + 1.0).mean()
            r_hard = F.softplus(u_hard[:, None] - u_pos[None, :] + 1.2).mean()
            loss_soz = loss_soz + wt * bce_per
            loss_rank = loss_rank + wt * (0.5 * r_samp + 0.5 * r_hard)
            w_sum += wt

    if w_sum > 0:
        loss_soz = loss_soz / w_sum
        loss_rank = loss_rank / w_sum

    non_soz = 1.0 - y_soz
    loss_prior = ((x0_hat - (-2.38)).pow(2) * non_soz).mean()
    loss_non_excess = (F.relu(x0_hat - (-2.15)).pow(2) * non_soz).mean()
    loss_soz_sub = (F.relu((-1.88) - x0_hat).pow(2) * y_soz).sum() / (y_soz.sum() + 1e-6)
    loss_bifurc = loss_non_excess + 0.30 * loss_soz_sub
    loss_res = model.residual_l2_penalty() if hasattr(model, "residual_l2_penalty") else torch.tensor(0.0)

    total = (
        (w_recon * loss_recon if has_ode else 0.0)
        + w_soz * loss_soz
        + w_rank * loss_rank
        + w_prior * loss_prior
        + w_bifurc * loss_bifurc
        + w_res * loss_res
    )
    stats = {
        "total": float(total.item()),
        "recon": float(loss_recon.item()),
        "soz": float(loss_soz.item()),
        "rank": float(loss_rank.item()),
    }
    return total, stats


def infer_patient(
    model: nn.Module,
    pt: dict,
    mask_soz: bool = False,
    n_refine: int = 6,
    has_ode: bool = True,
) -> dict[str, Any]:
    obs_mask = pt["good_mask"].clone()
    if mask_soz:
        obs_mask = obs_mask & (~pt["soz_mask"])

    g_obs = pt["G"][obs_mask]
    env_obs_list = [w[obs_mask] for w in pt["sz_wins"]]

    if not has_ode:
        model.eval()
        with torch.no_grad():
            x0_all, _, _, _, _ = model(env_obs_list, [g_obs] * len(env_obs_list))
            x0_mean = x0_all.mean(dim=0).cpu()
        return {
            "x0_amortized": x0_mean,
            "x0_refined": x0_mean,
            "contact_scores": torch.matmul(pt["G"], x0_mean),
            "y_hat_sz0": torch.empty(0),
            "n_obs_contacts": int(obs_mask.sum()),
        }

    x0_ref, x0_amort, y_hat_ref0, y_hat_amort0 = M.refine_x0_ode(
        model, env_obs_list, g_obs, n_steps=n_refine, lr=0.03
    )
    return {
        "x0_amortized": x0_amort,
        "x0_refined": x0_ref,
        "contact_scores": torch.matmul(pt["G"], x0_ref),
        "y_hat_sz0": y_hat_ref0,
        "y_hat_amort_sz0": y_hat_amort0,
        "n_obs_contacts": int(obs_mask.sum()),
    }


def train_one_model(
    model_cls,
    model_kwargs: dict,
    train_pts: list[dict],
    epochs: int,
    batch_size: int,
    lr: float,
    rng: random.Random,
    has_ode: bool = True,
) -> tuple[nn.Module, dict[str, float]]:
    model = model_cls(**model_kwargs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.1)

    last_stats = {}
    for _ in range(epochs):
        model.train()
        order = list(range(len(train_pts)))
        rng.shuffle(order)

        ep_stats = {"total": 0.0, "recon": 0.0, "soz": 0.0, "rank": 0.0}
        n_batches = 0
        for i0 in range(0, len(order), batch_size):
            b_idx = order[i0 : i0 + batch_size]
            batch_pts = [train_pts[i] for i in b_idx]
            sz_indices = [rng.randrange(len(pt["sz_wins"])) for pt in batch_pts]

            opt.zero_grad()
            loss, stats = compute_loss_batch(model, batch_pts, sz_indices, rng, has_ode=has_ode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            for k in ep_stats:
                ep_stats[k] += stats[k]
            n_batches += 1

        scheduler.step()
        last_stats = {k: v / max(1, n_batches) for k, v in ep_stats.items()}
    return model, last_stats


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def main() -> None:
    parser = argparse.ArgumentParser(description="v6 Calibrated LOPO Training.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=28)
    parser.add_argument("--lr", type=float, default=6.0e-3)
    parser.add_argument("--n-refine", type=int, default=6)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--connectome-mode", choices=["real", "distance", "random"], default="real")
    parser.add_argument("--hybrid-only", action="store_true")
    parser.add_argument("--out-dir", type=str, default="./outputs/lopo_folds_v3")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    atlas = torch.load("./data/atlas_connectome.pt", weights_only=False)
    w_norm = build_connectome_variant(atlas, args.connectome_mode, top_k=args.top_k, seed=args.seed)
    patients = load_cached_cohort(Path("./data/cache"))
    print(f"Loaded {len(patients)} patients | Connectome={args.connectome_mode} (top_k={args.top_k}) | threads={args.threads} | Start RSS={get_rss_mb():.0f} MB")

    out_dir = Path(args.out_dir) if args.connectome_mode == "real" else Path(f"{args.out_dir}_{args.connectome_mode}")
    out_dir.mkdir(parents=True, exist_ok=True)

    fold_indices = list(range(len(patients)))
    if args.subjects:
        fold_indices = [i for i, p in enumerate(patients) if p["subject_id"] in args.subjects]
    if args.max_folds is not None:
        fold_indices = fold_indices[: args.max_folds]

    for k_idx, test_i in enumerate(fold_indices):
        test_pt = patients[test_i]
        sub_id = test_pt["subject_id"]
        fold_path = out_dir / f"fold_{sub_id}.pt"

        if fold_path.exists() and not args.overwrite:
            print(f"[{k_idx+1}/{len(fold_indices)}] [SKIP] {sub_id} already saved.")
            continue

        t0 = time.perf_counter()
        rng = random.Random(args.seed + test_i)
        train_pts = [p for j, p in enumerate(patients) if j != test_i]

        hybrid_model, hyb_loss = train_one_model(
            M.HybridEpileptorODE,
            {"w_norm": w_norm, "use_residual": True, "res_scale": 0.18},
            train_pts, args.epochs, args.batch_size, args.lr, rng, has_ode=True,
        )
        hyb_std = infer_patient(hybrid_model, test_pt, mask_soz=False, n_refine=args.n_refine, has_ode=True)
        hyb_msk = infer_patient(hybrid_model, test_pt, mask_soz=True, n_refine=args.n_refine, has_ode=True)

        fold_payload: dict[str, Any] = {
            "subject_id": sub_id,
            "implant": test_pt["implant"],
            "clinical": test_pt["clinical"],
            "connectome_mode": args.connectome_mode,
            "top_k": args.top_k,
            "hyb_train_loss": hyb_loss,
            "hyb_std": hyb_std,
            "hyb_masked": hyb_msk,
            "hybrid_state_dict": {k: v.cpu() for k, v in hybrid_model.state_dict().items()},
        }

        soz_r = test_pt["soz_regions"].numpy()
        samp_r = test_pt["sampled_regions"].numpy()
        y_obs_sz0 = M.downsample_target(test_pt["sz_wins"][0][test_pt["good_mask"]], target_t=50).numpy()
        auc_hyb_amort = safe_auc(soz_r, hyb_std["x0_amortized"].numpy())
        auc_hyb_r = safe_auc(soz_r, hyb_std["x0_refined"].numpy())
        auc_hyb_samp = safe_auc(soz_r[samp_r], hyb_std["x0_refined"].numpy()[samp_r])
        auc_hyb_msk_r = safe_auc(soz_r, hyb_msk["x0_refined"].numpy())
        corr_hyb = safe_corr(hyb_std["y_hat_sz0"].numpy(), y_obs_sz0)

        msg = (
            f"[{k_idx+1:2d}/{len(fold_indices)}] {sub_id} ({test_pt['clinical'].get('target')}, out={test_pt['clinical'].get('outcome')}) | "
            f"Hyb[am={auc_hyb_amort:.3f}->ref={auc_hyb_r:.3f}, imp={auc_hyb_samp:.3f}, msk={auc_hyb_msk_r:.3f}, corr={corr_hyb:.2f}]"
        )

        if not args.hybrid_only:
            enc_model, enc_loss = train_one_model(
                M.EncoderOnlyGNN,
                {"w_norm": w_norm},
                train_pts, args.epochs, args.batch_size, args.lr, rng, has_ode=False,
            )
            enc_std = infer_patient(enc_model, test_pt, mask_soz=False, n_refine=0, has_ode=False)
            enc_msk = infer_patient(enc_model, test_pt, mask_soz=True, n_refine=0, has_ode=False)

            bb_model, bb_loss = train_one_model(
                M.PureBlackBoxGNN_ODE,
                {"w_norm": w_norm},
                train_pts, args.epochs, args.batch_size, args.lr, rng, has_ode=True,
            )
            bb_std = infer_patient(bb_model, test_pt, mask_soz=False, n_refine=args.n_refine, has_ode=True)
            bb_msk = infer_patient(bb_model, test_pt, mask_soz=True, n_refine=args.n_refine, has_ode=True)

            good = test_pt["good_mask"]
            obs_std_envs = [w[good] for w in test_pt["sz_wins"]]
            vep_x0_std, vep_y_std = M.fit_pure_vep_patient_multisz(obs_std_envs, test_pt["G"][good], w_norm, n_steps=12)
            vep_c_std = torch.matmul(test_pt["G"], vep_x0_std)

            obs_msk_mask = good & (~test_pt["soz_mask"])
            if int(obs_msk_mask.sum()) > 0:
                obs_msk_envs = [w[obs_msk_mask] for w in test_pt["sz_wins"]]
                vep_x0_msk, _ = M.fit_pure_vep_patient_multisz(obs_msk_envs, test_pt["G"][obs_msk_mask], w_norm, n_steps=12)
                vep_c_msk = torch.matmul(test_pt["G"], vep_x0_msk)
            else:
                vep_x0_msk = torch.full((82,), -2.38)
                vep_c_msk = torch.zeros_like(vep_c_std)

            auc_enc_r = safe_auc(soz_r, enc_std["x0_refined"].numpy())
            auc_bb_r = safe_auc(soz_r, bb_std["x0_refined"].numpy())
            auc_vep_r = safe_auc(soz_r, vep_x0_std.numpy())

            fold_payload.update(
                {
                    "enc_train_loss": enc_loss,
                    "enc_std": enc_std,
                    "enc_masked": enc_msk,
                    "bb_train_loss": bb_loss,
                    "bb_std": bb_std,
                    "bb_masked": bb_msk,
                    "vep_std": {"x0": vep_x0_std, "contact_scores": vep_c_std, "y_hat_sz0": vep_y_std[0]},
                    "vep_masked": {"x0": vep_x0_msk, "contact_scores": vep_c_msk},
                    "bb_state_dict": {k: v.cpu() for k, v in bb_model.state_dict().items()},
                }
            )
            msg += f" | Enc[r={auc_enc_r:.3f}] | BB[r={auc_bb_r:.3f}] | VEP[r={auc_vep_r:.3f}]"
            del enc_model, bb_model

        torch.save(fold_payload, fold_path)
        dt = time.perf_counter() - t0
        print(f"{msg} | {dt:.1f}s | RSS={get_rss_mb():.0f} MB")

        del hybrid_model
        gc.collect()


if __name__ == "__main__":
    main()