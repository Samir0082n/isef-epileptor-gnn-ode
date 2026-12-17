#!/usr/bin/env python3
"""
Incremental LOPO Update: Retrains ONLY the fixed centered PureBlackBoxGNN_ODE
and atomically updates bb_* fields inside existing ./outputs/lopo_folds_v4/fold_*.pt
without touching Hybrid ODE, EncoderOnly, Pure VEP, or connectome ablation folds.
Supports safe interrupt/resume via `bb_version == "v2_centered"`.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import random
import time
from pathlib import Path

import torch


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


M = load_module(Path(__file__).resolve().parent / "03_models.py", "epilepsy_models")
T_MOD = load_module(Path(__file__).resolve().parent / "04_train_lopo.py", "train_lopo")


def main() -> None:
    parser = argparse.ArgumentParser(description="Update ONLY BlackBox ODE across existing LOPO folds.")
    parser.add_argument("--fold-dir", type=str, default="./outputs/lopo_folds_v4")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=28)
    parser.add_argument("--lr", type=float, default=6.0e-3)
    parser.add_argument("--n-refine", type=int, default=10)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    T_MOD.set_seed(args.seed)

    atlas = torch.load("./data/atlas_connectome.pt", weights_only=False)
    w_norm = T_MOD.build_connectome_variant(atlas, "real", top_k=args.top_k, seed=args.seed)
    patients = T_MOD.load_cached_cohort(Path("./data/cache"))
    fold_dir = Path(args.fold_dir)

    fold_indices = list(range(len(patients)))
    if args.subjects:
        fold_indices = [i for i, p in enumerate(patients) if p["subject_id"] in set(args.subjects)]

    print(
        f"Updating ONLY PureBlackBoxGNN_ODE on {len(fold_indices)} folds ({fold_dir}) | "
        f"Start RSS={T_MOD.get_rss_mb():.0f} MB"
    )

    for k_idx, test_i in enumerate(fold_indices):
        test_pt = patients[test_i]
        sub_id = test_pt["subject_id"]
        fold_path = fold_dir / f"fold_{sub_id}.pt"
        if not fold_path.exists():
            print(f"[SKIP] Missing {fold_path.name}")
            continue

        payload = torch.load(fold_path, weights_only=False)
        if payload.get("bb_version") == "v2_centered" and not args.overwrite:
            print(f"[{k_idx+1:2d}/{len(fold_indices)}] [SKIP] {sub_id} already has v2_centered BlackBox.")
            continue

        t0 = time.perf_counter()
        rng = random.Random(args.seed + 1000 + test_i)
        train_pts = [p for j, p in enumerate(patients) if j != test_i]
        assert all(p["subject_id"] != sub_id for p in train_pts), "LOPO leakage detected!"

        vtag = f"BB/{sub_id}" if (k_idx == 0 or args.subjects) else None
        bb_model, bb_loss = T_MOD.train_one_model(
            M.PureBlackBoxGNN_ODE,
            {"w_norm": w_norm},
            train_pts,
            args.epochs,
            args.batch_size,
            args.lr,
            rng,
            has_ode=True,
            verbose_tag=vtag,
        )

        bb_std = T_MOD.infer_patient(bb_model, test_pt, mask_mode="none", n_refine=args.n_refine, has_ode=True)
        bb_msk = T_MOD.infer_patient(bb_model, test_pt, mask_mode="soz_contacts", n_refine=args.n_refine, has_ode=True)
        bb_roi = T_MOD.infer_patient(bb_model, test_pt, mask_mode="soz_roi_20mm", n_refine=args.n_refine, has_ode=True)

        payload.update(
            {
                "bb_version": "v2_centered",
                "bb_train_loss": bb_loss,
                "bb_std": bb_std,
                "bb_masked": bb_msk,
                "bb_masked_roi": bb_roi,
                "bb_state_dict": {k: v.cpu() for k, v in bb_model.state_dict().items()},
            }
        )

        tmp_path = fold_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(fold_path)

        soz_r = test_pt["soz_regions"].numpy()
        y_obs0 = M.downsample_target(test_pt["sz_wins"][0][test_pt["good_mask"]], target_t=50).numpy()
        auc_bb = T_MOD.safe_auc(soz_r, bb_std["x0_refined"].numpy())
        auc_roi = T_MOD.safe_auc(soz_r, bb_roi["x0_refined"].numpy())
        corr_bb = T_MOD.safe_corr(bb_std["y_hat_sz0"].numpy(), y_obs0)
        corr_hyb = T_MOD.safe_corr(payload["hyb_std"]["y_hat_sz0"].numpy(), y_obs0)
        dt = time.perf_counter() - t0

        print(
            f"[{k_idx+1:2d}/{len(fold_indices)}] {sub_id} | "
            f"BB_v2[AUC={auc_bb:.3f}, mROI={auc_roi:.3f}, wave_r={corr_bb:+.3f}] vs Hyb[wave_r={corr_hyb:+.3f}] | "
            f"{dt:.1f}s | RSS={T_MOD.get_rss_mb():.0f} MB"
        )

        del bb_model
        gc.collect()


if __name__ == "__main__":
    main()