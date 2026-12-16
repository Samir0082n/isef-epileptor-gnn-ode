#!/usr/bin/env python3
"""
Phase 2 (Step 4): 2D Reduced Epileptor Physics Verification, Gradient Check,
M4 Compute Benchmark (CPU float64/float32 vs MPS float32 + RK2 accuracy),
and Fair Pure VEP Baseline (phase-aligned 1-cycle ictal burst tau_0=36, K=2.5, 45 steps).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torchdiffeq import odeint


X_REST_HEALTHY = -1.61
Z_REST_HEALTHY = 3.09
X_PREICTAL_START = -1.72
Z_PREICTAL_START = 3.28
BASE_ACT_REST = float(torch.sigmoid(torch.tensor(5.0 * (X_REST_HEALTHY + 1.15))).item())


def ictal_readout_activation(x: torch.Tensor) -> torch.Tensor:
    """Centered supra-threshold activation: ~0.0 at healthy resting state (-1.61..-1.72), ~0.91 during seizure."""
    return torch.sigmoid(5.0 * (x + 1.15)) - BASE_ACT_REST


def sparsify_norm(w_log: torch.Tensor, top_k: int = 8) -> torch.Tensor:
    w = w_log.clone()
    w.fill_diagonal_(0.0)
    if 0 < top_k < w.shape[0]:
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


class ReducedEpileptorODE(nn.Module):
    """
    2D Reduced Epileptor on connectome W [N, N]:
      dx/dt = -x^3 - 2x^2 + 1 - z + I_1
      dz/dt = (1 / tau_0) * (4*(x - x_0) - z - K * sum_j W_{ij} (x_j - x_i))
    """

    def __init__(
        self,
        w_norm: torch.Tensor,
        I_1: float = 3.1,
        tau_0: float = 36.0,
        K: float = 2.5,
    ) -> None:
        super().__init__()
        self.register_buffer("W", w_norm.clone())
        self.register_buffer("deg", w_norm.sum(dim=1))
        self.n_regions = w_norm.shape[0]
        self.I_1 = I_1
        self.tau_0 = tau_0
        self.K = K
        self._x0: torch.Tensor | None = None

    def set_x0(self, x0: torch.Tensor) -> None:
        self._x0 = x0

    def forward(self, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        n = self.n_regions
        x = torch.clamp(state[..., :n], -3.5, 3.5)
        z = torch.clamp(state[..., n:], -8.0, 12.0)
        x0 = self._x0
        assert x0 is not None, "Call set_x0(x0) before odeint."

        wx = torch.matmul(x, self.W.t())
        diff_coupling = wx - self.deg.unsqueeze(0) * x

        dx = -x.pow(3) - 2.0 * x.pow(2) + 1.0 - z + self.I_1
        dz = (4.0 * (x - x0) - z - self.K * diff_coupling) / self.tau_0
        return torch.cat([dx, dz], dim=-1)


def solve_epileptor(
    model: ReducedEpileptorODE,
    x0_param: torch.Tensor,
    x_init: torch.Tensor,
    z_init: torch.Tensor,
    t_eval: torch.Tensor,
    method: str = "dopri5",
    rk4_step: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.set_x0(x0_param)
    y0 = torch.cat([x_init, z_init], dim=-1)
    options = {"step_size": rk4_step} if method == "rk4" else None
    traj = odeint(model, y0, t_eval, method=method, options=options)
    n = model.n_regions
    return traj[..., :n], traj[..., n:]


def rk2_midpoint_epileptor(
    model: ReducedEpileptorODE,
    x0_param: torch.Tensor,
    x_init: torch.Tensor,
    z_init: torch.Tensor,
    t_span: tuple[float, float] = (0.0, 24.0),
    n_steps: int = 99,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.set_x0(x0_param)
    dt = (t_span[1] - t_span[0]) / n_steps
    y = torch.cat([x_init, z_init], dim=-1)
    ys = [y]
    t_dummy = torch.tensor(0.0, device=y.device, dtype=y.dtype)
    for _ in range(n_steps):
        k1 = model(t_dummy, y)
        k2 = model(t_dummy, y + 0.5 * dt * k1)
        y = y + dt * k2
        ys.append(y)
    traj = torch.stack(ys, dim=0)
    n = model.n_regions
    return traj[..., :n], traj[..., n:]


def test_1_wave_propagation(atlas: dict, out_dir: Path) -> None:
    print("\n" + "=" * 72)
    print("TEST 1: 2D Reduced Epileptor Bifurcation & Connectome Wave (K=2.5)")
    print("=" * 72)

    w_full = atlas["W_norm"].double()
    w_sp = sparsify_norm(atlas["W_log"].float(), top_k=8).double()
    names = atlas["roi_names"]
    n = len(names)
    hippo_idx = names.index("L_hippocampus")
    amyg_idx = names.index("L_amygdala")

    x_init = torch.full((1, n), X_REST_HEALTHY, dtype=torch.float64)
    z_init = torch.full((1, n), Z_REST_HEALTHY, dtype=torch.float64)
    t_eval = torch.linspace(0.0, 40.0, 160, dtype=torch.float64)

    # Case A: Single focal seed (-1.6) on full W_norm, healthy background (-2.5)
    model_a = ReducedEpileptorODE(w_full, I_1=3.1, tau_0=12.0, K=2.5).double()
    x0_a = torch.full((1, n), -2.5, dtype=torch.float64)
    x0_a[0, hippo_idx] = -1.60
    with torch.no_grad():
        x_a, _ = solve_epileptor(model_a, x0_a, x_init, z_init, t_eval, method="dopri5")
    x_a_np = x_a[:, 0, :].numpy()
    print(
        f"Regime A (Full W, L_hippo=-1.6, healthy=-2.5): "
        f"L_hippo max x(t)={x_a_np[:, hippo_idx].max():.3f}, "
        f"recruited(x>-0.5)={int((x_a_np.max(axis=0) > -0.5).sum())}/{n}"
    )

    # Case B: MTL seed on sparsified connectome (top_k=8), PZ=-2.065, HZ=-2.50
    model_b = ReducedEpileptorODE(w_sp, I_1=3.1, tau_0=12.0, K=2.5).double()
    x0_b = torch.full((1, n), -2.50, dtype=torch.float64)
    comb_w = (w_sp[hippo_idx] + w_sp[amyg_idx]).numpy()
    top_pz = np.argsort(comb_w)[::-1][:10].copy()
    x0_b[0, top_pz] = -2.065
    x0_b[0, hippo_idx] = -1.60
    x0_b[0, amyg_idx] = -1.65
    with torch.no_grad():
        x_b, _ = solve_epileptor(model_b, x0_b, x_init, z_init, t_eval, method="dopri5")
    x_b_np = x_b[:, 0, :].numpy()

    crossed = x_b_np > -0.5
    recruit_steps = []
    for i in range(n):
        if crossed[:, i].any():
            first_step = int(np.argmax(crossed[:, i]))
            recruit_steps.append((first_step, names[i], float(comb_w[i])))
    recruit_steps.sort()

    print(f"Regime B (MTL seed=-1.6, PZ=-2.065, HZ=-2.5): recruited(x>-0.5)={len(recruit_steps)}/{n}")
    for step, rname, weight in recruit_steps[:12]:
        print(f"  step={step:3d} (t={t_eval[step]:4.1f}) | {rname:25s} | W_seed={weight:.4f}")

    # Case C: Single-cycle phase-aligned window (tau_0=36.0, t=0..24) matching [-20s, +55s] SEEG envelope
    model_c = ReducedEpileptorODE(w_full, I_1=3.1, tau_0=36.0, K=2.5).double()
    x_pre = torch.full((1, n), X_PREICTAL_START, dtype=torch.float64)
    z_pre = torch.full((1, n), Z_PREICTAL_START, dtype=torch.float64)
    x_c, _ = rk2_midpoint_epileptor(model_c, x0_a, x_pre, z_pre, t_span=(0.0, 24.0), n_steps=99)
    act_c = ictal_readout_activation(x_c[:, 0, :]).numpy()
    print(
        f"Regime C (1-cycle envelope tau_0=36, t=0..24): "
        f"preictal act(t=0)={act_c[0, hippo_idx]:.3f}, onset-burst act(t=10..24)={act_c[40:, hippo_idx].mean():.3f}, "
        f"healthy max act={act_c[:, 0].max():.3f}"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11.0, 6.8))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[42, 1.3],
        height_ratios=[1.2, 1.0],
        hspace=0.10,
        wspace=0.03,
        left=0.08,
        right=0.92,
        top=0.92,
        bottom=0.09,
    )
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[1, 0], sharex=ax0)
    cax = fig.add_subplot(gs[1, 1])

    top_neighbors = [i for i in np.argsort(comb_w)[::-1] if i not in {hippo_idx, amyg_idx}][:4]
    distant = int(np.argsort(comb_w)[0])

    ax0.plot(
        t_eval.numpy(), x_b_np[:, hippo_idx], color="#d62728", lw=2.5,
        label=f"SEED: {names[hippo_idx]} (x0=-1.60)"
    )
    colors = ["#ff7f0e", "#2ca02c", "#9467bd", "#1f77b4"]
    for idx_c, r_idx in enumerate(top_neighbors):
        ax0.plot(
            t_eval.numpy(), x_b_np[:, r_idx], color=colors[idx_c], lw=1.7,
            label=f"PZ Neighbor: {names[r_idx]} (W={comb_w[r_idx]:.3f})"
        )
    ax0.plot(
        t_eval.numpy(), x_b_np[:, distant], color="gray", ls="--", lw=1.4,
        label=f"HZ Distant: {names[distant]} (x0=-2.50)"
    )
    ax0.axhline(-1.333, color="black", ls=":", lw=1.0, alpha=0.7, label="Fold bifurcation (-1.333)")
    ax0.set_xlim(0.0, 40.0)
    ax0.set_ylabel("Fast state x(t)")
    ax0.set_title("2D Reduced Epileptor Seizure Bifurcation & Connectome Recruitment (K=2.5, N=82)")
    ax0.legend(loc="upper right", fontsize=8)
    ax0.grid(alpha=0.25)
    plt.setp(ax0.get_xticklabels(), visible=False)

    im = ax1.imshow(x_b_np.T, aspect="auto", cmap="magma", extent=[0, 40, n, 0], vmin=-2.0, vmax=0.6)
    ax1.axhline(hippo_idx, color="cyan", ls="--", lw=1.0)
    ax1.set_xlim(0.0, 40.0)
    ax1.set_xlabel("Dimensionless ODE time (160 steps)")
    ax1.set_ylabel("Brain regions (82 ROIs)")
    plt.colorbar(im, cax=cax, label="x(t)")

    fig_path = out_dir / "epileptor_wave_sancheck.png"
    plt.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"[SAVED] {fig_path}")


def test_2_gradient_flow(atlas: dict, cache_dir: Path) -> None:
    print("\n" + "=" * 72)
    print("TEST 2: Differentiability & Gradient Localization through torchdiffeq")
    print("=" * 72)

    w = atlas["W_norm"].float()
    names = atlas["roi_names"]
    n = len(names)
    hippo_idx = names.index("L_hippocampus")

    pref = cache_dir / "sub-HUP117.pt"
    if not pref.exists():
        pts = sorted(cache_dir.glob("sub-*.pt"))
        if not pts:
            raise FileNotFoundError(f"No cached .pt files found in {cache_dir}")
        pref = pts[0]
    pt = torch.load(pref, weights_only=False)
    G = pt["G"].float()

    model = ReducedEpileptorODE(w, I_1=3.1, tau_0=36.0, K=2.5).float()
    t_eval = torch.linspace(0.0, 24.0, 100, dtype=torch.float32)
    x_init = torch.full((1, n), X_PREICTAL_START)
    z_init = torch.full((1, n), Z_PREICTAL_START)

    x0_true = torch.full((1, n), -2.35)
    x0_true[0, hippo_idx] = -1.60
    with torch.no_grad():
        x_true, _ = solve_epileptor(model, x0_true, x_init, z_init, t_eval, method="dopri5")
        y_obs = ictal_readout_activation(x_true[:, 0, :]) @ G.t()

    x0_param = torch.full((1, n), -2.22, requires_grad=True)
    x_pred, _ = solve_epileptor(model, x0_param, x_init, z_init, t_eval, method="dopri5")
    y_pred = ictal_readout_activation(x_pred[:, 0, :]) @ G.t()
    loss = F.mse_loss(y_pred, y_obs)
    loss.backward()

    grad = x0_param.grad[0].detach().numpy()
    assert np.isfinite(grad).all(), "NaN/Inf in x0.grad!"
    score = -grad
    top5 = np.argsort(score)[::-1][:5]
    rank_hippo = int(np.where(np.argsort(score)[::-1] == hippo_idx)[0][0]) + 1
    print(f"Test patient: {pt['subject_id']} | Initial loss={loss.item():.5f} | Grad norm={np.linalg.norm(grad):.5f} | NaNs=0")
    print(f"Rank of true hidden seed ({names[hippo_idx]}) by -grad alone: {rank_hippo}/82")
    for r in top5:
        print(f"  {names[r]:25s} | -grad={score[r]:.6f}")


def test_3_m4_benchmark(atlas: dict) -> None:
    print("\n" + "=" * 72)
    print("TEST 3: Apple M4 Compute Benchmark (CPU float64/float32 vs MPS float32 + RK2 accuracy)")
    print("=" * 72)

    w = atlas["W_norm"]
    n = w.shape[0]
    batch = 28

    m_ref = ReducedEpileptorODE(w.double(), I_1=3.1, tau_0=36.0, K=2.5).double()
    x0_ref = torch.full((1, n), -2.38, dtype=torch.float64)
    x0_ref[0, 0] = -1.60
    x_i = torch.full((1, n), X_PREICTAL_START, dtype=torch.float64)
    z_i = torch.full((1, n), Z_PREICTAL_START, dtype=torch.float64)
    t_eval_100 = torch.linspace(0.0, 24.0, 100, dtype=torch.float64)
    with torch.no_grad():
        x_dop, _ = solve_epileptor(m_ref, x0_ref, x_i, z_i, t_eval_100, method="dopri5")
        x_rk2, _ = rk2_midpoint_epileptor(m_ref, x0_ref, x_i, z_i, t_span=(0.0, 24.0), n_steps=99)
    max_err = float((x_dop - x_rk2).abs().max().item())
    mean_err = float((x_dop - x_rk2).abs().mean().item())
    print(f"Numerical check RK2(99 steps, dt=0.242) vs dopri5: max_abs_err={max_err:.4e}, mean_abs_err={mean_err:.4e}")

    configs: list[tuple[str, torch.device, torch.dtype, str]] = [
        ("CPU float64 (rk2_99)", torch.device("cpu"), torch.float64, "rk2"),
        ("CPU float32 (rk2_99)", torch.device("cpu"), torch.float32, "rk2"),
        ("CPU float32 (dopri5)", torch.device("cpu"), torch.float32, "dopri5"),
    ]
    if torch.backends.mps.is_available():
        configs.append(("MPS float32 (rk2_99)", torch.device("mps"), torch.float32, "rk2"))

    for label, dev, dtype, solver in configs:
        try:
            m = ReducedEpileptorODE(w.to(device=dev, dtype=dtype), I_1=3.1, tau_0=36.0, K=2.5).to(device=dev, dtype=dtype)
            x0_p = nn.Parameter(torch.full((batch, n), -2.22, device=dev, dtype=dtype))
            x_in = torch.full((batch, n), X_PREICTAL_START, device=dev, dtype=dtype)
            z_in = torch.full((batch, n), Z_PREICTAL_START, device=dev, dtype=dtype)
            t_ev = torch.linspace(0.0, 24.0, 100, device=dev, dtype=dtype)

            for _ in range(2):
                if solver == "rk2":
                    xp, _ = rk2_midpoint_epileptor(m, x0_p, x_in, z_in, (0.0, 24.0), 99)
                else:
                    xp, _ = solve_epileptor(m, x0_p, x_in, z_in, t_ev, method="dopri5")
                xp.pow(2).mean().backward()
                x0_p.grad = None
            if dev.type == "mps":
                torch.mps.synchronize()

            t0 = time.perf_counter()
            for _ in range(10):
                if solver == "rk2":
                    xp, _ = rk2_midpoint_epileptor(m, x0_p, x_in, z_in, (0.0, 24.0), 99)
                else:
                    xp, _ = solve_epileptor(m, x0_p, x_in, z_in, t_ev, method="dopri5")
                loss = xp.pow(2).mean()
                loss.backward()
                x0_p.grad = None
            if dev.type == "mps":
                torch.mps.synchronize()
            dt = time.perf_counter() - t0
            print(f"  {label:24s} | 10 fwd+bwd (B={batch}): {dt:.3f}s ({dt/10*1000:.1f} ms/iter)")
        except Exception as exc:
            print(f"  {label:24s} | FAILED: {exc}")


def fit_pure_vep_patient(pt: dict, w_norm: torch.Tensor, n_steps: int = 45) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    sz = pt["seizures"][0]
    env = sz["env"].float()
    times = sz["times"].float() - float(sz["onset_rel_s"])
    idx0 = int(torch.argmin(torch.abs(times - (-20.0))).item())
    seg = env[:, idx0:idx0 + 150]
    if seg.shape[1] < 150:
        seg = F.pad(seg, (0, 150 - seg.shape[1]), mode="replicate")

    good = pt["good_mask"]
    G = pt["G"].float()
    y_obs_good = F.avg_pool1d(seg[good].unsqueeze(1), kernel_size=3, stride=3).squeeze(1).t()
    G_good = G[good]

    model = ReducedEpileptorODE(w_norm.float(), I_1=3.1, tau_0=36.0, K=2.5)
    x0_param = nn.Parameter(torch.full((1, 82), -2.22))
    gain_raw = nn.Parameter(torch.tensor(2.5))
    bias = nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([x0_param, gain_raw, bias], lr=0.07)

    x_init = torch.full((1, 82), X_PREICTAL_START)
    z_init = torch.full((1, 82), Z_PREICTAL_START)

    for _ in range(n_steps):
        opt.zero_grad()
        x_tr, _ = rk2_midpoint_epileptor(model, x0_param, x_init, z_init, t_span=(0.0, 24.0), n_steps=99)
        x_50 = x_tr[::2, 0, :]
        act = ictal_readout_activation(x_50)
        y_hat = F.softplus(gain_raw) * (act @ G_good.t()) + bias

        yh_c = y_hat - y_hat.mean()
        yo_c = y_obs_good - y_obs_good.mean()
        corr_loss = 1.0 - (yh_c * yo_c).sum() / torch.sqrt(yh_c.pow(2).sum() * yo_c.pow(2).sum() + 1e-6)
        loss = 0.55 * corr_loss + 0.45 * F.mse_loss(y_hat, y_obs_good) + 0.04 * F.mse_loss(x0_param, torch.full_like(x0_param, -2.35))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([x0_param, gain_raw, bias], 2.0)
        opt.step()

    with torch.no_grad():
        x0_hat = x0_param[0].numpy()
        contact_score = (G @ x0_param[0]).numpy()

    soz_c = pt["soz_mask"].numpy()
    soz_r = pt["soz_regions"].numpy()
    auc_c = roc_auc_score(soz_c[good.numpy()], contact_score[good.numpy()]) if soz_c[good.numpy()].any() else float("nan")
    auc_r = roc_auc_score(soz_r, x0_hat) if soz_r.any() else float("nan")
    return auc_c, auc_r, time.perf_counter() - t0


def test_4_baselines(atlas: dict, cache_dir: Path) -> None:
    print("\n" + "=" * 72)
    print("TEST 4: Fair Pure VEP-Epileptor (tau_0=36, K=2.5, 45 steps) on 3 Test Patients")
    print("=" * 72)
    w = atlas["W_norm"]
    for sub in ["sub-HUP060", "sub-HUP117", "sub-HUP134"]:
        p = cache_dir / f"{sub}.pt"
        if not p.exists():
            continue
        d = torch.load(p, weights_only=False)
        auc_c, auc_r, dt = fit_pure_vep_patient(d, w, n_steps=45)
        print(
            f"  {sub} ({d['implant']}, outcome={d['clinical'].get('outcome')}): "
            f"Contact_AUROC={auc_c:.3f}, Region_AUROC={auc_r:.3f}, time={dt:.2f}s"
        )


def main() -> None:
    torch.set_num_threads(2)
    atlas = torch.load("./data/atlas_connectome.pt", weights_only=False)
    cache_dir = Path("./data/cache")
    test_1_wave_propagation(atlas, Path("./outputs"))
    test_2_gradient_flow(atlas, cache_dir)
    test_3_m4_benchmark(atlas)
    test_4_baselines(atlas, cache_dir)
    rss = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
    print(f"\n[DONE] Updated physics, M4 benchmark & gradient checks complete. RSS = {rss:.0f} MB.")


if __name__ == "__main__":
    main()