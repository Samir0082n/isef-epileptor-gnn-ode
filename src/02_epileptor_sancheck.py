#!/usr/bin/env python3
"""
Phase 2 (Step 4): 2D Reduced Epileptor Physics Verification, Gradient Check,
M4 Compute Benchmark (CPU float64/float32 vs MPS float32), and Baselines (EI & Pure VEP).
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
from sklearn.metrics import average_precision_score, roc_auc_score
from torchdiffeq import odeint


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
        tau_0: float = 12.0,
        K: float = 3.5,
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
        x = state[..., :n]
        z = state[..., n:]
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
    rk4_step: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.set_x0(x0_param)
    y0 = torch.cat([x_init, z_init], dim=-1)
    options = {"step_size": rk4_step} if method == "rk4" else None
    traj = odeint(model, y0, t_eval, method=method, options=options)
    n = model.n_regions
    return traj[..., :n], traj[..., n:]


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    if y_true.sum() == 0:
        return float("nan")
    order = np.argsort(y_score)[::-1][:k]
    return float(y_true[order].sum() / min(k, int(y_true.sum())))


def test_1_wave_propagation(atlas: dict, out_dir: Path) -> None:
    print("\n" + "=" * 72)
    print("TEST 1: 2D Reduced Epileptor Bifurcation & Wave Propagation (K=3.5, tau_0=12)")
    print("=" * 72)

    w = atlas["W_norm"].double()
    names = atlas["roi_names"]
    n = len(names)
    hippo_idx = names.index("L_hippocampus")

    model = ReducedEpileptorODE(w, I_1=3.1, tau_0=12.0, K=3.5).double()
    x_init = torch.full((1, n), -1.70, dtype=torch.float64)
    z_init = torch.full((1, n), 3.30, dtype=torch.float64)
    t_eval = torch.linspace(0.0, 40.0, 150, dtype=torch.float64)

    # Case A: Strict prompt setting (seed=-1.6, all others=-2.5)
    x0_a = torch.full((1, n), -2.5, dtype=torch.float64)
    x0_a[0, hippo_idx] = -1.6
    with torch.no_grad():
        x_a, _ = solve_epileptor(model, x0_a, x_init, z_init, t_eval, method="dopri5")
    x_a_np = x_a[:, 0, :].numpy()
    print(
        f"Regime A (L_hippo=-1.6, all others=-2.5): "
        f"L_hippo max x(t)={x_a_np[:, hippo_idx].max():.3f}, "
        f"recruited(x>-0.5)={int((x_a_np.max(axis=0) > -0.5).sum())}/{n}"
    )

    # Case B: Connectome-driven propagation with realistic VEP propagation-zone neighbors (-2.12), distant=-2.5
    x0_b = torch.full((1, n), -2.5, dtype=torch.float64)
    # Top-12 structurally connected neighbors act as susceptible propagation zone (just below -2.06 threshold)
    top12 = np.argsort(w[hippo_idx].numpy())[::-1][:12].copy().copy()
    x0_b[0, top12] = -2.10
    x0_b[0, hippo_idx] = -1.6
    with torch.no_grad():
        x_b, _ = solve_epileptor(model, x0_b, x_init, z_init, t_eval, method="dopri5")
    x_b_np = x_b[:, 0, :].numpy()

    crossed = x_b_np > -0.5
    recruit_steps = []
    for i in range(n):
        if crossed[:, i].any():
            first_step = int(np.argmax(crossed[:, i]))
            recruit_steps.append((first_step, names[i], float(w[hippo_idx, i])))
    recruit_steps.sort()

    print(f"Regime B (L_hippo=-1.6, PZ=-2.10, HZ=-2.5): recruited={len(recruit_steps)}/{n}")
    for step, rname, weight in recruit_steps[:10]:
        print(f"  step={step:3d} (t={t_eval[step]:4.1f}) | {rname:25s} | W={weight:.4f}")

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)
    top_neighbors = np.argsort(w[hippo_idx].numpy())[::-1][:4].copy().copy()
    distant = np.argsort(w[hippo_idx].numpy())[0]

    axes[0].plot(t_eval.numpy(), x_b_np[:, hippo_idx], color="#d62728", lw=2.5, label=f"SEED: {names[hippo_idx]} (x0=-1.6)")
    colors = ["#ff7f0e", "#2ca02c", "#9467bd", "#1f77b4"]
    for idx_c, r_idx in enumerate(top_neighbors):
        axes[0].plot(
            t_eval.numpy(), x_b_np[:, r_idx], color=colors[idx_c], lw=1.7,
            label=f"PZ Neighbor: {names[r_idx]} (W={w[hippo_idx, r_idx]:.3f})"
        )
    axes[0].plot(t_eval.numpy(), x_b_np[:, distant], color="gray", ls="--", lw=1.4, label=f"HZ Distant: {names[distant]} (x0=-2.5)")
    axes[0].axhline(-1.333, color="black", ls=":", lw=1.0, alpha=0.6, label="Fold bifurcation threshold")
    axes[0].set_ylabel("Fast state x(t)")
    axes[0].set_title("2D Reduced Epileptor Seizure Bifurcation & Connectome Propagation (N=82)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(alpha=0.25)

    im = axes[1].imshow(x_b_np.T, aspect="auto", cmap="magma", extent=[0, 40, n, 0], vmin=-2.0, vmax=1.0)
    axes[1].axhline(hippo_idx, color="cyan", ls="--", lw=1.0)
    axes[1].set_xlabel("Dimensionless ODE time (150 steps)")
    axes[1].set_ylabel("Brain regions (82 ROIs)")
    plt.colorbar(im, ax=axes[1], label="x(t)")
    plt.tight_layout()
    fig_path = out_dir / "epileptor_wave_sancheck.png"
    plt.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"[SAVED] {fig_path}")


def test_2_gradient_flow(atlas: dict) -> None:
    print("\n" + "=" * 72)
    print("TEST 2: Differentiability & Gradient Localization through torchdiffeq")
    print("=" * 72)

    w = atlas["W_norm"].float()
    names = atlas["roi_names"]
    n = len(names)
    hippo_idx = names.index("L_hippocampus")

    pt = torch.load("./data/cache/sub-HUP117.pt", weights_only=False)
    G = pt["G"].float()

    model = ReducedEpileptorODE(w, I_1=3.1, tau_0=12.0, K=3.5).float()
    t_eval = torch.linspace(0.0, 40.0, 150, dtype=torch.float32)
    x_init = torch.full((1, n), -1.70)
    z_init = torch.full((1, n), 3.30)

    x0_true = torch.full((1, n), -2.35)
    x0_true[0, hippo_idx] = -1.60
    with torch.no_grad():
        x_true, _ = solve_epileptor(model, x0_true, x_init, z_init, t_eval, method="dopri5")
        act_true = F.softplus(2.0 * (x_true[:, 0, :] + 1.3))
        y_obs = act_true @ G.t()

    x0_param = torch.full((1, n), -2.35, requires_grad=True)
    x_pred, _ = solve_epileptor(model, x0_param, x_init, z_init, t_eval, method="dopri5")
    act_pred = F.softplus(2.0 * (x_pred[:, 0, :] + 1.3))
    y_pred = act_pred @ G.t()
    loss = F.mse_loss(y_pred, y_obs)
    loss.backward()

    grad = x0_param.grad[0].detach().numpy()
    assert np.isfinite(grad).all(), "NaN/Inf in x0.grad!"
    score = -grad
    top5 = np.argsort(score)[::-1][:5]
    rank_hippo = int(np.where(np.argsort(score)[::-1] == hippo_idx)[0][0]) + 1
    print(f"Initial loss={loss.item():.5f} | Grad norm={np.linalg.norm(grad):.5f} | NaNs=0")
    print(f"Rank of true hidden seed ({names[hippo_idx]}) by -grad alone: {rank_hippo}/82")
    for r in top5:
        print(f"  {names[r]:25s} | -grad={score[r]:.6f}")


def fit_pure_vep_patient(pt: dict, w_norm: torch.Tensor, n_steps: int = 40) -> tuple[float, float, float]:
    t0 = time.perf_counter()
    sz = pt["seizures"][0]
    env = sz["env"]
    times = sz["times"] - sz["onset_rel_s"]
    mask_t = (times >= -10.0) & (times < 65.0)
    y_obs = env[:, mask_t].t()
    if y_obs.shape[0] < 30:
        y_obs = env[:, -150:].t()

    good = pt["good_mask"]
    G = pt["G"]
    y_obs_good = y_obs[:, good]
    G_good = G[good]

    n_t = y_obs_good.shape[0]
    t_eval = torch.linspace(0.0, 40.0, n_t, dtype=torch.float32)
    model = ReducedEpileptorODE(w_norm.float(), I_1=3.1, tau_0=12.0, K=3.5)

    x0_param = nn.Parameter(torch.full((1, 82), -2.35))
    gain = nn.Parameter(torch.tensor(1.5))
    bias = nn.Parameter(torch.tensor(-0.3))
    opt = torch.optim.Adam([x0_param, gain, bias], lr=0.06)

    x_init = torch.full((1, 82), -1.70)
    z_init = torch.full((1, 82), 3.30)

    for _ in range(n_steps):
        opt.zero_grad()
        x_tr, _ = solve_epileptor(model, x0_param, x_init, z_init, t_eval, method="dopri5")
        act = F.softplus(2.0 * (x_tr[:, 0, :] + 1.3))
        y_hat = F.softplus(gain) * (act @ G_good.t()) + bias
        loss = F.mse_loss(y_hat, y_obs_good) + 0.02 * F.mse_loss(x0_param, torch.full_like(x0_param, -2.35))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([x0_param, gain, bias], 2.0)
        opt.step()

    with torch.no_grad():
        x0_hat = x0_param[0].numpy()
        contact_score = (G @ x0_param[0]).numpy()

    soz_c = pt["soz_mask"].numpy()
    soz_r = pt["soz_regions"].numpy()
    auc_c = roc_auc_score(soz_c[good.numpy()], contact_score[good.numpy()]) if soz_c[good.numpy()].any() else float("nan")
    auc_r = roc_auc_score(soz_r, x0_hat) if soz_r.any() else float("nan")
    return auc_c, auc_r, time.perf_counter() - t0


def test_4_baselines(atlas: dict) -> None:
    print("\n" + "=" * 72)
    print("TEST 4: Pure VEP-Epileptor (K=3.5, dopri5) on 3 Test Patients")
    print("=" * 72)
    w = atlas["W_norm"]
    for sub in ["sub-HUP060", "sub-HUP117", "sub-HUP134"]:
        d = torch.load(f"./data/cache/{sub}.pt", weights_only=False)
        auc_c, auc_r, dt = fit_pure_vep_patient(d, w, n_steps=40)
        print(f"  {sub} ({d['implant']}, outcome={d['clinical'].get('outcome')}): Contact_AUROC={auc_c:.3f}, Region_AUROC={auc_r:.3f}, time={dt:.2f}s")


def main() -> None:
    atlas = torch.load("./data/atlas_connectome.pt", weights_only=False)
    test_1_wave_propagation(atlas, Path("./outputs"))
    test_2_gradient_flow(atlas)
    test_4_baselines(atlas)
    rss = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
    print(f"\n[DONE] Updated physics & gradient checks complete. RSS = {rss:.0f} MB.")


if __name__ == "__main__":
    main()