#!/usr/bin/env python3
"""
Phase 3A (v9.2 - Honest Centered PureBlackBoxGNN_ODE + State-Dict Compatible HybridEpileptorODE):
  - Keeps HybridEpileptorODE, EncoderOnlyGNN, SpatiotemporalGraphEncoder 100% identical to v9.1
    so all existing 56-fold checkpoints in lopo_folds_v4 remain valid.
  - Fixes PureBlackBoxGNN_ODE: starts latent states near (0, 0) instead of Epileptor (-1.72, +3.28)
    and uses a linear spatial readout (instead of Epileptor's saturated sigmoid) so Black-Box Neural ODE
    can genuinely learn ictal waveform dynamics without artificial handicap.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


X0_CRIT = -2.06
X_REST_HEALTHY = -1.61
X_PREICTAL_START = -1.72
Z_PREICTAL_START = 3.28
BASE_ACT_REST = float(torch.sigmoid(torch.tensor(5.0 * (X_REST_HEALTHY + 1.15))).item())


def ictal_readout_activation(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(5.0 * (x + 1.15)) - BASE_ACT_REST


def extract_seizure_window(
    sz_dict: dict,
    pre_s: float = 20.0,
    post_s: float = 55.0,
    target_fs: float = 2.0,
) -> torch.Tensor:
    """Extracts [N_c, 150] window [-20s, +55s] at target_fs=2.0 Hz regardless of original fs_env."""
    env = sz_dict["env"].float()
    times = sz_dict["times"].float() - float(sz_dict["onset_rel_s"])
    target_len = int(round((pre_s + post_s) * target_fs))
    if env.shape[0] == 0:
        return torch.zeros((0, target_len), dtype=torch.float32)

    idx0 = int(torch.argmin(torch.abs(times - (-pre_s))).item())
    idx1 = int(torch.argmin(torch.abs(times - post_s)).item())
    if idx1 <= idx0 + 2:
        seg = env[:, idx0:]
    else:
        seg = env[:, idx0:idx1]

    if seg.shape[1] == 0:
        seg = env[:, -min(target_len, env.shape[1]):]

    if seg.shape[1] != target_len:
        seg = F.interpolate(seg.unsqueeze(1), size=target_len, mode="linear", align_corners=True).squeeze(1)
    return seg.contiguous()


def extract_physio_features(env: torch.Tensor) -> torch.Tensor:
    """14 onset & propagation lead-lag descriptors [N_c, 14] on standardized 150-step (2 Hz, [-20s,+55s]) window."""
    if env.shape[0] == 0:
        return torch.zeros((0, 14), device=env.device, dtype=env.dtype)

    f0 = env[:, :32].mean(dim=1)
    f1 = env[:, 36:44].mean(dim=1)
    f2 = env[:, 44:54].mean(dim=1)
    f3 = env[:, 54:80].mean(dim=1)
    f4 = env[:, 80:140].mean(dim=1)

    f5 = f1 - f0
    f6 = f2 - f4
    f7 = f1 - f1.median()
    f8 = f2 - f2.median()

    ictal = env[:, 34:140]
    c1 = ictal > 1.2
    has1 = c1.any(dim=1)
    idx1 = torch.argmax(c1.float(), dim=1)
    f9 = torch.where(has1, 1.0 - idx1.float() / 106.0, torch.zeros_like(f0))

    c2 = ictal > 2.0
    has2 = c2.any(dim=1)
    idx2 = torch.argmax(c2.float(), dim=1)
    f10 = torch.where(has2, 1.0 - idx2.float() / 106.0, torch.zeros_like(f0))

    f11 = f9 - f9.max()
    f12 = (env[:, 35:65] - env[:, 34:64]).max(dim=1).values
    f13 = torch.clamp(f1, min=0.0).pow(2) / (torch.clamp(f4, min=0.0).pow(2) + 0.1)

    feats = torch.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13], dim=-1)
    return torch.clamp(feats, -5.0, 5.0)


def rk2_midpoint_solve(
    rhs_fn,
    y0: torch.Tensor,
    t_span: tuple[float, float] = (0.0, 15.0),
    n_steps: int = 49,
) -> torch.Tensor:
    dt = (t_span[1] - t_span[0]) / n_steps
    y = y0
    ys = [y0]
    for _ in range(n_steps):
        k1 = rhs_fn(y)
        k2 = rhs_fn(y + 0.5 * dt * k1)
        y = y + dt * k2
        ys.append(y)
    return torch.stack(ys, dim=0)


def downsample_target(env_obs: torch.Tensor, target_t: int = 50) -> torch.Tensor:
    if env_obs.shape[0] == 0:
        return torch.zeros((target_t, 0), device=env_obs.device, dtype=env_obs.dtype)
    if env_obs.shape[1] == target_t * 3:
        return F.avg_pool1d(env_obs.unsqueeze(1), kernel_size=3, stride=3).squeeze(1).t()
    return F.interpolate(env_obs.unsqueeze(1), size=target_t, mode="linear", align_corners=True).squeeze(1).t()


def spatiotemporal_corr_loss(yh: torch.Tensor, yo: torch.Tensor) -> torch.Tensor:
    if yh.numel() == 0 or yo.numel() == 0:
        return torch.tensor(0.0, device=yh.device, dtype=yh.dtype)
    yh_c = yh - yh.mean()
    yo_c = yo - yo.mean()
    num = (yh_c * yo_c).sum()
    den = torch.sqrt(yh_c.pow(2).sum() * yo_c.pow(2).sum() + 1e-6)
    return 1.0 - num / den


class SpatiotemporalGraphEncoder(nn.Module):
    def __init__(self, w_norm: torch.Tensor, hidden_dim: int = 48) -> None:
        super().__init__()
        self.register_buffer("W", w_norm.float().clone())
        self.n_regions = w_norm.shape[0]
        self.hidden_dim = hidden_dim

        self.conv = nn.Sequential(
            nn.Conv1d(4, 17, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(17, 17, kernel_size=3, padding=1),
            nn.GELU(),
        )

        self.proj_in = nn.Linear(48, hidden_dim)
        self.self_drop = nn.Dropout(0.10)
        self.gnn1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.gnn2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.head_x0 = nn.Sequential(
            nn.Linear(hidden_dim * 2, 24),
            nn.GELU(),
            nn.Linear(24, 1),
        )
        self.head_init = nn.Linear(hidden_dim, 2)
        self.head_tau = nn.Linear(hidden_dim, 1)
        self.head_gain = nn.Linear(hidden_dim, 1)
        nn.init.constant_(self.head_x0[-1].bias, -1.6)

    def encode_contacts_batch(self, env_obs_list: list[torch.Tensor]) -> list[torch.Tensor]:
        counts = [e.shape[0] for e in env_obs_list]
        non_empty = [e for e in env_obs_list if e.shape[0] > 0]
        if not non_empty:
            return [torch.zeros((0, 48), device=self.W.device, dtype=self.W.dtype) for _ in counts]

        x_in_list, phys_list = [], []
        for env in non_empty:
            env_50 = F.avg_pool1d(env[:, 30:130].unsqueeze(1), kernel_size=2, stride=2).squeeze(1)
            env_c = env_50 - env_50.mean(dim=0, keepdim=True)
            d_env = F.pad(env_50[:, 1:] - env_50[:, :-1], (1, 0))
            t_rel = torch.linspace(-0.2, 1.0, env_50.shape[1], device=env.device, dtype=env.dtype)
            t_feat = t_rel.unsqueeze(0).expand(env_50.shape[0], -1)
            x_in_list.append(torch.stack([env_50, env_c, d_env, t_feat], dim=1))
            phys_list.append(extract_physio_features(env))

        x_cat = torch.cat(x_in_list, dim=0)
        phys_cat = torch.cat(phys_list, dim=0)
        feat_cat = self.conv(x_cat).transpose(1, 2)
        h_acute = feat_cat[:, 3:12, :].mean(dim=1)
        h_spread = feat_cat[:, 12:45, :].mean(dim=1)
        hc_cat = torch.cat([h_acute, h_spread, phys_cat], dim=-1)

        splits = list(torch.split(hc_cat, [e.shape[0] for e in non_empty], dim=0))
        out = []
        it = iter(splits)
        for c in counts:
            out.append(torch.zeros((0, 48), device=self.W.device, dtype=self.W.dtype) if c == 0 else next(it))
        return out

    def forward(
        self,
        env_obs_list: list[torch.Tensor],
        g_obs_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        hc_list = self.encode_contacts_batch(env_obs_list)
        h_list = []
        dev, dt = self.W.device, self.W.dtype

        for hc, g_obs in zip(hc_list, g_obs_list):
            if hc.shape[0] == 0:
                h_list.append(torch.zeros(self.n_regions, 48, device=dev, dtype=dt))
            else:
                w_proj = g_obs.t()
                cov = w_proj.sum(dim=1, keepdim=True)
                h_list.append(torch.matmul(w_proj, hc) / (cov + 0.25))

        h0 = F.gelu(self.proj_in(torch.stack(h_list, dim=0)))
        h = h0
        for gnn_layer, norm in [(self.gnn1, self.norm1), (self.gnn2, self.norm2)]:
            msg1 = torch.matmul(self.W, h)
            h_in = self.self_drop(h)
            h = norm(h + F.gelu(gnn_layer(torch.cat([h_in, msg1], dim=-1))))

        u_logits = self.head_x0(torch.cat([h, h0], dim=-1)).squeeze(-1)
        x0_hat = -2.65 + 1.40 * torch.sigmoid(u_logits)
        init_delta = self.head_init(h)
        x_init = X_PREICTAL_START + 0.08 * torch.tanh(init_delta[..., 0])
        z_init = Z_PREICTAL_START + 0.12 * torch.tanh(init_delta[..., 1])
        g_pool = h.mean(dim=1)
        tau_scale = 15.0 + 15.0 * torch.sigmoid(self.head_tau(g_pool))
        gain_scale = 0.25 + F.softplus(self.head_gain(g_pool) + 1.0)
        return x0_hat, u_logits, x_init, z_init, (tau_scale, gain_scale)


class EncoderOnlyGNN(nn.Module):
    def __init__(self, w_norm: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("W", w_norm.float().clone())
        self.encoder = SpatiotemporalGraphEncoder(w_norm, hidden_dim=48)

    def forward(
        self,
        env_obs_list: list[torch.Tensor],
        g_obs_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        x0_hat, u_logits, x_init, z_init, _ = self.encoder(env_obs_list, g_obs_list)
        return x0_hat, u_logits, [], x_init, z_init


class HybridEpileptorODE(nn.Module):
    def __init__(
        self,
        w_norm: torch.Tensor,
        use_residual: bool = True,
        res_scale_x: float = 0.35,
        res_scale_z: float = 1.50,
    ) -> None:
        super().__init__()
        self.register_buffer("W", w_norm.float().clone())
        self.register_buffer("deg", w_norm.float().clone().sum(dim=1))
        self.n_regions = w_norm.shape[0]
        self.use_residual = use_residual
        self.res_scale_x = res_scale_x
        self.res_scale_z = res_scale_z

        self.encoder = SpatiotemporalGraphEncoder(w_norm, hidden_dim=48)
        self.I_1 = 3.1
        self.k_raw = nn.Parameter(torch.tensor(0.0))

        if use_residual:
            self.res_net = nn.Sequential(
                nn.Linear(4, 16),
                nn.Tanh(),
                nn.Linear(16, 2),
            )
            nn.init.zeros_(self.res_net[-1].weight)
            nn.init.zeros_(self.res_net[-1].bias)
        else:
            self.res_net = None

        self.gain_raw = nn.Parameter(torch.tensor(2.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def integrate(
        self,
        x0: torch.Tensor,
        x_init: torch.Tensor,
        z_init: torch.Tensor,
        tau_scale: torch.Tensor | None = None,
        n_steps: int = 49,
    ) -> torch.Tensor:
        n = self.n_regions
        if tau_scale is None:
            tau_scale = torch.full((x0.shape[0], 1), 22.5, device=x0.device, dtype=x0.dtype)
        K = 0.5 + 4.0 * torch.sigmoid(self.k_raw)
        w_t = self.W.t()
        deg = self.deg.unsqueeze(0)
        I_1 = self.I_1
        use_res = self.use_residual and (self.res_net is not None)

        def rhs(state: torch.Tensor) -> torch.Tensor:
            x = torch.clamp(state[..., :n], -2.2, 2.2)
            z = torch.clamp(state[..., n:], -6.0, 10.0)
            wx = torch.matmul(x, w_t)
            diff_coupling = wx - deg * x
            if use_res:
                wz = torch.matmul(z, w_t)
                gres = torch.tanh(self.res_net(torch.stack([x, z, wx, wz], dim=-1)))
                gx = self.res_scale_x * gres[..., 0]
                gz = self.res_scale_z * gres[..., 1]
            else:
                gx, gz = 0.0, 0.0
            dx = -x.pow(3) - 2.0 * x.pow(2) + 1.0 - z + I_1 + gx
            dz = (4.0 * (x - x0) - z - K * diff_coupling + gz) / tau_scale
            return torch.cat([dx, dz], dim=-1)

        y0 = torch.cat([x_init, z_init], dim=-1)
        traj = rk2_midpoint_solve(rhs, y0, t_span=(0.0, 15.0), n_steps=n_steps)
        return traj[..., :n]

    def ictal_node_activity(self, x_traj_b: torch.Tensor) -> torch.Tensor:
        return torch.clamp(ictal_readout_activation(x_traj_b), min=0.0)

    def readout(self, x_traj_b: torch.Tensor, g_obs: torch.Tensor, gain_p: torch.Tensor | None = None) -> torch.Tensor:
        if g_obs.shape[0] == 0:
            return torch.zeros((x_traj_b.shape[0], 0), device=x_traj_b.device, dtype=x_traj_b.dtype)
        act = ictal_readout_activation(x_traj_b)
        g = gain_p if gain_p is not None else F.softplus(self.gain_raw)
        return g * torch.matmul(act, g_obs.t()) + self.bias

    def residual_l2_penalty(self) -> torch.Tensor:
        if not self.use_residual or self.res_net is None:
            return torch.tensor(0.0, device=self.W.device)
        return sum(p.pow(2).sum() for p in self.res_net.parameters())

    def forward(
        self,
        env_obs_list: list[torch.Tensor],
        g_obs_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        x0_hat, u_logits, x_init, z_init, (tau_scale, gain_scale) = self.encoder(env_obs_list, g_obs_list)
        x_traj = self.integrate(x0_hat, x_init, z_init, tau_scale=tau_scale)
        y_hats = [self.readout(x_traj[:, b, :], g_obs_list[b], gain_scale[b]) for b in range(len(g_obs_list))]
        return x0_hat, u_logits, y_hats, x_init, z_init


class PureBlackBoxGNN_ODE(nn.Module):
    """
    Fair Unconstrained Black-Box Graph Neural ODE:
      - Centers latent initial state around (0, 0) rather than Epileptor (-1.72, +3.28)
      - Centers input excitability x0_c = x0 + 2.30 (healthy < 0, SOZ > 0)
      - Bounded vector field (Tanh before final linear) + direct linear readout
    """

    def __init__(self, w_norm: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("W", w_norm.float().clone())
        self.n_regions = w_norm.shape[0]
        self.encoder = SpatiotemporalGraphEncoder(w_norm, hidden_dim=48)

        self.ode_mlp = nn.Sequential(
            nn.Linear(5, 32),
            nn.GELU(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 2),
        )
        self.gain_raw = nn.Parameter(torch.tensor(2.0))
        self.bias = nn.Parameter(torch.tensor(0.0))

    def integrate(
        self,
        x0: torch.Tensor,
        x_init: torch.Tensor,
        z_init: torch.Tensor,
        tau_scale: torch.Tensor | None = None,
        n_steps: int = 49,
    ) -> torch.Tensor:
        n = self.n_regions
        if tau_scale is None:
            tau_scale = torch.full((x0.shape[0], 1), 22.5, device=x0.device, dtype=x0.dtype)
        w_t = self.W.t()
        s1_0 = x_init - X_PREICTAL_START
        s2_0 = z_init - Z_PREICTAL_START
        x0_c = x0 + 2.30

        def rhs(state: torch.Tensor) -> torch.Tensor:
            s1 = torch.clamp(state[..., :n], -6.0, 6.0)
            s2 = torch.clamp(state[..., n:], -6.0, 6.0)
            ws1 = torch.matmul(s1, w_t)
            ws2 = torch.matmul(s2, w_t)
            out = self.ode_mlp(torch.stack([s1, s2, ws1, ws2, x0_c], dim=-1))
            return torch.cat([out[..., 0], out[..., 1] * (22.5 / tau_scale)], dim=-1)

        y0 = torch.cat([s1_0, s2_0], dim=-1)
        traj = rk2_midpoint_solve(rhs, y0, t_span=(0.0, 15.0), n_steps=n_steps)
        return traj[..., :n]

    def ictal_node_activity(self, x_traj_b: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x_traj_b, min=0.0)

    def readout(self, x_traj_b: torch.Tensor, g_obs: torch.Tensor, gain_p: torch.Tensor | None = None) -> torch.Tensor:
        if g_obs.shape[0] == 0:
            return torch.zeros((x_traj_b.shape[0], 0), device=x_traj_b.device, dtype=x_traj_b.dtype)
        g = gain_p if gain_p is not None else F.softplus(self.gain_raw)
        return g * torch.matmul(x_traj_b, g_obs.t()) + self.bias

    def forward(
        self,
        env_obs_list: list[torch.Tensor],
        g_obs_list: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
        x0_hat, u_logits, x_init, z_init, (tau_scale, gain_scale) = self.encoder(env_obs_list, g_obs_list)
        x_traj = self.integrate(x0_hat, x_init, z_init, tau_scale=tau_scale)
        y_hats = [self.readout(x_traj[:, b, :], g_obs_list[b], gain_scale[b]) for b in range(len(g_obs_list))]
        return x0_hat, u_logits, y_hats, x_init, z_init


def refine_x0_ode(
    model: nn.Module,
    env_obs_list: list[torch.Tensor],
    g_obs: torch.Tensor,
    n_steps: int = 10,
    lr: float = 0.035,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_sz = len(env_obs_list)
    g_obs_list = [g_obs] * n_sz
    y_targets = [downsample_target(e, target_t=50) for e in env_obs_list]

    model.eval()
    with torch.no_grad():
        x0_all, u_all, x_init, z_init, (tau_scale, gain_scale) = model.encoder(env_obs_list, g_obs_list)
        x0_amort = x0_all.mean(dim=0).detach()
        u_mean = u_all.mean(dim=0, keepdim=True).detach()
        x_traj_init = model.integrate(x0_amort.unsqueeze(0), x_init[:1], z_init[:1], tau_scale=tau_scale[:1])
        y_hat_amort0 = model.readout(x_traj_init[:, 0, :], g_obs, gain_scale[0]).detach()

    if n_steps <= 0 or g_obs.shape[0] == 0:
        return x0_amort.cpu(), x0_amort.cpu(), y_hat_amort0.cpu(), y_hat_amort0.cpu()

    sig_std = float(torch.mean(torch.stack([yt.std(dim=0).mean() for yt in y_targets])).item())
    low_snr = sig_std < 0.35

    orig_reqs = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    u_delta = nn.Parameter(torch.zeros_like(u_mean), requires_grad=not low_snr)
    log_gain_mult = nn.Parameter(torch.zeros(1, device=u_mean.device, dtype=u_mean.dtype))
    bias_delta = nn.Parameter(torch.zeros(1, device=u_mean.device, dtype=u_mean.dtype))
    params = [log_gain_mult, bias_delta] if low_snr else [u_delta, log_gain_mult, bias_delta]
    opt = torch.optim.Adam(params, lr=lr)

    x_init_d, z_init_d = x_init.detach(), z_init.detach()
    tau_d, gain_d = tau_scale.detach(), gain_scale.detach()
    t_weights = torch.ones((50, 1), device=u_mean.device, dtype=u_mean.dtype)
    t_weights[10:28, 0] = 3.0

    try:
        for _ in range(n_steps):
            opt.zero_grad()
            x0_curr = (-2.65 + 1.40 * torch.sigmoid(u_mean + u_delta)).expand(n_sz, -1)
            x_traj = model.integrate(x0_curr, x_init_d, z_init_d, tau_scale=tau_d)
            g_mult = torch.exp(torch.clamp(log_gain_mult, -1.5, 1.0))

            loss_rec = torch.tensor(0.0, device=u_mean.device)
            for s in range(n_sz):
                yh = g_mult * model.readout(x_traj[:, s, :], g_obs, gain_d[s]) + bias_delta
                yt = y_targets[s]
                w_mse = (t_weights * (yh - yt).pow(2)).mean()
                loss_rec = loss_rec + 0.65 * spatiotemporal_corr_loss(yh, yt) + 0.35 * w_mse
            loss_rec = loss_rec / n_sz

            loss_reg = 2.2 * u_delta.pow(2).mean() + 0.15 * u_delta.abs().mean() + 0.03 * (
                log_gain_mult.pow(2).mean() + bias_delta.pow(2).mean()
            )
            loss = loss_rec + loss_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.5)
            opt.step()

        with torch.no_grad():
            x0_ref = (-2.65 + 1.40 * torch.sigmoid(u_mean + u_delta))[0].detach()
            x_tr_fin = model.integrate(x0_ref.unsqueeze(0), x_init_d[:1], z_init_d[:1], tau_scale=tau_d[:1])
            g_mult = torch.exp(torch.clamp(log_gain_mult, -1.5, 1.0))
            y_hat_ref0 = (g_mult * model.readout(x_tr_fin[:, 0, :], g_obs, gain_d[0]) + bias_delta).detach()
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(orig_reqs[n])

    return x0_ref.cpu(), x0_amort.cpu(), y_hat_ref0.cpu(), y_hat_amort0.cpu()


def fit_pure_vep_patient_multisz(
    seizure_envs: list[torch.Tensor],
    g_obs: torch.Tensor,
    w_norm: torch.Tensor,
    n_steps: int = 35,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    n_reg = w_norm.shape[0]
    n_sz = len(seizure_envs)
    if g_obs.shape[0] == 0 or seizure_envs[0].shape[0] == 0:
        return torch.full((n_reg,), -2.38), [torch.zeros((50, 0)) for _ in seizure_envs]

    deg = w_norm.sum(dim=1).unsqueeze(0)
    w_t = w_norm.t()
    x0_param = nn.Parameter(torch.full((1, n_reg), -2.22))
    gain_raw = nn.Parameter(torch.tensor(2.0))
    bias = nn.Parameter(torch.tensor(0.0))
    opt = torch.optim.Adam([x0_param, gain_raw, bias], lr=0.075)

    x_init = torch.full((n_sz, n_reg), X_PREICTAL_START)
    z_init = torch.full((n_sz, n_reg), Z_PREICTAL_START)
    y0 = torch.cat([x_init, z_init], dim=-1)
    y_targets = [downsample_target(e, target_t=50) for e in seizure_envs]

    def rhs(state: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(state[..., :n_reg], -2.2, 2.2)
        z = torch.clamp(state[..., n_reg:], -6.0, 10.0)
        wx = torch.matmul(x, w_t)
        diff_c = wx - deg * x
        dx = -x.pow(3) - 2.0 * x.pow(2) + 1.0 - z + 3.1
        dz = (4.0 * (x - x0_param.expand(n_sz, -1)) - z - 2.5 * diff_c) / 22.5
        return torch.cat([dx, dz], dim=-1)

    y_hats: list[torch.Tensor] = []
    for _ in range(n_steps):
        opt.zero_grad()
        traj = rk2_midpoint_solve(rhs, y0, t_span=(0.0, 15.0), n_steps=49)
        x_tr = traj[..., :n_reg]
        loss_recon = torch.tensor(0.0)
        y_hats = []
        for s_idx in range(n_sz):
            act = ictal_readout_activation(x_tr[:, s_idx, :])
            yh = F.softplus(gain_raw) * torch.matmul(act, g_obs.t()) + bias
            y_hats.append(yh)
            loss_recon = loss_recon + 0.55 * spatiotemporal_corr_loss(yh, y_targets[s_idx]) + 0.45 * F.mse_loss(yh, y_targets[s_idx])
        loss_recon = loss_recon / n_sz
        loss_prior = 0.04 * F.mse_loss(x0_param, torch.full_like(x0_param, -2.35))
        loss = loss_recon + loss_prior
        loss.backward()
        torch.nn.utils.clip_grad_norm_([x0_param, gain_raw, bias], 2.0)
        opt.step()

    with torch.no_grad():
        return x0_param[0].detach().clone(), [yh.detach() for yh in y_hats]