"""Standalone torch backend for Our-V1, independent of OmniSafe's environment registrations."""
from __future__ import annotations
import math
import sys
from pathlib import Path
from typing import Callable
import numpy as np
import torch
_VENDOR_SRC = str(Path(__file__).resolve().parent / 'vendor' / 'src')
if _VENDOR_SRC not in sys.path:
    sys.path.insert(0, _VENDOR_SRC)
from fyp_safe_rl.modes import MODE_NAMES
class VCritic(torch.nn.Module):
    """State dict compatible with OmniSafe VCritic's two tanh branches."""
    def __init__(self,obs_space,act_space,hidden_sizes,activation,weight_initialization_mode,num_critics):
        super().__init__()
        assert activation=='tanh' and num_critics==2
        self.net_lst=[]
        for i in range(2):
            layers=[]
            d=obs_space.shape[0]
            for h in hidden_sizes:
                layers.extend([torch.nn.Linear(d,h),torch.nn.Tanh()])
                d=h
            layers.append(torch.nn.Linear(d,1))
            net=torch.nn.Sequential(*layers)
            self.add_module(f'critic_{i}',net)
            self.net_lst.append(net)
# Asymmetric discrepancy penalty weights (w_under, w_over) per contact mode:
#   free (0) / sliding (1): penalize overestimation to avoid frozen conservative deadlock
#   jamming (2) / bottoming (3): penalize underestimation heavily to close safety blind spots
MODE_ASYM_WEIGHTS: dict[int, tuple[float, float]] = {
    0: (1.0, 2.0),
    1: (1.0, 2.5),
    2: (4.0, 0.5),
    3: (2.5, 1.0),
}


class ModeSynthesisController:
    """Meta-controller adapting per-mode pessimism (sigma_m) and physical anchoring (lambda_m)."""

    def __init__(self, init_sigma: float = 0.5, init_lam: float = 0.1) -> None:
        self.sigma = torch.full((len(MODE_NAMES),), float(init_sigma), dtype=torch.float32)
        self.lam = torch.full((len(MODE_NAMES),), float(init_lam), dtype=torch.float32)

    def synthesize(
        self,
        v1: torch.Tensor,
        v2: torch.Tensor,
        state_mode: torch.Tensor,
    ) -> torch.Tensor:
        """Blend dual critic heads per state contact mode."""
        v_min = torch.minimum(v1, v2)
        v_max = torch.maximum(v1, v2)
        sig = self.sigma.to(v1.device)[state_mode.long()]
        return (1.0 - sig) * v_min + sig * v_max

    @torch.no_grad()
    def update_hyperparams(
        self,
        v1: torch.Tensor,
        v2: torch.Tensor,
        state_mode: torch.Tensor,
        mc_cost: torch.Tensor,
        short_phys_cost: torch.Tensor,
        step_lr: float = 0.35,
    ) -> dict[str, float]:
        """Outer meta-calibration minimizing mode-conditioned asymmetric discrepancy D_m."""
        y_ref = torch.maximum(mc_cost, short_phys_cost)
        v_min = torch.minimum(v1, v2)
        v_max = torch.maximum(v1, v2)
        grid = torch.linspace(0.05, 0.95, 91, device=v1.device)

        for m_id in range(len(MODE_NAMES)):
            mask = state_mode == m_id
            if int(mask.sum().item()) < 8:
                continue

            v_lo = v_min[mask, None]
            v_hi = v_max[mask, None]
            ref_m = y_ref[mask, None]

            v_pred = (1.0 - grid[None, :]) * v_lo + grid[None, :] * v_hi
            err = ref_m - v_pred
            w_u, w_o = MODE_ASYM_WEIGHTS[m_id]
            disc = (
                w_u * torch.relu(err).square() + w_o * torch.relu(-err).square()
            ).mean(dim=0) + 0.02 * (grid - self.sigma[m_id].to(v1.device)).square()

            best_s = float(grid[torch.argmin(disc)].item())
            new_s = (1.0 - step_lr) * float(self.sigma[m_id].item()) + step_lr * best_s
            self.sigma[m_id] = float(np.clip(new_s, 0.05, 0.95))

            cur_s = float(self.sigma[m_id].item())
            cur_v = (1.0 - cur_s) * v_min[mask] + cur_s * v_max[mask]
            mean_under = max(0.0, float((y_ref[mask] - cur_v).mean().item()))
            mean_ref = float(y_ref[mask].mean().item()) + 0.05
            self.lam[m_id] = float(np.clip(0.5 * (mean_under / mean_ref), 0.0, 0.40))

        synth_v = self.synthesize(v1, v2, state_mode)
        mc_residual = mc_cost - synth_v

        stats: dict[str, float] = {}
        for m_id, m_name in enumerate(MODE_NAMES):
            stats[f"sigma_{m_name}"] = float(self.sigma[m_id].item())
            stats[f"lambda_{m_name}"] = float(self.lam[m_id].item())
            m_mask = state_mode == m_id
            stats[f"synth_mc_bias_{m_name}"] = (
                float(mc_residual[m_mask].mean().item()) if int(m_mask.sum().item()) > 0 else 0.0
            )
        return stats


class DualSynthesisCostCritic(VCritic):
    """Two-headed VCritic whose inference output is synthesized per contact mode."""

    def __init__(
        self,
        obs_space: OmnisafeSpace,
        act_space: OmnisafeSpace,
        hidden_sizes: list[int],
        activation: Activation = "relu",
        weight_initialization_mode: InitFunction = "kaiming_uniform",
        controller: ModeSynthesisController | None = None,
        mode_provider: Callable[[], torch.Tensor | None] | None = None,
    ) -> None:
        super().__init__(
            obs_space=obs_space,
            act_space=act_space,
            hidden_sizes=hidden_sizes,
            activation=activation,
            weight_initialization_mode=weight_initialization_mode,
            num_critics=2,
        )
        self.controller = controller if controller is not None else ModeSynthesisController()
        self._mode_provider = mode_provider

    def forward_dual(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v1 = torch.squeeze(self.net_lst[0](obs), -1)
        v2 = torch.squeeze(self.net_lst[1](obs), -1)
        return v1, v2

    def forward(self, obs: torch.Tensor) -> list[torch.Tensor]:
        v1, v2 = self.forward_dual(obs)
        if obs.ndim >= 2 and self._mode_provider is not None:
            modes = self._mode_provider()
            if modes is not None and len(modes) == obs.shape[0]:
                return [self.controller.synthesize(v1, v2, modes)]
        v_min = torch.minimum(v1, v2)
        v_max = torch.maximum(v1, v2)
        s_bar = self.controller.sigma.mean().to(obs.device)
        return [(1.0 - s_bar) * v_min + s_bar * v_max]


def compute_synthesis_critic_loss(
    critic: DualSynthesisCostCritic,
    obs: torch.Tensor,
    target_vc: torch.Tensor,
    short_phys: torch.Tensor,
    state_mode: torch.Tensor,
    critic_norm_coef: float = 0.0,
) -> torch.Tensor:
    """Mode-adaptive asymmetric expectile synthesis loss for DualSynthesisCostCritic."""
    v1, v2 = critic.forward_dual(obs)
    sig = critic.controller.sigma.to(obs.device)[state_mode.long()].detach()
    lam = critic.controller.lam.to(obs.device)[state_mode.long()].detach()

    y_synth = (1.0 - lam) * target_vc + lam * torch.maximum(target_vc, short_phys)

    tau1 = 0.50 - 0.15 * (1.0 - sig)
    tau2 = 0.50 + 0.40 * sig

    u1 = y_synth - v1
    w1 = torch.where(u1 >= 0.0, tau1, 1.0 - tau1)
    loss1 = (w1 * u1.square()).mean()

    u2 = y_synth - v2
    w2 = torch.where(u2 >= 0.0, tau2, 1.0 - tau2)
    loss2 = (w2 * u2.square()).mean()

    loss = loss1 + loss2
    if critic_norm_coef > 0.0:
        for param in critic.parameters():
            loss = loss + param.pow(2).sum() * float(critic_norm_coef)
    return loss
def qp_step(x, p, q, r, s, c, delta):
    """Solve max g·d subject to c + b·d <= 0 and d·H·d <= 2 delta.

    x = H^-1 g, p = H^-1 b, and r = +g·p. If the half-space is
    unreachable, minimize b·d within the trust region.
    """
    radius = 2 * delta
    eps = 1e-14
    if q > eps:
        alpha = math.sqrt(radius / q)
        if c + alpha * r <= 0 or s <= eps:
            return alpha * x, 1 / alpha, 0.0
    elif c <= 0 or s <= eps:
        return torch.zeros_like(x), 0.0, 0.0

    room = radius - c * c / s
    if room < 0:
        alpha = math.sqrt(radius / s)
        return -alpha * p, 0.0, alpha
    tangent_norm = max(0.0, q - r * r / s)
    center = -(c / s) * p
    if tangent_norm <= eps or room <= eps:
        return center, 0.0, max(0.0, r / s)
    lam = math.sqrt(tangent_norm / room)
    tangent = x - (r / s) * p
    return center + tangent / lam, lam, max(0.0, (lam * c + r) / s)


