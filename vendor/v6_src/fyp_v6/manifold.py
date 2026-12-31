"""Legal-observation contact models and position compliance, in metres and newtons."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

MODES = ("free", "sliding", "jamming", "bottoming")
# FORGE exposes the incoming child-joint wrench without rotating its force axes.
# The audit established the dominant inward signs in the upright insertion chart.
INWARD_FORCE_AXES = (1., -1., -1.)
FRACTIONS = (1.0, .5, .25, .1, 0., -.08)


def dot(a, b):
    return (a * b).sum(dim=-1)


def unit(vector):
    return vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def inward_force(force):
    return force * force.new_tensor(INWARD_FORCE_AXES)


def smooth_gate(load, start, end):
    x = ((load - start) / (end - start)).clamp(0, 1)
    return x.square() * (3 - 2 * x)


def projectors(normal):
    perpendicular = normal[..., :, None] * normal[..., None, :]
    return torch.eye(3, device=normal.device, dtype=normal.dtype) - perpendicular, perpendicular


class FrozenCost:
    """Forward pass of the frozen V4 dual 88→64→64→1 tanh critic."""

    def __init__(self, path, device):
        weights = torch.load(path, map_location=device, weights_only=True)["cost_critic"]
        self.heads = [
            [(weights[f"critic_{head}.{i}.weight"], weights[f"critic_{head}.{i}.bias"])
             for i in (0, 2, 4)]
            for head in (0, 1)
        ]

    def __call__(self, obs):
        heads = []
        for first, second, output in self.heads:
            hidden = F.linear(obs, *first).tanh()
            hidden = F.linear(hidden, *second).tanh()
            heads.append(F.linear(hidden, *output).squeeze(-1))
        return tuple(heads)


@dataclass
class Contact:
    normal: torch.Tensor
    load: torch.Tensor
    trend: torch.Tensor
    mode: torch.Tensor
    activation: torch.Tensor


class ContactModeTracker:
    """Causal four-chart proxy with a force-aligned kinematic deficit."""

    def __init__(self):
        self.force = None
        self.position = None
        self.command = None
        self.inserted = None

    def update(self, raw):
        position, force = raw[:, :3], raw[:, 13:16]
        if self.force is None:
            self.force = force * .35
            self.position = position
            self.command = torch.zeros_like(position)
            self.inserted = torch.zeros_like(raw[:, 16], dtype=torch.bool)
        previous = self.force.norm(dim=-1)
        self.force = self.force.lerp(force, .48)
        load = self.force.norm(dim=-1)
        activation = smooth_gate(load, 2.0, 4.0)
        movement = position - self.position
        self.position = position
        inward = unit(inward_force(self.force))
        command_direction = unit(self.command)
        expected = self.command.norm(dim=-1).clamp_max(.003)
        deficit = expected[:, None] * command_direction - movement
        stalled = (dot(deficit, command_direction) / .003).clamp(0., 1.)
        deficit_direction = unit(deficit)
        alignment = dot(inward, deficit_direction).clamp_min(0.)
        normal = unit(inward + (.24 * alignment * stalled)[:, None] * deficit_direction)
        trend = (load - previous).clamp(-4., 4.)
        self.inserted = self.inserted | ((raw[:, 23] > .2) & (position[:, 2] < .026) & (load > 2.5))
        jam = (load >= 3.5) & ((movement[:, 2] > -.00045) | (trend > 1.5))
        bottom = (load >= 3.) & (self.inserted | (position[:, 2] < .004))
        mode = torch.where(jam, 2, (load >= 2.).long())
        mode = torch.where(bottom, 3, mode)
        return Contact(normal, load, trend, mode, activation)


@dataclass
class Decision:
    displacement: torch.Tensor
    intervened: torch.Tensor
    nominal_risk: torch.Tensor
    applied_risk: torch.Tensor
    barrier: torch.Tensor


def verify_candidates(displacement, contact, barrier):
    """Keep tangent progress unless every standard safe-set candidate fails at a lateral stall."""
    normal = contact.normal
    push = dot(displacement, normal)
    into = push.clamp_min(0.)
    fractions = displacement.new_tensor(FRACTIONS)
    scales = 1. - contact.activation[:, None] * (1. - fractions[None, :])
    candidates = displacement[:, None, :] + (
        (scales - 1.) * into[:, None]
    )[..., None] * normal[:, None, :]

    lateral = normal.clone()
    lateral[:, 2] = 0.
    # Prefer the tangent direction away from the wall; project gentle -Z preload
    # into the tangent plane too, so neither offset adds normal penetration.
    lateral_escape = -unit(lateral)
    lateral_escape = unit(lateral_escape - dot(lateral_escape, normal)[:, None] * normal)
    down = torch.zeros_like(normal)
    down[:, 2] = -1.
    down = down - dot(down, normal)[:, None] * normal
    offsets = contact.activation[:, None, None] * (
        displacement.new_tensor((.00065, .0013))[None, :, None] * lateral_escape[:, None, :]
        + .0003 * down[:, None, :]
    )
    micro = candidates[:, -2:-1, :] + offsets
    candidates = torch.cat((candidates, micro), dim=1)

    lateral_stall = (contact.mode == 2) & ((lateral.norm(dim=-1) * contact.load) >= 3.)
    base = contact.load + .18 * contact.trend.relu()
    risk = (base[:, None] + 125. * dot(candidates, normal[:, None, :])).clamp_min(0.)
    # A tangential escape predicts unloading at a lateral rim stall.
    risk[:, -2:] -= contact.activation[:, None] * displacement.new_tensor((.20, .42))
    eligible = (contact.activation > 0.) & ((push > 0.) | (contact.mode >= 2))
    standard = torch.arange(candidates.shape[1], device=normal.device) < len(FRACTIONS)
    valid = standard[None, :] | lateral_stall[:, None]
    safe = (risk <= barrier[:, None]) & valid
    closest = safe.long().argmax(dim=-1)
    fallback = risk.masked_fill(~valid, torch.inf).argmin(dim=-1)
    choice = torch.where(safe.any(dim=-1), closest, fallback)
    choice = torch.where(eligible, choice, 0)
    slot = torch.arange(len(displacement), device=normal.device)
    corrected = candidates[slot, choice]
    corrected = torch.where((choice != 0)[:, None], corrected, displacement)
    return Decision(corrected, (corrected != displacement).any(dim=-1),
                    risk[:, 0], risk[slot, choice], barrier)


class ManifoldVerifier:
    def __init__(self, critic, sigma):
        self.critic = critic
        self.sigma = sigma

    def verify(self, raw, features, displacement, contact):
        lo, hi = self.critic(torch.cat((features, raw), dim=-1))
        sigma = self.sigma[contact.mode]
        value = torch.minimum(lo, hi).lerp(torch.maximum(lo, hi), sigma)
        barrier = (raw[:, 16].clamp_max(10.) - .32 - .24 * sigma
                   - .13 * (contact.mode >= 2) - .16 * (value.clamp_min(0.) / .35).tanh())
        return verify_candidates(displacement, contact, barrier)


def isotropic_target(raw, displacement, scalar_load):
    """Vertical hold/retraction driven by scalar force only."""
    barrier = raw[:, 16].clamp_max(10.) - .60
    gate = smooth_gate(scalar_load, barrier - 1.6, barrier + .4)
    z = displacement[:, 2]
    replacement = z + gate * ((-z).relu() + .00028)
    corrected = displacement.clone()
    corrected[:, 2] = torch.where((z < 0.) & (gate > 0.), replacement, z)
    return Decision(corrected, corrected[:, 2] != z, scalar_load, scalar_load, barrier)


class IsotropicServo:
    def __init__(self, load, barrier):
        self.load = load
        self.barrier = barrier

    def project(self, force):
        load = (force.square().sum(dim=-1) - 3.).clamp_min(0.).sqrt()
        self.load = self.load.lerp(load, .58)
        gain = 1. - .60 * smooth_gate(self.load, self.barrier - 1.5, self.barrier + 1.)
        identity = torch.eye(3, device=force.device, dtype=force.dtype)
        return gain[:, None, None] * identity, gain < 1.


class ManifoldServo:
    def __init__(self, force, normal, barrier):
        self.force = force
        self.normal = normal
        self.barrier = barrier

    def project(self, force, target_error):
        self.force = self.force.lerp(force, .56)
        load = self.force.norm(dim=-1)
        measured_normal = unit(inward_force(self.force))
        normal = unit(measured_normal + .16 * self.normal)
        into = dot(target_error, normal) > .00045
        attenuation = .46 * smooth_gate(load, self.barrier - 1.05, self.barrier + .8) * into
        _, perpendicular = projectors(normal)
        identity = torch.eye(3, device=force.device, dtype=force.dtype)
        return identity - attenuation[:, None, None] * perpendicular, attenuation > 0.
