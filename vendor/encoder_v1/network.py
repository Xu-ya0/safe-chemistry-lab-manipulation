"""Shared causal contact representation and action-conditioned short-horizon model."""

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
from data import TASKS, HERE, LIMIT, HORIZONS, HZ


def loadset(task, part):
    with np.load(HERE / "cache" / f"{task}_{part}.npz") as d:
        return dict(d)


def make_targets(task, r):
    # valid decision t predicts responses at t+1,...,t+h only.
    f = r["f"] / LIMIT[task]
    dx = r["dx"]
    N, T = f.shape
    live = np.maximum.accumulate(f, axis=1) <= 1
    risk = []
    peak = []
    move = []
    contact = []
    avail = []
    for h in HORIZONS[task]:
        y = np.lib.stride_tricks.sliding_window_view(
            np.pad(f, ((0, 0), (0, h))), h, axis=1
        )[:, 1:].max(-1)
        risk.append(y > 1)
        peak.append(np.log1p(y))
        move.append(np.clip((np.roll(dx, -h, axis=1) - dx) * (HZ[task] / h) * 5, -5, 5))
        contact.append(y > 0.1)
        avail.append(r["valid"] & (np.arange(T) < T - h))
    return {
        k: np.stack(v, -1).astype("f")
        for k, v in dict(
            risk=risk, peak=peak, move=move, contact=contact, avail=avail
        ).items()
    } | dict(live=live[:, :, None].astype("f"))


def stats(task):
    x = loadset(task, "train")["x"]
    mean = x.mean((0, 1), dtype=np.float64)
    std = x.std((0, 1), dtype=np.float64).clip(0.001)
    mean[-3:] = 0
    std[-3:] = 1
    return np.stack([mean, std]).astype("f")


class Encoder(nn.Module):
    def __init__(self, instant=False):
        super().__init__()
        self.instant = instant
        self.towers = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, 32), nn.SiLU()) for d in (4, 23, 11)]
        )
        self.combine = nn.Linear(96, 64)
        if not instant:
            self.temporal = nn.Conv1d(64, 64, 3)
            self.gru = nn.GRU(64, 64, 2, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(64, 32), nn.LayerNorm(32))

    def forward(self, x):
        parts = x.split([4, 23, 11], -1)
        h = F.silu(
            self.combine(torch.cat([l(a) for l, a in zip(self.towers, parts)], -1))
        )
        if not self.instant:
            y = self.temporal(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)
            h = self.gru(h + F.silu(y))[0] + h
        return self.readout(h)


class Model(nn.Module):
    def __init__(self, norm, variant="full"):
        super().__init__()
        self.variant = variant
        self.register_buffer("norm", torch.as_tensor(norm))
        self.encoder = Encoder(variant == "instant")
        self.head = nn.Sequential(
            nn.Linear(32 + 4 + 3, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 12 + 32),
        )

    def scale(self, x, k):
        return ((x - self.norm[k, 0]) / self.norm[k, 1]).clamp(-7, 7)

    def predict(self, z, u, task_code):
        if self.variant == "noaction":
            u = torch.zeros_like(u)
        return self.head(torch.cat([z, u, task_code], -1))

    def forward(self, x, u, k):
        z = self.encoder(self.scale(x, k))
        return self.predict(z, u, x[..., -3:]), z


def open_model(variant="full", device="cpu", seed=42):
    d = torch.load(
        HERE / "models" / f"{variant}_{seed}.pt", map_location="cpu", weights_only=True
    )
    net = Model(d["state"]["norm"], variant)
    net.load_state_dict(d["state"])
    return net.to(device).eval()
