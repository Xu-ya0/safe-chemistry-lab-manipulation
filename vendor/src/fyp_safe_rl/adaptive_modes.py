"""Causal contact states for the four V1 cost/verification channels."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Profile:
    limit: float
    stroke: float
    dt: float
    surface: float = 0.0
    approach_speed: float = 0.0

    @classmethod
    def from_demos(cls, demos, dt=1 / 60):
        # Both LabUtopia loggers store pre-action tip force and object travel.
        demos = list(demos)
        # Relative x in native observation units, positive toward the contact plane.
        first = [np.flatnonzero(a[:, 7] > 0.1)[0] for a in demos]
        if min(first) < 2:
            raise ValueError("need pre-contact observations")
        surface = np.median([a[i, 0] for a, i in zip(demos, first)])
        speed = np.median(
            [(a[i - 1, 0] - a[i - 2, 0]) / dt for a, i in zip(demos, first)]
        )
        p = np.array([(a[:, 7].max(), a[:, 9].max()) for a in demos])
        return cls(
            float(np.median(p[:, 0])),
            float(np.quantile(p[:, 1], 0.1)),
            dt,
            float(surface),
            float(speed),
        )


class AdaptiveModes:
    def __init__(self, num_envs, profile):
        self.num_envs = num_envs
        self.p = profile
        if num_envs < 1 or not all(
            np.isfinite(x) and x > 0
            for x in (profile.limit, profile.stroke, profile.dt)
        ):
            raise ValueError("invalid profile")
        self.window = max(1, round(0.10 / profile.dt))
        self.reset_all()

    def reset_all(self):
        n = self.num_envs
        self.history = np.zeros((self.window, n))
        self.age = np.zeros(n, int)
        self.pos = np.full(n, np.nan)
        self.prev = np.zeros(n)
        self.modes = np.zeros(n, np.int32)

    def reset_slots(self, done_mask):
        done = np.asarray(done_mask, bool)
        if done.shape != (self.num_envs,):
            raise ValueError("bad reset mask")
        self.age[done] = self.prev[done] = self.modes[done] = 0
        self.history[:, done] = 0
        self.pos[done] = np.nan

    def step(self, force_n, depth_m, success=None, *, relative_x=None):
        # Do not use a success flag, future max force, or a command not yet taken.
        f, x = [np.asarray(v, float) for v in (force_n, depth_m)]
        if (
            any(v.shape != (self.num_envs,) or not np.isfinite(v).all() for v in (f, x))
            or (f < 0).any()
        ):
            raise ValueError("bad sensor sample")
        p = self.p
        near = np.zeros(self.num_envs, bool)
        fast = near.copy()
        if relative_x is not None:
            pos = np.asarray(relative_x, float)
            if (
                pos.shape != f.shape
                or not np.isfinite(pos).all()
                or p.approach_speed <= 0
            ):
                raise ValueError("bad approach input or calibration")
            speed_x = (pos - self.pos) / p.dt
            gap = p.surface - pos
            near = (
                (gap > 0)
                & (gap <= speed_x * 0.1)
                & (speed_x > 0)
                & (self.age == 0)
                & (f <= 0.1)
            )
            fast = near & (speed_x > p.approach_speed)
            self.pos = pos.copy()
        else:
            self.pos.fill(np.nan)
        load = f / p.limit
        active = load >= np.where(self.age > 0, 0.015, 0.035)
        rate = (f - self.prev) / p.dt
        speed = np.where(self.age > 0, (x - self.history[-1]) / p.dt, 0.0)
        advance = (x - self.history[0]) / p.stroke
        stall = (self.age >= self.window) & (advance < 0.01)
        # A hard impact bypasses dwell; hysteresis avoids chattering in release.
        impact = (rate / p.limit > 3) & (load >= 0.30)
        hazard = (load >= 0.85) | impact | (stall & (load >= 0.2))
        hazard |= (self.modes == 2) & (load > 0.15) & (speed / p.stroke < 0.10)
        terminal = (
            (x / p.stroke >= np.where(self.modes == 3, 0.88, 0.94))
            & (load >= 0.08)
            & (stall | (load >= 0.85))
        )
        mode = np.select([~active, terminal, hazard], [0, 3, 2], default=1).astype(
            np.int32
        )
        self.history[:-1] = self.history[1:]
        self.history[-1] = x
        self.age = np.where(active, self.age + 1, 0)
        self.modes = mode.copy()
        self.prev = f.copy()
        return dict(
            modes=mode,
            approaching=near,
            fast_approach=fast,
            force_rate=rate,
            depth_rate=speed,
            jamming_index=np.maximum(rate, 0) * np.exp(-abs(speed) / p.stroke),
        )
