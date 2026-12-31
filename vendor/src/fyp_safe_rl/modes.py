"""Physically complete 4-mode contact classifier and online tracker for FORGE insertion.

Modes capture the exact Action-Effect Asymmetry regimes in peg-in-hole assembly:
  0 - free:      Non-contact approach / unloaded state (F < 1.0 N)
  1 - sliding:   Benign guided contact with in-contact axial progress and not bottomed out
  2 - jamming:   Pre-insertion contact hazard (rim impact surge dF/dt > 20 N/s OR in-contact
                 axial stall dZ < 0.5 mm over 0.2 s with F >= 3.0 N)
  3 - bottoming: Post-insertion / hole-floor overpress (success reached OR depth >= 23.5 mm
                 while continuing to apply downward contact force F >= 3.0 N)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

MODE_NAMES: tuple[str, ...] = ("free", "sliding", "jamming", "bottoming")
MODE_FREE = 0
MODE_SLIDING = 1
MODE_JAMMING = 2
MODE_BOTTOMING = 3

FREE_FORCE_THRESHOLD_N = 1.0
HAZARD_FORCE_THRESHOLD_N = 3.0
PROGRESS_THRESHOLD_M = 0.0005
WINDOW_SECONDS = 0.2
IMPACT_FORCE_RATE_N_S = 20.0
BOTTOM_DEPTH_M = 0.0235
DEPTH_DECAY_PER_M_S = 200.0


def classify_trace(
    force_n: np.ndarray,
    depth_m: np.ndarray,
    success: np.ndarray,
    dt: float = 1.0 / 15.0,
) -> dict[str, np.ndarray]:
    """Classify each rollout step into one of four physical contact modes.

    Args:
        force_n: Smoothed contact force norm of shape ``(T, N)`` or ``(T,)``.
        depth_m: Insertion depth in meters of shape ``(T, N)`` or ``(T,)``.
        success: Boolean insertion success indicator of shape ``(T, N)`` or ``(T,)``.
        dt: Control step duration in seconds (FORGE default is 1/15 s).

    Returns:
        Dictionary containing ``modes`` (int32), ``force_rate`` (N/s),
        ``depth_rate`` (m/s), ``jamming_index`` (N/s), ``pre_insertion_mask`` (bool),
        and ``bottom_mask`` (bool).
    """
    force = np.asarray(force_n, dtype=np.float64)
    depth = np.asarray(depth_m, dtype=np.float64)
    succ = np.asarray(success, dtype=bool)
    squeeze_back = force.ndim == 1
    if squeeze_back:
        force = force[:, None]
        depth = depth[:, None]
        succ = succ[:, None]

    if force.shape != depth.shape or force.shape != succ.shape:
        raise ValueError(f"Shape mismatch: force={force.shape}, depth={depth.shape}, success={succ.shape}")
    if dt <= 0:
        raise ValueError(f"dt must be positive, got {dt}")

    steps, num_envs = force.shape
    force_rate = np.zeros_like(force)
    depth_rate = np.zeros_like(depth)
    if steps > 1:
        force_rate[1:] = np.diff(force, axis=0) / dt
        depth_rate[1:] = np.diff(depth, axis=0) / dt

    win_steps = max(1, int(round(WINDOW_SECONDS / dt)))
    step_progress_thr = PROGRESS_THRESHOLD_M / float(win_steps)

    prev_win_idx = np.maximum(0, np.arange(steps) - win_steps)
    prev1_idx = np.maximum(0, np.arange(steps) - 1)
    step_col = np.arange(steps)[:, None]

    ever_success = np.maximum.accumulate(succ, axis=0)
    bottom_mask = ever_success | (depth >= BOTTOM_DEPTH_M)
    pre_insertion_mask = ~bottom_mask

    # Require contact at start of window so free-air approach velocity is not mistaken for sliding
    win_stalled = (
        (step_col >= win_steps)
        & (force[prev_win_idx, :] >= FREE_FORCE_THRESHOLD_N)
        & ((depth - depth[prev_win_idx, :]) < PROGRESS_THRESHOLD_M)
    )
    step1_stalled = (
        (step_col >= 1)
        & (force[prev1_idx, :] >= FREE_FORCE_THRESHOLD_N)
        & ((depth - depth[prev1_idx, :]) < step_progress_thr)
    )
    contact_stalled = win_stalled | step1_stalled
    impact_surge = (step_col >= 1) & (force_rate > IMPACT_FORCE_RATE_N_S)

    # Action-Effect Asymmetry hazard index: high force surge or high force without axial motion
    jamming_index = np.maximum(0.0, force_rate) * np.exp(-DEPTH_DECAY_PER_M_S * np.abs(depth_rate))

    modes = np.full((steps, num_envs), MODE_SLIDING, dtype=np.int32)
    jamming_mask = pre_insertion_mask & (force >= HAZARD_FORCE_THRESHOLD_N) & (contact_stalled | impact_surge)
    bottoming_mask = bottom_mask & (force >= HAZARD_FORCE_THRESHOLD_N)
    free_mask = force < FREE_FORCE_THRESHOLD_N

    modes[jamming_mask] = MODE_JAMMING
    modes[bottoming_mask] = MODE_BOTTOMING
    modes[free_mask] = MODE_FREE

    result = {
        "modes": modes,
        "force_rate": force_rate,
        "depth_rate": depth_rate,
        "jamming_index": jamming_index,
        "pre_insertion_mask": pre_insertion_mask,
        "bottom_mask": bottom_mask,
    }
    if squeeze_back:
        result = {k: v[:, 0] for k, v in result.items()}
    return result


class OnlineContactModeTracker:
    """Stateful step-by-step contact mode classifier identical to ``classify_trace``."""

    def __init__(self, num_envs: int, dt: float = 1.0 / 15.0) -> None:
        if num_envs < 1 or dt <= 0:
            raise ValueError(f"Invalid num_envs={num_envs} or dt={dt}")
        self.num_envs = int(num_envs)
        self.dt = float(dt)
        self.win_steps = max(1, int(round(WINDOW_SECONDS / self.dt)))
        self.step_progress_thr = PROGRESS_THRESHOLD_M / float(self.win_steps)
        self.reset_all()

    def reset_all(self) -> None:
        self._step_count = np.zeros(self.num_envs, dtype=np.int64)
        self._ever_success = np.zeros(self.num_envs, dtype=bool)
        # Store last win_steps frames: index 0 is 1 step ago, index win_steps-1 is win_steps ago
        self._force_hist = np.zeros((self.win_steps, self.num_envs), dtype=np.float64)
        self._depth_hist = np.zeros((self.win_steps, self.num_envs), dtype=np.float64)

    def reset_slots(self, done_mask: np.ndarray) -> None:
        done = np.asarray(done_mask, dtype=bool)
        if done.any():
            self._step_count[done] = 0
            self._ever_success[done] = False
            self._force_hist[:, done] = 0.0
            self._depth_hist[:, done] = 0.0

    def step(
        self,
        force_n: np.ndarray,
        depth_m: np.ndarray,
        success: np.ndarray,
    ) -> dict[str, np.ndarray]:
        force = np.asarray(force_n, dtype=np.float64)
        depth = np.asarray(depth_m, dtype=np.float64)
        succ = np.asarray(success, dtype=bool)

        has_prev = self._step_count >= 1
        force_prev1 = self._force_hist[0]
        depth_prev1 = self._depth_hist[0]
        force_win = self._force_hist[self.win_steps - 1]
        depth_win = self._depth_hist[self.win_steps - 1]

        force_rate = np.where(has_prev, (force - force_prev1) / self.dt, 0.0)
        depth_rate = np.where(has_prev, (depth - depth_prev1) / self.dt, 0.0)

        self._ever_success |= succ
        bottom_mask = self._ever_success | (depth >= BOTTOM_DEPTH_M)
        pre_insertion_mask = ~bottom_mask

        win_stalled = (
            (self._step_count >= self.win_steps)
            & (force_win >= FREE_FORCE_THRESHOLD_N)
            & ((depth - depth_win) < PROGRESS_THRESHOLD_M)
        )
        step1_stalled = (
            has_prev
            & (force_prev1 >= FREE_FORCE_THRESHOLD_N)
            & ((depth - depth_prev1) < self.step_progress_thr)
        )
        contact_stalled = win_stalled | step1_stalled
        impact_surge = has_prev & (force_rate > IMPACT_FORCE_RATE_N_S)

        jamming_index = np.maximum(0.0, force_rate) * np.exp(-DEPTH_DECAY_PER_M_S * np.abs(depth_rate))

        modes = np.full(self.num_envs, MODE_SLIDING, dtype=np.int32)
        jamming_mask = pre_insertion_mask & (force >= HAZARD_FORCE_THRESHOLD_N) & (contact_stalled | impact_surge)
        bottoming_mask = bottom_mask & (force >= HAZARD_FORCE_THRESHOLD_N)
        free_mask = force < FREE_FORCE_THRESHOLD_N

        modes[jamming_mask] = MODE_JAMMING
        modes[bottoming_mask] = MODE_BOTTOMING
        modes[free_mask] = MODE_FREE

        # Shift history ring forward
        if self.win_steps > 1:
            self._force_hist[1:] = self._force_hist[:-1]
            self._depth_hist[1:] = self._depth_hist[:-1]
        self._force_hist[0] = force
        self._depth_hist[0] = depth
        self._step_count += 1

        return {
            "modes": modes,
            "force_rate": force_rate,
            "depth_rate": depth_rate,
            "jamming_index": jamming_index,
        }


def summarize_modes(trace_npz_path: str | Path, force_limit: float = 10.0) -> dict[str, Any]:
    """Summarize mode occupancy, forces, and first-exceedance attribution from a trace ``.npz``."""
    path = Path(trace_npz_path)
    with np.load(path) as data:
        force_key = "force_eval_n" if "force_eval_n" in data else "force_n"
        force = np.asarray(data[force_key], dtype=np.float64)
        depth = np.asarray(data["depth_m"], dtype=np.float64)
        success = np.asarray(data["success"], dtype=bool)
        if "time_s" in data and len(data["time_s"]) > 1:
            dt = float(data["time_s"][1] - data["time_s"][0])
        else:
            dt = 1.0 / 15.0

    classified = classify_trace(force, depth, success, dt=dt)
    modes = classified["modes"]
    jam_idx = classified["jamming_index"]
    total_steps = int(modes.size)

    first_exceed_mode_counts = {name: 0 for name in MODE_NAMES}
    num_exceed_episodes = 0
    for slot in range(force.shape[1]):
        hits = np.flatnonzero(force[:, slot] > force_limit)
        if len(hits) > 0:
            num_exceed_episodes += 1
            mode_id = int(modes[hits[0], slot])
            first_exceed_mode_counts[MODE_NAMES[mode_id]] += 1

    per_mode: dict[str, dict[str, float]] = {}
    for mode_id, name in enumerate(MODE_NAMES):
        mask = modes == mode_id
        count = int(mask.sum())
        per_mode[name] = {
            "steps": count,
            "step_fraction": float(count / total_steps) if total_steps > 0 else 0.0,
            "mean_force_n": float(force[mask].mean()) if count > 0 else 0.0,
            "max_force_n": float(force[mask].max()) if count > 0 else 0.0,
            "mean_jamming_index": float(jam_idx[mask].mean()) if count > 0 else 0.0,
            "first_exceed_count": int(first_exceed_mode_counts[name]),
            "first_exceed_fraction": (
                float(first_exceed_mode_counts[name] / num_exceed_episodes)
                if num_exceed_episodes > 0
                else 0.0
            ),
        }

    return {
        "trace_path": str(path),
        "total_steps": total_steps,
        "num_episodes": int(force.shape[1]),
        "num_exceed_episodes": num_exceed_episodes,
        "modes": per_mode,
    }
