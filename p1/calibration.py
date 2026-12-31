"""Calibrate on legacy expert records only. Run from project root with python -m p1.calibration."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERT = HERE.parents[1] / 'Our-V1-VisualDP' / 'formal'
SCENES = ('close_drawer', 'press')
DT, H = 1 / 60, 12


def snapshot_state(state):
    """Call before controller.step(state). Keep camera data shared, own the measured pose."""
    return {**state, 'object_position': np.array(state['object_position'], copy=True)}


def legacy_press_x(raw_x):
    """Undo only the known legacy PressController mutations of target_position[0].

    Expert logging ran after forward(). In metres, the recorded TCP minus target
    includes +.20 in phase 0 and -.04 in phase 2. Startup and done are unmodified.
    Reject newly collected or different traces instead of correcting them twice.
    """
    x = np.array(raw_x, dtype=float, copy=True)
    jumps = [0, 200, 211, 411]
    if x.shape != (413,) or not np.allclose(
        np.diff(x)[jumps], [.20, -.20, -.04, .04], atol=.005, rtol=0
    ):
        raise ValueError('unexpected legacy press phase transitions')
    x[1:201] -= .20
    x[212:412] += .04
    if not np.all(np.abs(np.diff(x)) < .02):
        raise ValueError('discontinuous corrected expert trajectory')
    return x


def contact(task, episode):
    if task not in SCENES or episode not in range(100):
        raise ValueError('unknown expert episode')
    path = EXPERT / task / f'ep{episode:04d}.npz'
    with np.load(path, allow_pickle=False) as record:
        trace = record['trace']
    if trace.ndim != 2 or trace.shape[1] != 5 or not np.isfinite(trace).all():
        raise ValueError(f'invalid expert trace {path}')
    force, x = trace[:, 0], trace[:, 2]
    if task == 'press':
        x = legacy_press_x(x)
    k = int(np.argmax(force > .5))
    if k <= H + 1 or k + H > len(force) or (task == 'press' and not 216 <= k <= 412 - H):
        raise ValueError(f'invalid first contact window {path}')
    return -x[k], (x[k-1] - x[k-4]) / (3 * DT), force[k:k+H].max()


def build(task):
    offsets, speeds, peaks = np.asarray([contact(task, i) for i in range(80)]).T
    offset = float(np.median(offsets))
    gain = float(np.quantile(peaks / np.maximum(.03, speeds), .9))
    if not (0 < offset < .2 and 1 < gain < 300):
        raise ValueError(f'implausible calibration for {task}')
    # Holdout is read only after fitting. Coverage measures the impact envelope.
    _, v, f = np.asarray([contact(task, i) for i in range(80, 100)]).T
    return dict(scene=task, train_ids=[0, 79], offset_m=offset, gain_Ns_m=gain,
                holdout_coverage=float(np.mean(gain * v >= f)), holdout_n=len(f))


if __name__ == '__main__':
    profiles = {t: build(t) for t in SCENES}
    with (HERE / 'profiles.json').open('x', encoding='utf-8') as out:
        json.dump(profiles, out, indent=2, allow_nan=False)
        out.write('\n')
