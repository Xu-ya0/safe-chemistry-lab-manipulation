"""Shared input checks. Analysis may write only under p1/analysis/."""
from pathlib import Path
import csv
import json
import numpy as np
import torch

from p1.protocol import (ROOT, HERE, REPS, EVAL, BATCH, SCENES, ARMS, H, LIMIT,
                         CBF_ALPHA, DT, DELTA, BUDGET, folder, digest, seed_at)
from p1.actuation import command
from p1.report import lines, read, table, check

OUT = Path(__file__).resolve().parent
TAG = '5b5af2f9f66b024365cf875ab53d8ad07054e47e1d5c6ebdeab6989a178e4fa7'
# Franka joint limits from a P1 pending training checkpoint; verify the
# reproduced clamped commands against every executed trajectory, incl. gripper.
LO = torch.tensor([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -.0175, -2.8973, 0.])
HI = torch.tensor([2.8973, 1.7628, 2.8973, -.0698, 2.8973, 3.7525, 2.8973, .04])
MODELS = read(HERE / 'response.json')
PROFILES = read(HERE / 'profiles.json')


def csv_rows(p):
    with p.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def load_group(task, rep, arm):
    d = folder(rep, task, arm)
    ck = read(d / 'complete.json')
    check(digest(ROOT / 'manifest.json') == TAG, 'protocol ID')
    check(ck['identity'] == [task, arm, rep, TAG], 'run ID')
    check(ck['sha256'] == digest(d / 'episodes.jsonl'), 'episode checksum')
    rows = lines(d / 'episodes.jsonl')
    n = ARMS[arm].train
    check(len(rows) == n + EVAL and ck['updates'] == n//BATCH, 'run size')
    for i, r in enumerate(rows):
        check(i == r['episode'] and r['seed'] == seed_at(rep, n, i), 'rollout ID')
        check(r['phase'] == ('train' if i < n else 'eval'), 'split')
    return d, rows, lines(d / 'updates.jsonl')


def load_trace(d, r):
    with np.load(d / f"ep{r['episode']:04d}.npz", allow_pickle=False) as z:
        x, y, ini, aux = (z[k] for k in ('trace', 'forces', 'initial', 'aux_forces'))
        cols = z['columns']
    check(x.shape == (r['commands'], 129) and cols[83] == 'force_idx' and
          cols[92] == 'mu0' and cols[108] == 'J0', 'unexpected columns')
    n = r['steps']
    idx = x[:n, 83].astype(int)
    check(len(x) in (n, n+1) and idx[-1]+1 == len(y)-1
          and (np.diff(idx) == 1).all(), 'unmatched state or action')
    check(np.array_equal(x[:n, 16], y[idx]) and
          np.array_equal(x[:, 36:43], x[:, 108:115]), 'force/J check')
    check(abs(y.max() - r['peak']) < 1e-6 and not (y[:idx[0]+1] > LIMIT).any(),
          'initial force')
    check(aux.shape == (len(y), 2, 3) and np.isfinite(aux).all(), 'aux force')
    check((x[:, 19] == 0).all() and np.array_equal(x[:, 43:50], x[:, 50:57]),
          'guard applied')
    if r['phase'] == 'eval':
        check(np.array_equal(x[:, 92:100], x[:, 100:108]), 'evaluation noise')
    w = torch.as_tensor(x, dtype=torch.float32)
    if r['phase'] == 'train':
        gen = torch.Generator().manual_seed(r['seed']+200000)
        noise = torch.stack([torch.randn(8, generator=gen) for _ in w])
        check(torch.equal(w[:, 92:100] + .18*noise, w[:,100:108]), 'training residual RNG')
        if r['episode'] < BATCH:
            check(not bool(w[:,92:100].any()), 'non-zero actor before first update')
    cmd = command(w[:, 100:108], w[:, :8], w[:, 84:92], LO, HI, w[:, 80].bool())
    err = float((cmd - w[:, 8:16]).abs().max())
    check(err < 1e-6, f'command mismatch {d} {r["episode"]} {err}')
    return x, y, ini, aux, err


def first_window(x, y, n, task):
    """Recreate the current onset, range, and geometry checks on raw logs."""
    idx = x[:n, 83].astype(int)
    post = y[idx+1]
    hits = np.flatnonzero(post > .5)
    if not len(hits):
        return None, None, 'no_tip_gt_0p5'
    j = int(hits[0] + 1)
    i = j-2
    if i < 0 or i+H > n:
        return j, None, 'short'
    if abs(x[i, 24]) > .030 or np.linalg.norm(x[i, 58:60]) > .075:
        return j, None, 'geometry'
    if np.linalg.norm(x[i, 36:43]) < 1e-5:
        return j, None, 'degenerate'
    check([k for k, v in MODELS[task].items() if v['normal']['enabled']] == ['2'],
          'change in calibration')
    return j, i, 'used'
