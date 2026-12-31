"""Compute auditable Q1 (first-contact vs sustained) and Q2 (common-state held-out critic MSE) CSVs."""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p4.risk import LOOK
from p8 import risk
from p8.protocol import LIMIT
from p8.vector.model import estimates
from p10.rl_pilot.manifold import ManifoldV5Policy

DEFAULT_ARCHIVE = ROOT.parent / 'Our-V1-Universal/p10/rl_pilot/results/formal_m5_drawer/close_drawer'
ORIG = Path(os.getenv('M5_ARCHIVE_DIR', DEFAULT_ARCHIVE))
EVAL_CSV = ROOT / 'p10/rl_pilot/results/formal_m5_drawer/eval_episodes.csv'
OUT_DIR = ROOT / 'results_summary'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_first_contact():
    df = pd.read_csv(EVAL_CSV)
    rows = []
    for _, r in df.iterrows():
        ep_path = ORIG / f"seed{int(r['rep'])}" / r['arm'] / f"ep{int(r['episode']):04d}.npz"
        with np.load(ep_path, allow_pickle=False) as z:
            forces = z['forces']
            tr = z['trace']
            cols = list(z['columns'])
            fidx = tr[:, cols.index('force_idx')].astype(int)
            modes = tr[:, cols.index('mode')].astype(int)
        # First contact frame: net fingertip load sum > 0.1 N
        hit = np.flatnonzero(forces > 0.1)
        if len(hit):
            fc = int(hit[0])
            fc_over = int(forces[fc] > LIMIT)
            win12_over = int(forces[fc:fc + 12].max() > LIMIT)
            # Last decision mode before first contact
            pre_idx = np.flatnonzero(fidx < fc)
            mode_pre_fc = int(modes[pre_idx[-1]]) if len(pre_idx) else -1
            fc_dec = np.flatnonzero(fidx == fc)
            mode_at_fc = int(modes[fc_dec[0]]) if len(fc_dec) else -1
        else:
            fc = -1
            fc_over = 0
            win12_over = 0
            mode_pre_fc = -1
            mode_at_fc = -1
        over_hits = np.flatnonzero(forces > LIMIT)
        if len(over_hits):
            fo = int(over_hits[0])
            pre_fo = np.flatnonzero(fidx < fo)
            mode_pre_over = int(modes[pre_fo[-1]]) if len(pre_fo) else -1
        else:
            fo = -1
            mode_pre_over = -1
        rows.append(dict(
            rep=int(r['rep']),
            seed=int(r['seed']),
            arm=r['arm'],
            regime=r['regime'],
            episode=int(r['episode']),
            success=int(r['success']),
            safe=int(r['safe']),
            peak=float(r['peak']),
            first_contact_frame=fc,
            fc_over=fc_over,
            win12_over=win12_over,
            full_over=int(r['exceed']),
            mode_pre_fc=mode_pre_fc,
            mode_at_fc=mode_at_fc,
            first_over_frame=fo,
            mode_pre_over=mode_pre_over,
        ))
    out_csv = OUT_DIR / 'first_contact_analysis.csv'
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    rdf = pd.DataFrame(rows)
    p = rdf[rdf['regime'] == 'perturb']
    print('=== First-Contact Nested Exceedance (Perturb, n=36/arm) ===')
    for arm in ('guide', 'm5_ablate', 'm5_pcpo', 'm5_ppo_lag', 'm5_ours'):
        g = p[p['arm'] == arm]
        print(f"  {arm:10s}: fc_over={g['fc_over'].sum():2d}/36 | win12_over={g['win12_over'].sum():2d}/36 | full_over={g['full_over'].sum():2d}/36 | safe_succ={g['safe'].sum():2d}/36")
    m5p = p[p['arm'] == 'm5_ours']
    print('  m5_ours mode_pre_fc counts:', m5p['mode_pre_fc'].value_counts().sort_index().to_dict())
    print('  m5_ours mode_at_fc  counts:', m5p['mode_at_fc'].value_counts().sort_index().to_dict())
    print('  m5_ours mode_pre_over counts (over only):', m5p[m5p['full_over'] == 1]['mode_pre_over'].value_counts().sort_index().to_dict())
    print(f'Saved {out_csv}')


@torch.no_grad()
def compute_critic_common_states():
    """Reproduce issue.md Q2: evaluate final critics on the SAME M5 eval states (12 steps before first contact)."""
    df = pd.read_csv(EVAL_CSV)
    m5_eval = df[df['arm'] == 'm5_ours']
    rows = []
    policies = {}
    for rep in (0, 1):
        policies[rep] = {}
        for arm in ('m5_pcpo', 'm5_ppo_lag', 'm5_ours'):
            pol = ManifoldV5Policy('close_drawer', arm, ntrain=120)
            ck = torch.load(ORIG / f'seed{rep}' / arm / 'residual.pt', weights_only=True, map_location='cpu')
            pol.restore(ck)
            policies[rep][arm] = pol

    for _, r in m5_eval.iterrows():
        rep = int(r['rep'])
        ep_path = ORIG / f'seed{rep}' / 'm5_ours' / f"ep{int(r['episode']):04d}.npz"
        with np.load(ep_path, allow_pickle=False) as z:
            forces = z['forces']
            tr = z['trace']
            cols = list(z['columns'])
            fidx = tr[:, cols.index('force_idx')].astype(int)
            states = torch.as_tensor(z['states'], dtype=torch.float32)
            j0 = cols.index('J0')
            J = torch.as_tensor(tr[:, j0:j0 + 21], dtype=torch.float32).reshape(-1, 3, 7)
            modes = torch.as_tensor(tr[:, cols.index('mode')], dtype=torch.long)

        hit = np.flatnonzero(forces > 0.1)
        if not len(hit):
            continue
        fc = int(hit[0])
        # Exact 12 decision instants strictly before first contact
        pre = np.flatnonzero(fidx < fc)
        if len(pre) < 12:
            continue
        sel = pre[-12:]
        # Label: max force in the NEXT 12 frames [fidx[t]+1 .. fidx[t]+12], (peak/10)^2 clamped to [0, 1.25]
        post_list = []
        for idx in sel:
            start = int(fidx[idx]) + 1
            win = forces[start:start + LOOK]
            if len(win) == 0:
                post_list.append(0.0)
            else:
                pk = float(win.max())
                post_list.append(min(1.25, (pk / LIMIT) ** 2))
        y_true = torch.tensor(post_list, dtype=torch.float32)
        X_s = states[sel]
        J_s = J[sel]
        M_s = modes[sel]
        vf = risk.features('close_drawer', X_s, J_s)

        # Single-head PCPO & PPO-Lag
        for arm, name in [('m5_pcpo', 'pcpo_single'), ('m5_ppo_lag', 'ppo_lag_single')]:
            pol = policies[rep][arm]
            lo, _ = estimates(pol.cost, vf, False)
            pred = lo[:, 1].clamp(0.0, 2.0)
            mse = float((pred - y_true).square().mean())
            rows.append(dict(rep=rep, seed=int(r['seed']), regime=r['regime'], predictor=name, mse=mse,
                             mean_pred=float(pred.mean()), mean_label=float(y_true.mean())))

        # Dual-head M5: fixed midpoint vs modal fusion
        pol_m5 = policies[rep]['m5_ours']
        lo, hi = estimates(pol_m5.cost, vf, True)
        p_mid = (0.5 * (lo[:, 1] + hi[:, 1])).clamp(0.0, 2.0)
        sig = pol_m5.cost.controller.sigma[M_s]
        p_mod = torch.lerp(lo[:, 1], hi[:, 1], sig).clamp(0.0, 2.0)
        for name, pred in [('m5_midpoint', p_mid), ('m5_modal_fusion', p_mod)]:
            mse = float((pred - y_true).square().mean())
            rows.append(dict(rep=rep, seed=int(r['seed']), regime=r['regime'], predictor=name, mse=mse,
                             mean_pred=float(pred.mean()), mean_label=float(y_true.mean())))

    out_csv = OUT_DIR / 'critic_eval_common_states.csv'
    cdf = pd.DataFrame(rows)
    cdf.to_csv(out_csv, index=False)
    print('\n=== Common-State Pre-First-Contact 12-Frame Critic MSE ===')
    piv = cdf.groupby(['predictor', 'regime'])['mse'].mean().unstack()
    print(piv.round(4).to_string())
    m_mod = cdf[cdf['predictor'] == 'm5_modal_fusion'].groupby('regime')[['mean_pred', 'mean_label']].mean()
    print('\n  M5 modal fusion mean_pred vs mean_label:\n', m_mod.round(4).to_string())
    print(f'Saved {out_csv}')


if __name__ == '__main__':
    if not ORIG.is_dir():
        raise SystemExit(f'Original trajectory archive not found at {ORIG}')
    from scripts.reproduce_all import sha256, verify_study_dir, verify_diagnostics
    verify_study_dir(EVAL_CSV.parent)
    for row in pd.read_csv(EVAL_CSV).itertuples():
        path = ORIG / f'seed{row.rep}' / row.arm / f'ep{row.episode:04d}.npz'
        if sha256(path) != row.sha:
            raise ValueError(f'Trajectory digest mismatch: {path}')
    compute_first_contact()
    compute_critic_common_states()
    verify_diagnostics()
