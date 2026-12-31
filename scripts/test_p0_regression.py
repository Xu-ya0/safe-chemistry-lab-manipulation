"""P0 regression & 20-batch historical replay test for SafeManifold-RL (issue.md)."""
import copy
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from p6.geometry import assets as geom_assets
from p8 import risk
from p8.vector.model import WEIGHTS as VEC_WEIGHTS, estimates
from p9.advance import model as adv_model
from p10.rl_pilot import setup
from p10.rl_pilot.manifold import ManifoldV5Policy, RawDPPolicy
from scripts import reproduce_all

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT.parent / 'Our-V1-Universal/p10/rl_pilot/results/formal_m5_drawer/close_drawer'


def test_repro_blockers():
    print('[1/4] Testing P0 reproducibility blockers...')
    # 1. p10/dev/windows/*/windows.json & collect_avoid() & build_p1_drawer_ablation
    avoid = setup.collect_avoid()
    assert len(avoid) > 0, 'collect_avoid returned empty set'
    meta_p1 = setup.build_p1_drawer_ablation(setup.directory('p1_drawer_ablation'), make=False) if (setup.directory('p1_drawer_ablation') / 'frozen.json').exists() else setup.build_p1_drawer_ablation(setup.directory('p1_drawer_ablation'), make=True)
    assert meta_p1['design']['shared_eval'] is True
    assert len(meta_p1['layouts']['close_drawer']) == 2
    assert meta_p1['layouts']['close_drawer'][0][-36:] == meta_p1['layouts']['close_drawer'][1][-36:], 'eval layouts must be identical across seeds'
    # 2. p6/geometry/dimensions.json & assets()
    dims = geom_assets.assets()
    assert len(dims['left']) == 66
    # 3. p9/advance/weights & p8/vector/weights/*_replay.pt
    for sc in ('close_drawer', 'press'):
        net = adv_model.existing(sc, True)
        assert net is not None
        rep_p = VEC_WEIGHTS / f'{sc}_replay.pt'
        assert rep_p.is_file()
        data = torch.load(rep_p, weights_only=True, map_location='cpu')
        assert len(data[0]) > 0
    # 4. RawDPPolicy exact passthrough
    rdp = RawDPPolicy('close_drawer')
    base_cmd = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, 0.04], dtype=float)
    out, _ = rdp.step(
        base_cmd, q=np.zeros(8), vel=np.zeros(7), tau=np.zeros(7),
        xyz=np.zeros(3), progress=0.0, forces=np.zeros((2, 3)),
        palm=np.zeros(3), jac=np.zeros((3, 7)), lower=-np.ones(8), upper=np.ones(8),
    )
    assert np.array_equal(out, base_cmd), 'RawDPPolicy modified DP command!'
    # 5. Strict hash verification MUST fail on missing or corrupted file
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / 'formal_m5_drawer'
        shutil.copytree(ROOT / 'p10/rl_pilot/results/formal_m5_drawer', tmp)
        # Missing file must fail
        (tmp / 'eval_summary.csv').unlink()
        failed_missing = False
        try:
            reproduce_all.verify_study_dir(tmp)
        except (AssertionError, FileNotFoundError):
            failed_missing = True
        assert failed_missing, 'Hash checker silently skipped missing file!'
        # Corrupted byte must fail
        shutil.copy2(ROOT / 'p10/rl_pilot/results/formal_m5_drawer/eval_summary.csv', tmp / 'eval_summary.csv')
        with (tmp / 'eval_summary.csv').open('ab') as f:
            f.write(b' ')
        failed_corrupt = False
        try:
            reproduce_all.verify_study_dir(tmp)
        except AssertionError:
            failed_corrupt = True
        assert failed_corrupt, 'Hash checker missed corrupted file!'
    print('  PASS: all 5 reproducibility blockers resolved & verified.')


def _reconstruct_episode(npz_path, pol):
    with np.load(npz_path, allow_pickle=True) as z:
        states = torch.as_tensor(z['states'], dtype=torch.float32)
        local = torch.as_tensor(z['local'], dtype=torch.float32)
        P = torch.as_tensor(z['probabilities'], dtype=torch.float32)
        tr = z['trace']
        cols = list(z['columns'])
        forces = z['forces']
        aux_f = z['aux_forces']
        phys = z['physical']
        rewards = z['rewards']
        costs = z['costs']

        fidx = tr[:, cols.index('force_idx')].astype(int)
        modes = tr[:, cols.index('mode')].astype(int)
        limited = tr[:, cols.index('limited')].astype(bool)
        dp = torch.as_tensor(tr[:, cols.index('dp0'):cols.index('dp0') + 8], dtype=torch.float32)
        mu = torch.as_tensor(tr[:, cols.index('mu0'):cols.index('mu0') + 8], dtype=torch.float32)
        a = torch.as_tensor(tr[:, cols.index('sample0'):cols.index('sample0') + 8], dtype=torch.float32)
        j0 = cols.index('J0')
        J = torch.as_tensor(tr[:, j0:j0 + 21], dtype=torch.float32).reshape(-1, 3, 7)

        # Compute exact manifold features phi & (c_mu, c_a) using current pol before update
        vf = risk.features('close_drawer', states, J)
        with torch.no_grad():
            lo, hi = estimates(pol.cost, vf, pol.dual_critic)
            M = torch.as_tensor(modes, dtype=torch.long)
            sig = pol.cost.controller.sigma[M]
            cost_est = torch.lerp(lo[:, 0], hi[:, 0], sig)
            r = torch.lerp(lo[:, 1], hi[:, 1], sig).clamp(0.0, 2.0)
            vals = pol.value(states).flatten()
            gap_f = ((0.06 - local[:, 6]) / 0.06).clamp(0.0, 1.0)
            spd_f = (local[:, 0] / 0.15).clamp(0.0, 1.5)
            close_spd = gap_f * spd_f
            PHI = torch.stack([torch.ones_like(close_spd), close_spd, r], dim=1)
            C_MU = pol.manifold_actor(PHI)
            # Reconstruct exact 2-D latent sampled action c_a from (a - mu) along (e_v, e_n)
            dq = states[:, 186:194]
            # mu_0 = pol.actor(lift(...)) -> recover residual via C_MU + projection of (a - mu)
            diff = a - mu
            C_A = torch.zeros_like(C_MU)
            for t in range(len(rewards)):
                e_v, e_n = pol._basis(mu[t], states[t, 178:186], dq[t], J[t], bool(limited[t]))
                # e_v and e_n are orthonormal
                C_A[t, 0] = C_MU[t, 0] + float((diff[t] * e_v).sum())
                C_A[t, 1] = C_MU[t, 1] + float((diff[t] * e_n).sum())
            preds = torch.stack([vals, cost_est, torch.ones_like(cost_est), sig, lo[:, 1], hi[:, 1]], dim=1)

        ep = []
        for t in range(len(rewards)):
            fi = int(fidx[t])
            post_i = min(fi + 1, len(forces) - 1)
            post_load = float(forces[post_i])
            post_tips = torch.as_tensor(phys[post_i, 21:27].reshape(2, 3), dtype=torch.float32)
            # Hand force norm from aux_forces[post_i, 0]
            post_hand = float(np.linalg.norm(aux_f[post_i, 0])) if aux_f.ndim == 3 else 0.0
            post_prog = float(phys[post_i, 6])
            info = dict(
                state=states[t], a=a[t], mu=mu[t], phi=PHI[t], c_mu=C_MU[t], c_a=C_A[t],
                mode=int(modes[t]), limited=bool(limited[t]), load=float(forces[fi]),
                P=P[t], aux=local[t], pred=preds[t], J=J[t], dp=dp[t],
                post_load=post_load, post_tips=post_tips, post_hand=post_hand, post_progress=post_prog,
            )
            ep.append((info, float(rewards[t]), float(costs[t])))
    return ep


def test_atomic_rollback():
    print('[2/4] Testing full atomic rollback on forced reject...')
    pol = ManifoldV5Policy('close_drawer', 'm5_ours', ntrain=120)
    # Force impossible tiny KL cap so every candidate MUST reject
    pol.delta = 0.0
    ck_path = ORIG / 'seed0/m5_ours/backup/update_01.pt'
    ck = torch.load(ck_path, weights_only=True, map_location='cpu')
    pol.restore(ck['policy'])
    pol.delta = 1e-12
    # Use seed0 batch 2 (episodes 12..23)
    pol.begin(ck['rows'][0]['seed'])
    eps = [_reconstruct_episode(ORIG / f'seed0/m5_ours/ep{i:04d}.npz', pol) for i in range(12, 24)]
    # Force every episode to exceed & disable fallback by making delta=0? No, keep delta=0 -> full_kl==0 might pass res0 if gap<=0,
    # so make episode 0 have cost=1 (gap>0) and override _search_actor_full to return accepted=False
    orig_search = pol._search_actor_full
    pol._search_actor_full = lambda *a, **kw: dict(accepted=False, used_fallback=False, backtracks=20, b_cos=0.5, proj_active=True, critic_kl=0.1, dual=0.0)
    snap_before = pol._snapshot_full()
    res = pol.update(eps)
    pol._search_actor_full = orig_search
    assert res['accepted'] is False and res['final_skipped'] is True
    assert torch.equal(pol.manifold_actor.weight, snap_before['actor_w']), 'actor weight mutated on reject!'
    for k in snap_before['cost']:
        assert torch.equal(pol.cost.state_dict()[k], snap_before['cost'][k]), f'cost[{k}] mutated on reject!'
    for k in snap_before['value']:
        assert torch.equal(pol.value.state_dict()[k], snap_before['value'][k]), f'value[{k}] mutated on reject!'
    assert len(pol.replay) == len(snap_before['replay']), 'replay mutated on reject!'
    assert pol.dual == snap_before['dual']
    print('  PASS: actor, cost (incl. sigma/lam), value, replay, dual rolled back bit-for-bit.')


def test_20_batch_replay():
    print('[3/4] Replaying all 20 real formal_m5_drawer batches through fixed full-policy verifier...')
    assert ORIG.is_dir(), f'Missing {ORIG}'
    rows = []
    for rep in (0, 1):
        for upd_idx in range(1, 11):
            pol = ManifoldV5Policy('close_drawer', 'm5_ours', ntrain=120, delta=0.04)
            if upd_idx == 1:
                torch.manual_seed(11374000 + rep * 100000)
                pol = ManifoldV5Policy('close_drawer', 'm5_ours', ntrain=120, delta=0.04)
                pol.std = 0.50
                old_log = json.loads((ORIG / f'seed{rep}/m5_ours/updates.jsonl').read_text().splitlines()[0])
            else:
                ck_prev = torch.load(ORIG / f'seed{rep}/m5_ours/backup/update_{upd_idx - 1:02d}.pt', weights_only=True, map_location='cpu')
                pol.restore(ck_prev['policy'])
                old_log = json.loads((ORIG / f'seed{rep}/m5_ours/updates.jsonl').read_text().splitlines()[upd_idx - 1])
            start_ep = (upd_idx - 1) * 12
            pol.std = float(old_log['std'])
            pol.update_seed = 0  # deterministic
            eps = [_reconstruct_episode(ORIG / f'seed{rep}/m5_ours/ep{i:04d}.npz', pol) for i in range(start_ep, start_ep + 12)]
            # Note: use the logged seed hash from backup if needed for deterministic critic draw
            out = pol.update(eps)
            assert out['full_policy_kl'] <= 0.04 + 1e-6, (rep, upd_idx, out['full_policy_kl'])
            if out['accepted'] and out['cost_gap'] > 0:
                assert out['final_dc'] < 0.0, (rep, upd_idx, out['final_dc'])
                assert out['final_dc_event'] <= 0.0, (rep, upd_idx, out['final_dc_event'])
            rows.append(dict(
                rep=rep, upd=upd_idx,
                old_kl=round(float(old_log['kl']), 5),
                new_actor_kl=round(float(out['actor_kl']), 5),
                new_critic_kl=round(float(out['critic_shift_kl']), 5),
                new_full_kl=round(float(out['full_policy_kl']), 5),
                kl_with_std=round(float(out['full_policy_kl_with_std']), 5),
                critic_alpha=out['critic_alpha'],
                accepted=out['accepted'],
                fb=out['used_fallback'],
                dc=round(float(out['final_dc']), 5),
                dc_event=round(float(out['final_dc_event']), 5),
                b_cos=round(float(out['b_cos']), 4),
                proj=out['projection_active'],
                gap=round(float(out['cost_gap']), 3),
            ))
    print(f'  PASS: 20/20 replayed batches satisfy full_policy_kl <= 0.04 & event/cost safety when accepted!')
    md = [
        '# P0 回归测试报告：20 批历史 `formal_m5_drawer` 回放验收',
        '',
        '本报告由 `scripts/test_p0_regression.py` 在修复后的完整策略验收器（`ManifoldV5Policy.update`）上回放全部 20 批历史更新轨迹自动生成。',
        '',
        '- **硬约束检查**：`full_policy_kl <= 0.04 + 1e-6`：**20/20 PASS**',
        '- **超预算安全性检查（已接受轮次）**：`dc_full < 0` 且 `dc_event_full <= 0`：**PASS**',
        '- **原子回滚测试**：强制拒绝时 Actor / Cost Critic（含 `sigma`, `lam`）/ Value Critic / Replay / Dual 逐位相等：**PASS**',
        '- **注意**：此处为固定历史轨迹的单批离线回放，**不代表重训后的闭环性能**。',
        '',
        '| seed | upd | 旧日志 KL | 新 actor KL | critic 漂移 KL | 新 full KL | 含 std KL | α_c | accepted | fb | dc_shaped | dc_event | b_cos | proj | gap |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|:---:|---:|',
    ]
    for r in rows:
        md.append(
            f"| {r['rep']} | {r['upd']} | {r['old_kl']:.5f} | {r['new_actor_kl']:.5f} | {r['new_critic_kl']:.5f} | "
            f"**{r['new_full_kl']:.5f}** | {r['kl_with_std']:.5f} | {r['critic_alpha']:.2f} | "
            f"{'T' if r['accepted'] else 'F'} | {'T' if r['fb'] else 'F'} | "
            f"{r['dc']:+.5f} | {r['dc_event']:+.5f} | {r['b_cos']:+.4f} | {'T' if r['proj'] else 'F'} | {r['gap']:+.3f} |"
        )
    out_md = ROOT / 'results_summary/P0_REPLAY_REGRESSION.md'
    out_md.write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'  Wrote {out_md}')
    print('[4/4] Checking highlighted audit batches (seed0 upd 4/8/9, seed1 upd 3):')
    for r in rows:
        if (r['rep'] == 0 and r['upd'] in (4, 8, 9)) or (r['rep'] == 1 and r['upd'] == 3):
            print(' ', r)


if __name__ == '__main__':
    test_repro_blockers()
    test_atomic_rollback()
    if ORIG.is_dir():
        test_20_batch_replay()
    else:
        print('[3/4] SKIP 20-batch replay (external ../Our-V1-Universal trajectory archive not mounted).')
