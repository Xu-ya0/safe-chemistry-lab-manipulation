"""P0 regression & 20-batch historical replay test for SafeManifold-RL (issue.md)."""
import csv
import json
import os
import sys
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from p6.geometry import assets as geom_assets
from p8 import risk
from p9.protocol import init_seed
from p8.vector.model import WEIGHTS as VEC_WEIGHTS
from p9.advance import model as adv_model
from p10.rl_pilot import setup
from p10.rl_pilot.manifold import ManifoldV5Policy, RawDPPolicy
from scripts import reproduce_all

DEFAULT_ARCHIVE = ROOT.parent / 'Our-V1-Universal/p10/rl_pilot/results/formal_m5_drawer/close_drawer'
ORIG = Path(os.getenv('M5_ARCHIVE_DIR', DEFAULT_ARCHIVE))


def test_repro_blockers():
    print('[1/4] Testing P0 reproducibility blockers...')
    # 1. p10/dev/windows/*/windows.json & collect_avoid() & build_p1_drawer_ablation
    avoid = setup.collect_avoid()
    assert len(avoid) > 0, 'collect_avoid returned empty set'
    meta_p1 = setup.build(setup.directory('p1_drawer_ablation'))
    setup.build(setup.directory('repro_fast_drawer'))
    assert meta_p1['design']['shared_eval'] is True
    assert len(meta_p1['layouts']['close_drawer']) == 2
    assert meta_p1['layouts']['close_drawer'][0][-36:] == meta_p1['layouts']['close_drawer'][1][-36:], 'eval layouts must be identical across seeds'
    # 2. p6/geometry/dimensions.json & assets()
    dims = json.loads(geom_assets.FILE.read_text())
    if all(geom_assets._resolve_source(key).is_file() for key in dims['sources']):
        assert geom_assets.assets() == dims
        print('  PASS: original USD digests')
    else:
        print('  SKIP: external USD digests unavailable. Checking bundled geometry only.')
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
        for name in ('diagnostics.sha256.json', 'first_contact_analysis.csv', 'critic_eval_common_states.csv'):
            shutil.copy2(reproduce_all.SUM_DIR / name, tmp / name)
        reproduce_all.verify_diagnostics(tmp)
        (tmp / 'first_contact_analysis.csv').write_text('damaged')
        try:
            reproduce_all.verify_diagnostics(tmp)
        except ValueError:
            pass
        else:
            raise AssertionError('Damaged diagnostic data passed verification')
    print('  PASS: manifests, geometry, weights, raw DP and archive corruption checks.')


@torch.no_grad()
def _reconstruct_episode(npz_path, seed, pol):
    """Re-run the exact per-step draws. Rectification destroys the negative samples."""
    pol.begin(seed)
    with np.load(npz_path, allow_pickle=False) as z:
        n = len(z['rewards'])
        trace = z['trace'][:n]
        columns = list(z['columns'])

        def block(key, width):
            i = columns.index(key)
            return torch.tensor(trace[:, i:i + width], dtype=torch.float32)

        idx = trace[:, columns.index('force_idx')].astype(int)
        modes = trace[:, columns.index('mode')].astype(int)
        states = torch.tensor(z['states'][:n], dtype=torch.float32)
        local = torch.tensor(z['local'][:n], dtype=torch.float32)
        pred = torch.tensor(z['pred'], dtype=torch.float32)
        J = block('J0', 21).reshape(n, 3, 7)
        dp, mu, a = block('dp0', 8), block('mu0', 8), block('sample0', 8)
        q, dq = states[:, 128:136], states[:, 136:144]
        torch.testing.assert_close(q, block('q0', 8))
        torch.testing.assert_close(dq, (dp - q).clamp(-1, 1))
        risk_feature = torch.lerp(pred[:, 4], pred[:, 5], pred[:, 3]).clamp(0., 2.)
        speed = ((.06 - local[:, 6]) / .06).clamp(0, 1) * (local[:, 0] / .15).clamp(0, 1.5)
        phi = torch.stack([torch.ones(n), speed, risk_feature], 1)
        c_mu = pol.manifold_actor(phi)
        noise = torch.stack([torch.randn(2, generator=pol.generator) for _ in range(n)]) * pol.std
        c_a = c_mu + noise
        torch.testing.assert_close((a - mu)[:, 7], -noise[:, 0], atol=1e-5, rtol=0)
        normal_delta = (c_a[:, 1].relu() - c_mu[:, 1].relu()).abs()
        torch.testing.assert_close((a - mu)[:, :7].norm(dim=1), normal_delta, atol=1e-5, rtol=0)
        physical = torch.tensor(z['physical'][idx + 1], dtype=torch.float32)
        hand = torch.tensor(z['aux_forces'][idx + 1, 0], dtype=torch.float32).norm(dim=1)
        post = z['forces'][idx + 1]
        rewards, costs = z['rewards'], z['costs']
        return [(dict(
            state=states[t], a=a[t], mu=mu[t], phi=phi[t], c_mu=c_mu[t], c_a=c_a[t],
            mode=int(modes[t]), limited=bool(trace[t, columns.index('limited')]),
            load=float(trace[t, columns.index('force')]), P=states[t, 144:160],
            aux=local[t], pred=pred[t], J=J[t], dp=dp[t], post_load=float(post[t]),
            post_tips=physical[t, 21:27].reshape(2, 3), post_hand=float(hand[t]),
            post_progress=float(physical[t, 6]),
        ), float(rewards[t]), float(costs[t])) for t in range(n)]


@torch.no_grad()
def _committed_kl(pol, eps):
    steps = [x for ep in eps for x, _, _ in ep]

    def stack(key):
        return torch.stack([x[key] for x in steps])

    # Independent observation-to-feature path for the committed model.
    modes = torch.tensor([x['mode'] for x in steps])
    _, sigma, heads, _ = risk.predictions(pol.scene, pol.cost, stack('state'), modes, stack('J'), True)
    features = stack('phi')
    features[:, 2] = torch.lerp(heads[:, 0, 0], heads[:, 1, 0], sigma).clamp(0, 2)
    shift = (pol.manifold_actor(features) - stack('c_mu')).double()
    old = torch.distributions.Normal(stack('c_mu').double(), pol.std)
    new = torch.distributions.Normal(stack('c_mu').double() + shift, pol.next_std)
    actual = torch.distributions.kl_divergence(old, new).sum(1).mean()
    return float(shift.square().sum(1).mean() / (2 * pol.std ** 2)), float(actual)


def test_20_batch_replay():
    if not ORIG.is_dir() and 'M5_ARCHIVE_DIR' not in os.environ:
        import unittest
        raise unittest.SkipTest('External M5 trajectory archive unavailable')
    print('[4/4] Independently replaying 20 historical batches...')
    archive = setup.directory('formal_m5_drawer')
    reproduce_all.verify_study_dir(archive)
    with (archive / 'all_episodes.csv').open() as f:
        meta = {(int(r['rep']), int(r['episode'])): r for r in csv.DictReader(f)
                if r['arm'] == 'm5_ours' and r['phase'] == 'train'}
    assert len(meta) == 240
    rows = []
    for rep in (0, 1):
        folder = ORIG / f'seed{rep}' / 'm5_ours'
        old_logs = [json.loads(line) for line in (folder / 'updates.jsonl').read_text().splitlines()]
        for upd_idx in range(1, 11):
            torch.manual_seed(init_seed(rep))
            pol = ManifoldV5Policy('close_drawer', 'm5_ours', ntrain=120, delta=0.04)
            if upd_idx > 1:
                path = folder / 'backup' / f'update_{upd_idx - 1:02d}.pt'
                ck = torch.load(path, weights_only=True, map_location='cpu')
                pol.restore(ck['policy'])
            assert pol.n_updates == upd_idx - 1
            old_log = old_logs[upd_idx - 1]
            eps = []
            for i in range((upd_idx - 1) * 12, upd_idx * 12):
                path = folder / f'ep{i:04d}.npz'
                assert reproduce_all.sha256(path) == meta[rep, i]['sha'], path
                eps.append(_reconstruct_episode(path, int(meta[rep, i]['seed']), pol))
            assert abs(pol.std - float(old_log['std'])) < 1.e-6
            before = pol._modal_state()
            out = pol.update(eps)
            json.dumps([[], [out]], allow_nan=False)
            measured, actual = _committed_kl(pol, eps)
            assert abs(actual - out['full_policy_kl_with_std']) < 1.e-8
            assert actual <= pol.delta + 1.e-6
            pol.begin(0)
            assert pol.std == out['std_after']
            assert abs(measured - out['full_policy_kl']) < 1.e-8, (measured, out)
            if not out['critic_alpha']:
                assert out['loss'] is None
                for k, v in before.items():
                    assert torch.equal(v, getattr(pol.cost.controller, k))
            if not out['accepted']:
                assert measured < 1.e-8
            print(f"  seed{rep} batch {upd_idx}: accepted={out['accepted']} alpha={out['critic_alpha']} KL={measured:.7f}", flush=True)
            assert out['full_policy_kl'] <= 0.04 + 1e-6, (rep, upd_idx, out['full_policy_kl'])
            if out['accepted'] and out['cost_gap'] > 0:
                assert out['final_dc'] < 0.0, (rep, upd_idx, out['final_dc'])
                assert out['final_dc_event'] <= 0.0, (rep, upd_idx, out['final_dc_event'])
            elif out['accepted']:
                assert max(out['final_dc'], out['final_dc_event']) + out['cost_gap'] <= 0.
            rows.append(dict(
                rep=rep, upd=upd_idx,
                old_kl=round(float(old_log['kl']), 5),
                new_actor_kl=round(float(out['actor_kl']), 5),
                new_critic_kl=round(float(out['critic_shift_kl']), 5),
                new_full_kl=round(float(out['full_policy_kl']), 5),
                scheduled=out['scheduled_kl'], kl_with_std=actual,
                target=out['std_target'], applied=out['std_after'],
                critic_alpha=out['critic_alpha'],
                accepted=out['accepted'],
                fb=out['used_fallback'],
                dc=round(float(out['final_dc']), 5),
                dc_event=round(float(out['final_dc_event']), 5),
                b_cos=round(float(out['b_cos']), 4),
                proj=out['projection_active'],
                gap=round(float(out['cost_gap']), 3),
            ))
    accepted = sum(r['accepted'] for r in rows)
    above = sum(r['scheduled'] > 0.04 for r in rows)
    after = sum(r['kl_with_std'] > 0.04 for r in rows)
    print(f'  PASS: {len(rows)} batches, {accepted} accepted, {len(rows)-accepted} rejected, '
          f'{above} above 0.04 before noise backtracking, {after} after.')
    md = [
        '# P0 历史关抽屉轨迹的单批回放',
        '',
        '每批从当时的上一份历史检查点独立开始，首批使用原初始化种子。按归档 SHA-256 核对 240 个轨迹文件，逐回合重放两维探索噪声，校验调速与截断后法向差值。更新随机数由批内最后一回合的种子决定。',
        '',
        f'- 共 {len(rows)} 批，接受 {accepted} 批，拒绝 {len(rows)-accepted} 批。全部通过严格 JSON 序列化和独立重算 KL 检查。',
        '- 固定采样标准差时，联合更新的潜变量高斯 KL 均通过 0.04 上限检查。超预算的已接受批次满足成本代理下降和事件代理不增。',
        f'- 直接采用目标标准差时，{above}/{len(rows)} 批会超过 0.04。回退探索变化并复核成本与事件代理后，含实际标准差的 KL 最大为 {max(r["kl_with_std"] for r in rows):.6f}，使用 PyTorch 分布接口独立复算。',
        '- 旧日志与新验收的 KL 定义不同。回放没有串联新权重，无法证明闭环性能改善或实际超限率达标。',
        '',
        '| seed | upd | 旧日志 KL | 新 actor KL | critic 漂移 KL | 固定 std KL | 预定 KL | 实际 KL | 目标 / 实际 std | α_c | accepted | fb | dc_shaped | dc_event | b_cos | proj | gap |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|:---:|---:|',
    ]
    for r in rows:
        md.append(
            f"| {r['rep']} | {r['upd']} | {r['old_kl']:.5f} | {r['new_actor_kl']:.5f} | {r['new_critic_kl']:.5f} | "
            f"{r['new_full_kl']:.5f} | {r['scheduled']:.5f} | **{r['kl_with_std']:.5f}** | {r['target']:.4f} / {r['applied']:.4f} | {r['critic_alpha']:.2f} | "
            f"{'T' if r['accepted'] else 'F'} | {'T' if r['fb'] else 'F'} | "
            f"{r['dc']:+.5f} | {r['dc_event']:+.5f} | {r['b_cos']:+.4f} | {'T' if r['proj'] else 'F'} | {r['gap']:+.3f} |"
        )
    out_md = ROOT / 'results_summary/P0_REPLAY_REGRESSION.md'
    out_md.write_text('\n'.join(md) + '\n', encoding='utf-8')
    print(f'  Wrote {out_md}')



if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    from scripts.test_pilot_cycle import test_pilot_cycle, test_damping
    torch.set_num_threads(1)
    test_repro_blockers()
    test_damping()
    test_pilot_cycle()
    if ORIG.is_dir() or 'M5_ARCHIVE_DIR' in os.environ:
        test_20_batch_replay()
    else:
        print('[4/4] SKIP: external historical archive unavailable. Set M5_ARCHIVE_DIR for replay.')
