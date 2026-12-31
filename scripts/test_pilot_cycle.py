"""CPU integration checks with synthetic observations. No DP inference or simulator."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from p1.analysis.common import HI, LO
from p2.basis import spec
from p6.geometry import assets, signals
from p8.protocol import BATCH, digest, dump
from p9 import bridge
from p10.rl_pilot import launch, setup, verify
from p10.rl_pilot.manifold import ManifoldV5Policy, P1_SPECS

TASK = 'close_drawer'
STUDY = 'p1_drawer_ablation'
Q = np.array([0., -.5, 0., -2., 0., 1.5, .7, .02])
J = np.eye(3, 7)
BOUNDS = np.stack([LO.numpy(), HI.numpy()], axis=1)


@contextlib.contextmanager
def _fixture():
    # Only the synthetic test substitutes the bundled dimensions. Production
    # and external historical replays still check the source USD hashes.
    dims = json.loads(assets.FILE.read_text())
    previous_threads = torch.get_num_threads()
    signals.constants.cache_clear()
    torch.set_num_threads(1)
    try:
        with patch.object(signals, 'assets', return_value=dims):
            yield
    finally:
        signals.constants.cache_clear()
        torch.set_num_threads(previous_threads)


def _same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _same(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            _same(x, y)
    else:
        assert a == b


def _batch(policy):
    batch = []
    for i in range(BATCH):
        policy.begin(100 + i)
        ep = []
        for j in range(3):
            _, info = policy.step(Q + .002, q=Q, vel=np.zeros(7), tau=np.zeros(7),
                                  xyz=[-.09, .01, 0.], progress=0., forces=np.zeros((2, 3)),
                                  palm=np.zeros(3), jac=J, lower=LO, upper=HI, explore=True)
            tr = info['transition']
            tr.update(post_load=0., post_tips=torch.zeros(2, 3), post_hand=0., post_progress=0.)
            ep.append((tr, float(i % 2 and j == 2), 0.))
        batch.append(ep)
    return batch


def test_damping():
    print('[2/4] Testing forced rejection, damping, exception rollback and resume...')
    with _fixture(), tempfile.TemporaryDirectory() as td:
        torch.manual_seed(9)
        policy = ManifoldV5Policy(TASK, 'p1_full')
        policy.update(_batch(policy))
        # Start from nonempty optimizer and replay. Make the risk coefficient
        # nonzero so a leaked sigma can change the policy on the same states.
        assert policy.replay and policy.opt.state
        with torch.no_grad():
            policy.manifold_actor.weight[0, 2] = .02
        initial = copy.deepcopy(policy.state())
        for target in (None, 0., .25, .5, 1., 'error'):
            policy.restore(copy.deepcopy(initial))
            eps = _batch(policy)
            before = policy._snapshot_full()
            modal0 = {k: getattr(policy.cost.controller, k).clone() for k in ('lam', 'sigma')}
            seen = []
            real_search = policy._search_actor_full

            def search(*args):
                alpha = (1., .5, .25, 0.)[len(seen)]
                modal = {k: getattr(policy.cost.controller, k).clone() for k in modal0}
                seen.append(modal)
                for k in modal0:
                    torch.testing.assert_close(modal[k], modal0[k] + alpha * (seen[0][k] - modal0[k]))
                if target == 'error':
                    raise ArithmeticError('test interrupt')
                if target == alpha:
                    result = real_search(*args)
                    assert result['accepted']
                    return result
                return dict(accepted=False, critic_kl=0., b_cos=0., proj_active=False)

            with patch.object(policy, '_search_actor_full', side_effect=search):
                try:
                    update = policy.update(eps)
                except ArithmeticError as exc:
                    assert target == 'error' and str(exc) == 'test interrupt'
                    _same(policy._snapshot_full(), before)
                    continue
            assert target != 'error'
            assert update['accepted'] == (target is not None)
            assert update['critic_alpha'] == (target or 0.)
            assert (update['loss'] is None) == (not target)
            assert any(not torch.equal(seen[0][k], modal0[k]) for k in modal0)
            after = policy._snapshot_full()
            if not target:
                for key in ('cost', 'value', 'critic_opt', 'replay', 'modal'):
                    _same(before[key], after[key])
                for k in modal0:
                    assert torch.equal(getattr(policy.cost.controller, k), modal0[k])
            if target is None:
                assert update['full_policy_kl_with_std'] < 1.e-8
                assert update['std_after'] == before['std']
                before['n_updates'] += 1
                _same(after, before)
            folder = Path(td)
            bridge.jsonl(folder / 'updates.jsonl', [update])
            assert json.loads((folder / 'updates.jsonl').read_text()) == update
            torch.save(policy.state(), folder / 'resume.pt')
            resumed = ManifoldV5Policy(TASK, 'p1_full')
            resumed.restore(torch.load(folder / 'resume.pt', map_location='cpu', weights_only=True))
            _same(resumed._snapshot_full(), after)
            next_eps = _batch(resumed)
            assert resumed.std == update['std_after']
            other_eps = _batch(policy)
            for ep1, ep2 in zip(next_eps, other_eps, strict=True):
                for (x, _, _), (y, _, _) in zip(ep1, ep2, strict=True):
                    for key in ('mu', 'c_a', 'phi'):
                        assert torch.equal(x[key], y[key])
            next_update = resumed.update(next_eps)
            json.dumps(next_update, allow_nan=False)
            _same(next_update, policy.update(other_eps))
            _same(resumed._snapshot_full(), policy._snapshot_full())
    print('  PASS: model, controller, optimizer, replay, noise schedule and strict JSON')


class _Session(bridge.Bridge):
    """Use the normal launch/commit/save path, substituting sensor readings only."""
    seed_for = launch.seed_for
    commit = launch.commit
    validate = launch.validate

    def __init__(self, folder, arm, tag):
        with patch.dict(os.environ, OUT=str(folder)):
            launch.init(self, folder, TASK, arm, 0, tag)
        self.press = False
        self.palm_limit = spec(TASK)['palm']['limit_N']
        self.opening = SimpleNamespace(begin=lambda seed: None, calls=1,
                                       record=dict(cache='fixture', plan='fixture'))
        self.get = lambda path: np.array([-.09, .01, 0.])
        view = SimpleNamespace(body_names=['root', 'panda_hand'],
                               get_jacobians=lambda: np.vstack([J, J * 0])[None, None],
                               get_dof_limits=lambda: BOUNDS[None])
        self.r = SimpleNamespace(_articulation_view=view, get_joint_velocities=lambda: np.zeros(7),
                                 get_measured_joint_efforts=lambda: np.zeros(7))
        self.monitors = SimpleNamespace(read=lambda: np.zeros((2, 3)))
        self.tips = SimpleNamespace(get_net_contact_forces=lambda dt: self.forces)
        self.reporter = SimpleNamespace(read=self.read_pairs)

    def read_pairs(self):
        pairs = np.zeros((3, 4, 3))
        pairs[1, 0] = self.forces[0]
        key = ('panda_rightfinger', '/World/Cabinet_02/drawer_handle_top', '', '')
        return pairs, [(key, self.forces[0].tolist())]

    def episode(self):
        launch.orig_begin(self)
        state = dict(object_position=np.zeros(3), gripper_position=np.zeros(3), joint_positions=Q)
        for step in range(7):
            self.forces = np.zeros((2, 3))
            if step in (4, 5):
                self.forces[0, 0] = -12. if self.i % 2 else -3.
            action = None
            if step in range(2, 6):
                cmd = np.r_[Q + .002, .019]  # Asymmetric gripper checks exact passthrough.
                action = SimpleNamespace(joint_positions=cmd.copy())
            self.control(state, action)
            if self.arm == 'raw_dp' and action:
                assert np.array_equal(action.joint_positions, cmd)
        self.save(False)


def test_pilot_cycle():
    print('[3/4] Testing all P1 arms through launch, update, resume, evaluation and verify...')
    with _fixture(), tempfile.TemporaryDirectory() as td:
        root = Path(td)
        meta = setup.read(setup.directory(STUDY) / 'frozen.json')
        meta['scope'] = 'synthetic CPU regression only'
        meta['design'].update(ntrain=BATCH, n_updates=1, neval=2, reps=[0])
        cases = meta['layouts'][TASK][0]
        meta['layouts'] = {TASK: [cases[:BATCH] + cases[-2:]]}
        meta['jobs'] = [dict(task=TASK, arm=arm, rep=0, n=2 if arm in ('guide', 'raw_dp') else BATCH + 2)
                        for arm in setup.P1_ARMS]
        dump(root / 'frozen.json', meta)
        tag = digest(root / 'frozen.json')
        with patch.object(launch, 'D', root, create=True), patch.object(launch, 'meta', meta, create=True):
            for job in meta['jobs']:
                arm = job['arm']
                folder = root / TASK / 'seed0' / arm
                with contextlib.redirect_stdout(io.StringIO()):
                    session = _Session(folder, arm, tag)
                    if session.ntrain:
                        assert session.policy.delta == meta['design']['delta']
                        for _ in range(BATCH - 1):
                            session.episode()
                        session = _Session(folder, arm, tag)
                        assert len(session.pending) == BATCH - 1
                        with patch.object(session.policy, 'ppo', wraps=session.policy.ppo) as ppo, \
                             patch.object(session.policy, '_cpo_step', wraps=session.policy._cpo_step) as pcpo:
                            session.episode()
                            assert ppo.call_count == int(arm == 'vanilla_ppo_lag')
                            assert pcpo.call_count == int(arm == 'vanilla_pcpo')
                        u, = session.updates
                        if arm == 'vanilla_ppo_lag':
                            assert u['dual'] == u['penalty'] > 0. and u['full_accepted'] > 0
                            assert u['gradient_check'] < 1.e-4
                        if arm in P1_SPECS:
                            with np.load(folder / 'ep0000.npz') as z:
                                assert z['c_a'].shape == z['c_mu'].shape == (4, 2)
                                assert z['phi'].shape == (4, 3)
                    session = _Session(folder, arm, tag)
                    for _ in range(2):
                        session.episode()
                    assert session.i == job['n']
                    if session.ntrain:
                        assert session.policy.std == session.updates[-1]['std_after']
                print('  PASS:', arm)
        dump(root / 'done.json', dict(completed=True, episodes=sum(x['n'] for x in meta['jobs']), tag=tag))
        with patch.object(verify, 'directory', return_value=root), patch.object(verify, 'build', return_value=meta):
            with contextlib.redirect_stdout(io.StringIO()):
                verify.verify_study(STUDY)
                verify.verify_study(STUDY, check=True)
        assert 'p1_full' in (root / 'SUMMARY.md').read_text().split('## Paired')[1].splitlines()[0]
    print('  PASS: audit and reproducible tables in temporary storage')
