"""Launcher for isolated P10 RL pilot with per-episode physics regime switching."""
import os
from pathlib import Path
import runpy
import torch
from p10.live.setup import digest, read
from p10.rl_pilot.manifold import (
    MANIFOLD_SPECS, MANIFOLD_V2_SPECS, MANIFOLD_V3_SPECS, MANIFOLD_V4_SPECS, MANIFOLD_V5_SPECS,
    P1_SPECS, RawDPPolicy,
    ManifoldPolicy, ManifoldV2Policy, ManifoldV3Policy, ManifoldV4Policy, ManifoldV5Policy,
)
from p10.rl_pilot.physics import DrawerPhysicsController, PressPhysicsController
from p10.rl_pilot.policy import PilotPolicy
from p10.rl_pilot.setup import directory
from p8.protocol import BATCH
from p9 import bridge
from p9.controller import Policy as Prefix
from p9.opening import FirstPlan as P9FirstPlan, sha


class PilotFirstPlan(P9FirstPlan):
    def __init__(self, engine, scene, tag, trial):
        # Never mkdir or write under p9/.
        parent_open = meta['design'].get('parent_opening')
        if parent_open:
            self.root = Path(parent_open) / scene
            self.tag = meta['design']['parent_tag']
        else:
            self.root = D / 'opening' / scene
            self.root.mkdir(exist_ok=True, parents=True)
            self.tag = tag
        assert not engine.policy.training and engine.n_obs_steps == 3
        self.predict = engine._predict_action
        engine._predict_action = self.run


def init(self, out, task, arm, rep, tag):
    assert str(out) == os.environ['OUT']
    assert tag == digest(D / 'frozen.json')
    self.out, self.task, self.arm, self.rep = out, task, arm, rep
    self.identity = (task, arm, rep, tag)
    torch.set_num_threads(2)
    torch.manual_seed(bridge.init_seed(rep))
    self.test = 'rl_pilot'
    ntrain = meta['design']['ntrain']
    full_cases = meta['layouts'][task][rep]
    if arm == 'raw_dp':
        self.policy = RawDPPolicy(task)
        self.ntrain = 0
        self.starts = full_cases[ntrain:]
    elif arm == 'guide':
        self.policy = Prefix(task, 'ablate')
        self.ntrain = 0
        self.starts = full_cases[ntrain:]
    elif arm in MANIFOLD_V5_SPECS or arm in P1_SPECS:
        self.policy = ManifoldV5Policy(task, arm, ntrain=ntrain, delta=meta['design'].get('delta', 0.04))
        self.ntrain = ntrain
        self.starts = full_cases
    elif arm == 'vanilla_pcpo':
        self.policy = PilotPolicy(task, 'pcpo', ntrain=ntrain, mode='tr')
        self.ntrain = ntrain
        self.starts = full_cases
    elif arm == 'vanilla_ppo_lag':
        self.policy = PilotPolicy(task, 'ppo_lag', ntrain=ntrain, mode='tr')
        self.ntrain = ntrain
        self.starts = full_cases
    elif arm in MANIFOLD_V4_SPECS:
        self.policy = ManifoldV4Policy(task, arm, ntrain=ntrain, delta=meta['design'].get('delta', 0.04))
        self.ntrain = ntrain
        self.starts = full_cases
    elif arm in MANIFOLD_V3_SPECS:
        self.policy = ManifoldV3Policy(task, arm, ntrain=ntrain, delta=meta['design'].get('delta', 0.03))
        self.ntrain = ntrain
        self.starts = full_cases
    elif arm in MANIFOLD_V2_SPECS:
        self.policy = ManifoldV2Policy(task, arm, ntrain=ntrain, delta=meta['design'].get('delta', 0.03))
        self.ntrain = ntrain
        self.starts = full_cases
    elif arm in MANIFOLD_SPECS:
        self.policy = ManifoldPolicy(task, arm, ntrain=ntrain, delta=meta['design'].get('delta', 0.03))
        self.ntrain = ntrain
        self.starts = full_cases
    elif arm == 'ours_dual':
        self.policy = PilotPolicy(task, 'ours', ntrain=ntrain, mode='dual')
        self.ntrain = ntrain
        self.starts = full_cases
    elif arm == 'ours_cpo':
        self.policy = PilotPolicy(task, 'ours', ntrain=ntrain, mode='cpo')
        self.ntrain = ntrain
        self.starts = full_cases
    elif arm in ('ours_tr', 'ablate_tr'):
        base_arm = 'ours' if arm == 'ours_tr' else 'ablate'
        self.policy = PilotPolicy(task, base_arm, ntrain=ntrain, mode='tr')
        self.ntrain = ntrain
        self.starts = full_cases
    else:
        self.policy = PilotPolicy(task, arm, ntrain=ntrain, use_tr=False)
        self.ntrain = ntrain
        self.starts = full_cases
    self.total = len(self.starts)
    self.rows = []
    self.updates = []
    self.pending = []
    self.out.mkdir(exist_ok=True, parents=True)
    if (out / 'resume.pt').exists():
        ck = torch.load(out / 'resume.pt', weights_only=True, map_location='cpu')
        assert ck['identity'] == self.identity, 'protocol mismatch'
        self.rows, self.updates, self.pending = ck['rows'], ck['updates'], ck['pending']
        self.policy.restore(ck['policy'])
        self.validate()
        self.publish()


def seed_for(self, i):
    assert 0 <= i < self.total
    return self.starts[i]['seed']


def validate(self):
    assert self.i <= self.total
    if self.arm in ('guide', 'raw_dp'):
        assert not self.updates and not self.pending and self.policy.n_updates == 0
    else:
        assert len(self.updates) == self.policy.n_updates == min(self.i, self.ntrain) // BATCH
        assert len(self.pending) == min(self.i, self.ntrain) % BATCH
    for i, r in enumerate(self.rows):
        assert r['episode'] == i and r['seed'] == self.seed_for(i)
        assert r['phase'] == ('train' if i < self.ntrain else 'eval')
        assert (self.out / f'ep{i:04d}.npz').is_file()


def prime_if_needed(self, task, world):
    if self.task == 'press':
        self._phys = PressPhysicsController(task.stage)
    else:
        self._phys = DrawerPhysicsController(task.stage)


orig_begin = bridge.Session.begin
orig_commit = bridge.Session.commit


def begin(self):
    item = self.starts[self.i]
    self._phys.set_regime(item['regime'], self.i, item['seed'])
    return orig_begin(self)


def commit(self, row, ep, trace, forces, initial):
    item = self.starts[self.i]
    row['regime'] = item['regime']
    row['layer'] = item['layer']
    row['purpose'] = 'P10 RL pilot'
    return orig_commit(self, row, ep, trace, forces, initial)


if __name__ == '__main__':
    study = os.environ['STUDY']
    D = directory(study)
    meta = read(D / 'frozen.json')
    assert meta['version'] == study
    bridge.FirstPlan = PilotFirstPlan
    bridge.Session.__init__ = init
    bridge.Session.seed_for = seed_for
    bridge.Session.validate = validate
    bridge.Session.begin = begin
    bridge.Session.commit = commit
    bridge.Bridge.prime_if_needed = prime_if_needed
    runpy.run_module('p9.launch', run_name='__main__')
