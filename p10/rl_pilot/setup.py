"""Setup for P10 Option 1: smoke_switch (4 eps) and press_pilot (5 arms, 312 eps)."""
from pathlib import Path
import sys

from p10.a3.setup import subset
from p10.live.setup import (
    EVAL,
    REPS,
    TOP,
    U,
    digest,
    fixed,
    geometry,
    hard,
    previous,
    read,
    seed_at,
    training,
)
from p10.rl_pilot.physics import DRAWER_PERTURB, PRESS_PERTURB

D = Path(__file__).resolve().parent
STUDIES = (
    'smoke_switch', 'press_pilot', 'press_tr', 'press_cpo', 'press_dual',
    'smoke_drawer_switch', 'drawer_pilot', 'formal_press', 'formal_drawer',
    'manifold_press_pilot', 'manifold2_press_pilot', 'manifold2_drawer_pilot',
    'manifold3_press_pilot', 'manifold3_drawer_pilot',
    'manifold4_press_pilot', 'manifold4_drawer_pilot',
    'formal_m5_drawer', 'formal_m5_press',
    'repro_fast_drawer', 'p1_drawer_ablation',
)
ARMS = ['guide', 'ours', 'ablate', 'pcpo', 'ppo_lag']
TR_ARMS = ['ours_tr', 'ablate_tr']
DRAWER_ARMS = ['guide', 'ours_dual', 'ablate_tr', 'pcpo', 'ppo_lag']
FORMAL_ARMS = ['guide', 'ours_dual', 'ablate_tr', 'pcpo', 'ppo_lag']
MANIFOLD_ARMS = ['guide', 'm_ours', 'm_ablate', 'm_pcpo', 'm_ppo_lag']
MANIFOLD2_ARMS = ['guide', 'm2_ours', 'm2_ablate', 'm2_pcpo', 'm2_ppo_lag']
MANIFOLD3_ARMS = ['guide', 'm3_ours', 'm3_ablate', 'm3_pcpo', 'm3_ppo_lag']
MANIFOLD4_ARMS = ['guide', 'm4_ours', 'm4_ablate', 'm4_pcpo', 'm4_ppo_lag']
MANIFOLD5_ARMS = ['guide', 'm5_ours', 'm5_ablate', 'm5_pcpo', 'm5_ppo_lag']
NTRAIN = 48
NEVAL = 24
FORMAL_NTRAIN = 120
FORMAL_NEVAL = 48
FORMAL_M5_NTRAIN = 120
FORMAL_M5_NEVAL = 36
MANIFOLD_NTRAIN = 72
MANIFOLD_NEVAL = 24
MANIFOLD4_NTRAIN = 96
MANIFOLD4_NEVAL = 24
START_SEED = 27000000
DRAWER_START_SEED = 28000000
FORMAL_PRESS_SEEDS = (30000000, 31000000)
FORMAL_DRAWER_SEEDS = (32000000, 33000000)
MANIFOLD_PRESS_SEED = 34000000
MANIFOLD2_DRAWER_SEED = 35000000
MANIFOLD3_DRAWER_SEED = 36000000
MANIFOLD4_PRESS_SEED = 37000000
MANIFOLD4_DRAWER_SEED = 38000000
FORMAL_M5_DRAWER_SEEDS = (40000000, 41000000)
FORMAL_M5_PRESS_SEEDS = (42000000, 43000000)
TAG = 'P10-RL-Pilot'


def directory(name):
    assert name in STUDIES, name
    return D / 'results' / name


P1_ARMS = [
    'raw_dp', 'guide', 'vanilla_pcpo', 'vanilla_ppo_lag',
    'p1_pcpo', 'p1_ppo_lag', 'p1_dual_mid', 'p1_modal_only', 'p1_margin_only', 'p1_full',
]
P1_DRAWER_TRAIN_SEEDS = (44000000, 45000000)
P1_DRAWER_SHARED_EVAL_SEED = 46000000


def sources(paths):
    return {str(f.resolve().relative_to(U)): digest(f) for f in paths}


def base_sources():
    files = [
        D / f
        for f in ('__init__.py', 'physics.py', 'policy.py', 'manifold.py', 'setup.py', 'launch.py', 'worker.sh', 'run.py', 'verify.py')
    ]
    files.extend([
        U / 'p9' / 'bridge.py',
        U / 'p8' / 'check_episode.py',
        U / 'p3' / 'incident.py',
        U / 'critic.py',
        U / 'p9' / 'controller.py',
        U / 'p9' / 'direction.py',
        U / 'p8' / 'risk.py',
        U / 'p5' / 'optimizer.py',
        U / 'p3' / 'learn.py',
        U / 'p3' / 'controller.py',
    ])
    return sources(files)


def collect_avoid():
    avoid = set()
    for t in ('close_drawer', 'press'):
        for i in REPS:
            avoid.update(training(t, i))
            avoid.update(seed_at(i, 0, j, t) for j in range(EVAL))
            avoid.update(e['seed'] for e in hard(t, i) + previous(t, i))
        avoid.update(e['seed'] for e in read(TOP / 'dev' / 'windows' / t / 'windows.json'))
    for f in sorted(TOP.glob('**/frozen.json')):
        if D in f.resolve().parents:
            continue
        try:
            m = read(f)
        except Exception:
            continue
        if 'layouts' not in m:
            continue
        for gs in m['layouts'].values():
            for group in gs:
                for e in group:
                    if isinstance(e, dict) and 'seed' in e:
                        avoid.add(e['seed'])
    return avoid


def sample_strata(counts, base_seed, avoid, task='press'):
    order = [k for j in range(max(counts.values())) for k, v in counts.items() if j < v]
    s = base_seed
    out = []
    for k in order:
        while True:
            assert s < base_seed + 900000
            e = geometry(task, s)
            s += 1
            if subset(task, k, e) and e['seed'] not in avoid:
                break
        avoid.add(e['seed'])
        out.append(dict(**e, layer=k))
    return out, s


def build_smoke(d, make=False):
    seq = [
        (26000000, 'ordinary', 'normal'),
        (26000150, 'rim', 'perturb'),
        (26001612, 'ordinary', 'normal'),
        (26001611, 'tip', 'perturb'),
    ]
    cases = [dict(**geometry('press', s), layer=layer, regime=reg) for s, layer, reg in seq]
    jobs = [dict(task='press', rep=0, arm='guide', n=len(cases))]
    spec = dict(
        stage='P10-RL-Pilot-Smoke',
        task='press',
        ntrain=0,
        neval=len(cases),
        arms=['guide'],
        perturb=PRESS_PERTURB,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=False,
        gate=False,
        scope='smoke-reset-check',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'press': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_pilot(d, make=False):
    avoid = collect_avoid()
    s = START_SEED
    train_n, s = sample_strata(dict(ordinary=12, tip=3, rim=3, side=3, near=3), s, avoid)
    train_p, s = sample_strata(dict(ordinary=12, tip=3, rim=3, side=3, near=3), s, avoid)
    eval_n, s = sample_strata(dict(ordinary=6, tip=2, rim=2, side=1, near=1), s, avoid)
    eval_p, s = sample_strata(dict(ordinary=6, tip=2, rim=2, side=1, near=1), s, avoid)
    assert len(train_n) == len(train_p) == 24
    assert len(eval_n) == len(eval_p) == 12

    train_cases = []
    for a, b in zip(train_n, train_p, strict=True):
        train_cases.append(dict(**a, regime='normal', split='train'))
        train_cases.append(dict(**b, regime='perturb', split='train'))

    eval_cases = []
    for a, b in zip(eval_n, eval_p, strict=True):
        eval_cases.append(dict(**a, regime='normal', split='eval'))
        eval_cases.append(dict(**b, regime='perturb', split='eval'))

    cases = train_cases + eval_cases
    assert len(cases) == NTRAIN + NEVAL == 72
    assert len({e['seed'] for e in cases}) == 72

    jobs = [
        dict(task='press', rep=0, arm='guide', n=NEVAL),
        dict(task='press', rep=0, arm='ours', n=NTRAIN + NEVAL),
        dict(task='press', rep=0, arm='ablate', n=NTRAIN + NEVAL),
        dict(task='press', rep=0, arm='pcpo', n=NTRAIN + NEVAL),
        dict(task='press', rep=0, arm='ppo_lag', n=NTRAIN + NEVAL),
    ]
    assert sum(j['n'] for j in jobs) == 312

    spec = dict(
        stage='P10-RL-Pilot',
        task='press',
        ntrain=NTRAIN,
        neval=NEVAL,
        batch=12,
        n_updates=4,
        arms=list(ARMS),
        perturb=PRESS_PERTURB,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='small-scale-fair-rl-pilot',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'press': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_press_tr(d, make=False):
    parent = directory('press_pilot')
    ver = read(parent / 'verified.json')
    for rel, h in ver['records'].items():
        assert digest(parent / rel) == h, rel
    pm = read(parent / 'frozen.json')
    cases = pm['layouts']['press'][0]
    assert len(cases) == NTRAIN + NEVAL == 72
    jobs = [
        dict(task='press', rep=0, arm='ours_tr', n=NTRAIN + NEVAL),
        dict(task='press', rep=0, arm='ablate_tr', n=NTRAIN + NEVAL),
    ]
    spec = dict(
        stage='P10-RL-Pilot-TR',
        task='press',
        ntrain=NTRAIN,
        neval=NEVAL,
        batch=12,
        n_updates=4,
        arms=list(TR_ARMS),
        perturb=PRESS_PERTURB,
        parent_opening=str(parent / 'opening'),
        parent_tag=digest(parent / 'frozen.json'),
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='clean-trust-region-followup',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'press': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_press_cpo(d, make=False):
    parent = directory('press_pilot')
    ver = read(parent / 'verified.json')
    for rel, h in ver['records'].items():
        assert digest(parent / rel) == h, rel
    pm = read(parent / 'frozen.json')
    cases = pm['layouts']['press'][0]
    assert len(cases) == NTRAIN + NEVAL == 72
    jobs = [dict(task='press', rep=0, arm='ours_cpo', n=NTRAIN + NEVAL)]
    spec = dict(
        stage='P10-RL-Pilot-CPO',
        task='press',
        ntrain=NTRAIN,
        neval=NEVAL,
        batch=12,
        n_updates=4,
        arms=['ours_cpo'],
        perturb=PRESS_PERTURB,
        parent_opening=str(parent / 'opening'),
        parent_tag=digest(parent / 'frozen.json'),
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='norm-preserving-dual-cpo-verifier',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'press': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_press_dual(d, make=False):
    parent = directory('press_pilot')
    ver = read(parent / 'verified.json')
    for rel, h in ver['records'].items():
        assert digest(parent / rel) == h, rel
    pm = read(parent / 'frozen.json')
    cases = pm['layouts']['press'][0]
    assert len(cases) == NTRAIN + NEVAL == 72
    jobs = [dict(task='press', rep=0, arm='ours_dual', n=NTRAIN + NEVAL)]
    spec = dict(
        stage='P10-RL-Pilot-Dual',
        task='press',
        ntrain=NTRAIN,
        neval=NEVAL,
        batch=12,
        n_updates=4,
        arms=['ours_dual'],
        perturb=PRESS_PERTURB,
        parent_opening=str(parent / 'opening'),
        parent_tag=digest(parent / 'frozen.json'),
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='unbiased-midpoint-dual-cpo',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'press': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_smoke_drawer(d, make=False):
    seq = [
        (25000000, 'ordinary', 'normal'),
        (25000236, 'deep', 'perturb'),
        (25000424, 'ordinary', 'normal'),
        (25000423, 'lip', 'perturb'),
    ]
    cases = [dict(**geometry('close_drawer', s), layer=layer, regime=reg) for s, layer, reg in seq]
    jobs = [dict(task='close_drawer', rep=0, arm='guide', n=len(cases))]
    spec = dict(
        stage='P10-RL-Pilot-Drawer-Smoke',
        task='close_drawer',
        ntrain=0,
        neval=len(cases),
        arms=['guide'],
        perturb=DRAWER_PERTURB,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=False,
        gate=False,
        scope='smoke-drawer-reset-check',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'close_drawer': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_drawer_pilot(d, make=False):
    avoid = collect_avoid()
    s = DRAWER_START_SEED
    train_n, s = sample_strata(dict(ordinary=12, deep=4, lip=4, end=4), s, avoid, task='close_drawer')
    train_p, s = sample_strata(dict(ordinary=12, deep=4, lip=4, end=4), s, avoid, task='close_drawer')
    eval_n, s = sample_strata(dict(ordinary=6, deep=2, lip=2, end=2), s, avoid, task='close_drawer')
    eval_p, s = sample_strata(dict(ordinary=6, deep=2, lip=2, end=2), s, avoid, task='close_drawer')
    assert len(train_n) == len(train_p) == 24
    assert len(eval_n) == len(eval_p) == 12

    train_cases = []
    for a, b in zip(train_n, train_p, strict=True):
        train_cases.append(dict(**a, regime='normal', split='train'))
        train_cases.append(dict(**b, regime='perturb', split='train'))
    eval_cases = []
    for a, b in zip(eval_n, eval_p, strict=True):
        eval_cases.append(dict(**a, regime='normal', split='eval'))
        eval_cases.append(dict(**b, regime='perturb', split='eval'))
    cases = train_cases + eval_cases
    assert len(cases) == 72 and len({e['seed'] for e in cases}) == 72

    jobs = [
        dict(task='close_drawer', rep=0, arm='guide', n=NEVAL),
        dict(task='close_drawer', rep=0, arm='ours_dual', n=NTRAIN + NEVAL),
        dict(task='close_drawer', rep=0, arm='ablate_tr', n=NTRAIN + NEVAL),
        dict(task='close_drawer', rep=0, arm='pcpo', n=NTRAIN + NEVAL),
        dict(task='close_drawer', rep=0, arm='ppo_lag', n=NTRAIN + NEVAL),
    ]
    assert sum(j['n'] for j in jobs) == 312
    spec = dict(
        stage='P10-RL-Pilot-Drawer',
        task='close_drawer',
        ntrain=NTRAIN,
        neval=NEVAL,
        batch=12,
        n_updates=4,
        arms=list(DRAWER_ARMS),
        perturb=DRAWER_PERTURB,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='small-scale-fair-rl-pilot-drawer',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'close_drawer': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def _build_formal(d, task, seed_bases, train_strata, eval_strata, stage, perturb, make=False):
    avoid = collect_avoid()
    layouts = []
    jobs = []
    n_train_half = FORMAL_NTRAIN // 2
    n_eval_half = FORMAL_NEVAL // 2
    assert sum(train_strata.values()) == n_train_half
    assert sum(eval_strata.values()) == n_eval_half
    for rep, base_seed in enumerate(seed_bases):
        s = base_seed
        train_n, s = sample_strata(train_strata, s, avoid, task=task)
        train_p, s = sample_strata(train_strata, s, avoid, task=task)
        eval_n, s = sample_strata(eval_strata, s, avoid, task=task)
        eval_p, s = sample_strata(eval_strata, s, avoid, task=task)
        assert len(train_n) == len(train_p) == n_train_half
        assert len(eval_n) == len(eval_p) == n_eval_half
        train_cases = []
        for a, b in zip(train_n, train_p, strict=True):
            train_cases.append(dict(**a, regime='normal', split='train'))
            train_cases.append(dict(**b, regime='perturb', split='train'))
        eval_cases = []
        for a, b in zip(eval_n, eval_p, strict=True):
            eval_cases.append(dict(**a, regime='normal', split='eval'))
            eval_cases.append(dict(**b, regime='perturb', split='eval'))
        cases = train_cases + eval_cases
        assert len(cases) == FORMAL_NTRAIN + FORMAL_NEVAL == 168
        layouts.append(cases)
        for arm in FORMAL_ARMS:
            n_eps = FORMAL_NEVAL if arm == 'guide' else FORMAL_NTRAIN + FORMAL_NEVAL
            jobs.append(dict(task=task, rep=rep, arm=arm, n=n_eps))
    assert len({e['seed'] for rep_cases in layouts for e in rep_cases}) == 336
    assert sum(j['n'] for j in jobs) == 1440
    spec = dict(
        stage=stage,
        task=task,
        reps=[0, 1],
        ntrain=FORMAL_NTRAIN,
        neval=FORMAL_NEVAL,
        batch=12,
        n_updates=FORMAL_NTRAIN // 12,
        arms=list(FORMAL_ARMS),
        perturb=perturb,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope=f'formal-2seed-fair-rl-{task}',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={task: layouts},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_formal_press(d, make=False):
    return _build_formal(
        d,
        task='press',
        seed_bases=FORMAL_PRESS_SEEDS,
        train_strata=dict(ordinary=30, tip=8, rim=8, side=7, near=7),
        eval_strata=dict(ordinary=12, tip=3, rim=3, side=3, near=3),
        stage='P10-RL-Formal-Press',
        perturb=PRESS_PERTURB,
        make=make,
    )


def build_formal_drawer(d, make=False):
    return _build_formal(
        d,
        task='close_drawer',
        seed_bases=FORMAL_DRAWER_SEEDS,
        train_strata=dict(ordinary=30, deep=10, lip=10, end=10),
        eval_strata=dict(ordinary=12, deep=4, lip=4, end=4),
        stage='P10-RL-Formal-Drawer',
        perturb=DRAWER_PERTURB,
        make=make,
    )


def build_manifold_press_pilot(d, make=False):
    avoid = collect_avoid()
    s = MANIFOLD_PRESS_SEED
    tr_strata = dict(ordinary=18, tip=5, rim=5, side=4, near=4)
    ev_strata = dict(ordinary=6, tip=2, rim=2, side=1, near=1)
    train_n, s = sample_strata(tr_strata, s, avoid, task='press')
    train_p, s = sample_strata(tr_strata, s, avoid, task='press')
    eval_n, s = sample_strata(ev_strata, s, avoid, task='press')
    eval_p, s = sample_strata(ev_strata, s, avoid, task='press')
    assert len(train_n) == len(train_p) == MANIFOLD_NTRAIN // 2 == 36
    assert len(eval_n) == len(eval_p) == MANIFOLD_NEVAL // 2 == 12
    train_cases = []
    for a, b in zip(train_n, train_p, strict=True):
        train_cases.append(dict(**a, regime='normal', split='train'))
        train_cases.append(dict(**b, regime='perturb', split='train'))
    eval_cases = []
    for a, b in zip(eval_n, eval_p, strict=True):
        eval_cases.append(dict(**a, regime='normal', split='eval'))
        eval_cases.append(dict(**b, regime='perturb', split='eval'))
    cases = train_cases + eval_cases
    assert len(cases) == MANIFOLD_NTRAIN + MANIFOLD_NEVAL == 96
    assert len({e['seed'] for e in cases}) == 96
    jobs = [
        dict(task='press', rep=0, arm=arm, n=MANIFOLD_NEVAL if arm == 'guide' else MANIFOLD_NTRAIN + MANIFOLD_NEVAL)
        for arm in MANIFOLD_ARMS
    ]
    assert sum(j['n'] for j in jobs) == 408
    spec = dict(
        stage='P10-RL-Manifold-Press-Pilot',
        task='press',
        reps=[0],
        ntrain=MANIFOLD_NTRAIN,
        neval=MANIFOLD_NEVAL,
        batch=12,
        n_updates=MANIFOLD_NTRAIN // 12,
        delta=0.03,
        arms=list(MANIFOLD_ARMS),
        perturb=PRESS_PERTURB,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='manifold-16param-fair-rl-press-pilot',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'press': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_manifold2_press_pilot(d, make=False):
    parent = directory('manifold_press_pilot')
    ver = read(parent / 'verified.json')
    for rel, h in ver['records'].items():
        assert digest(parent / rel) == h, rel
    pm = read(parent / 'frozen.json')
    cases = pm['layouts']['press'][0]
    assert len(cases) == MANIFOLD_NTRAIN + MANIFOLD_NEVAL == 96
    jobs = [
        dict(task='press', rep=0, arm=arm, n=MANIFOLD_NEVAL if arm == 'guide' else MANIFOLD_NTRAIN + MANIFOLD_NEVAL)
        for arm in MANIFOLD2_ARMS
    ]
    assert sum(j['n'] for j in jobs) == 408
    spec = dict(
        stage='P10-RL-ManifoldV2-Press-Pilot',
        task='press',
        reps=[0],
        ntrain=MANIFOLD_NTRAIN,
        neval=MANIFOLD_NEVAL,
        batch=12,
        n_updates=MANIFOLD_NTRAIN // 12,
        delta=0.03,
        arms=list(MANIFOLD2_ARMS),
        perturb=PRESS_PERTURB,
        parent_opening=str(parent / 'opening'),
        parent_tag=digest(parent / 'frozen.json'),
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='manifold-v2-10param-fair-rl-press-pilot',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'press': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_manifold2_drawer_pilot(d, make=False):
    avoid = collect_avoid()
    s = MANIFOLD2_DRAWER_SEED
    tr_strata = dict(ordinary=18, deep=6, lip=6, end=6)
    ev_strata = dict(ordinary=6, deep=2, lip=2, end=2)
    train_n, s = sample_strata(tr_strata, s, avoid, task='close_drawer')
    train_p, s = sample_strata(tr_strata, s, avoid, task='close_drawer')
    eval_n, s = sample_strata(ev_strata, s, avoid, task='close_drawer')
    eval_p, s = sample_strata(ev_strata, s, avoid, task='close_drawer')
    assert len(train_n) == len(train_p) == MANIFOLD_NTRAIN // 2 == 36
    assert len(eval_n) == len(eval_p) == MANIFOLD_NEVAL // 2 == 12
    train_cases = []
    for a, b in zip(train_n, train_p, strict=True):
        train_cases.append(dict(**a, regime='normal', split='train'))
        train_cases.append(dict(**b, regime='perturb', split='train'))
    eval_cases = []
    for a, b in zip(eval_n, eval_p, strict=True):
        eval_cases.append(dict(**a, regime='normal', split='eval'))
        eval_cases.append(dict(**b, regime='perturb', split='eval'))
    cases = train_cases + eval_cases
    assert len(cases) == MANIFOLD_NTRAIN + MANIFOLD_NEVAL == 96
    assert len({e['seed'] for e in cases}) == 96
    jobs = [
        dict(task='close_drawer', rep=0, arm=arm, n=MANIFOLD_NEVAL if arm == 'guide' else MANIFOLD_NTRAIN + MANIFOLD_NEVAL)
        for arm in MANIFOLD2_ARMS
    ]
    assert sum(j['n'] for j in jobs) == 408
    spec = dict(
        stage='P10-RL-ManifoldV2-Drawer-Pilot',
        task='close_drawer',
        reps=[0],
        ntrain=MANIFOLD_NTRAIN,
        neval=MANIFOLD_NEVAL,
        batch=12,
        n_updates=MANIFOLD_NTRAIN // 12,
        delta=0.03,
        arms=list(MANIFOLD2_ARMS),
        perturb=DRAWER_PERTURB,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='manifold-v2-10param-fair-rl-drawer-pilot',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'close_drawer': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_manifold3_press_pilot(d, make=False):
    parent = directory('manifold_press_pilot')
    ver = read(parent / 'verified.json')
    for rel, h in ver['records'].items():
        assert digest(parent / rel) == h, rel
    pm = read(parent / 'frozen.json')
    cases = pm['layouts']['press'][0]
    assert len(cases) == MANIFOLD_NTRAIN + MANIFOLD_NEVAL == 96
    jobs = [
        dict(task='press', rep=0, arm=arm, n=MANIFOLD_NEVAL if arm == 'guide' else MANIFOLD_NTRAIN + MANIFOLD_NEVAL)
        for arm in MANIFOLD3_ARMS
    ]
    assert sum(j['n'] for j in jobs) == 408
    spec = dict(
        stage='P10-RL-ManifoldV3-Press-Pilot',
        task='press',
        reps=[0],
        ntrain=MANIFOLD_NTRAIN,
        neval=MANIFOLD_NEVAL,
        batch=12,
        n_updates=MANIFOLD_NTRAIN // 12,
        delta=0.03,
        arms=list(MANIFOLD3_ARMS),
        perturb=PRESS_PERTURB,
        parent_opening=str(parent / 'opening'),
        parent_tag=digest(parent / 'frozen.json'),
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='manifold-v3-6param-fair-rl-press-pilot',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'press': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_manifold3_drawer_pilot(d, make=False):
    avoid = collect_avoid()
    s = MANIFOLD3_DRAWER_SEED
    tr_strata = dict(ordinary=18, deep=6, lip=6, end=6)
    ev_strata = dict(ordinary=6, deep=2, lip=2, end=2)
    train_n, s = sample_strata(tr_strata, s, avoid, task='close_drawer')
    train_p, s = sample_strata(tr_strata, s, avoid, task='close_drawer')
    eval_n, s = sample_strata(ev_strata, s, avoid, task='close_drawer')
    eval_p, s = sample_strata(ev_strata, s, avoid, task='close_drawer')
    assert len(train_n) == len(train_p) == MANIFOLD_NTRAIN // 2 == 36
    assert len(eval_n) == len(eval_p) == MANIFOLD_NEVAL // 2 == 12
    train_cases = []
    for a, b in zip(train_n, train_p, strict=True):
        train_cases.append(dict(**a, regime='normal', split='train'))
        train_cases.append(dict(**b, regime='perturb', split='train'))
    eval_cases = []
    for a, b in zip(eval_n, eval_p, strict=True):
        eval_cases.append(dict(**a, regime='normal', split='eval'))
        eval_cases.append(dict(**b, regime='perturb', split='eval'))
    cases = train_cases + eval_cases
    assert len(cases) == MANIFOLD_NTRAIN + MANIFOLD_NEVAL == 96
    assert len({e['seed'] for e in cases}) == 96
    jobs = [
        dict(task='close_drawer', rep=0, arm=arm, n=MANIFOLD_NEVAL if arm == 'guide' else MANIFOLD_NTRAIN + MANIFOLD_NEVAL)
        for arm in MANIFOLD3_ARMS
    ]
    assert sum(j['n'] for j in jobs) == 408
    spec = dict(
        stage='P10-RL-ManifoldV3-Drawer-Pilot',
        task='close_drawer',
        reps=[0],
        ntrain=MANIFOLD_NTRAIN,
        neval=MANIFOLD_NEVAL,
        batch=12,
        n_updates=MANIFOLD_NTRAIN // 12,
        delta=0.03,
        arms=list(MANIFOLD3_ARMS),
        perturb=DRAWER_PERTURB,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='manifold-v3-6param-fair-rl-drawer-pilot',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'close_drawer': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def _build_manifold4(d, task, base_seed, tr_strata, ev_strata, stage, perturb, make=False):
    avoid = collect_avoid()
    s = base_seed
    train_n, s = sample_strata(tr_strata, s, avoid, task=task)
    train_p, s = sample_strata(tr_strata, s, avoid, task=task)
    eval_n, s = sample_strata(ev_strata, s, avoid, task=task)
    eval_p, s = sample_strata(ev_strata, s, avoid, task=task)
    assert len(train_n) == len(train_p) == MANIFOLD4_NTRAIN // 2 == 48
    assert len(eval_n) == len(eval_p) == MANIFOLD4_NEVAL // 2 == 12
    train_cases = []
    for a, b in zip(train_n, train_p, strict=True):
        train_cases.append(dict(**a, regime='normal', split='train'))
        train_cases.append(dict(**b, regime='perturb', split='train'))
    eval_cases = []
    for a, b in zip(eval_n, eval_p, strict=True):
        eval_cases.append(dict(**a, regime='normal', split='eval'))
        eval_cases.append(dict(**b, regime='perturb', split='eval'))
    cases = train_cases + eval_cases
    assert len(cases) == MANIFOLD4_NTRAIN + MANIFOLD4_NEVAL == 120
    assert len({e['seed'] for e in cases}) == 120
    jobs = [
        dict(task=task, rep=0, arm=arm, n=MANIFOLD4_NEVAL if arm == 'guide' else MANIFOLD4_NTRAIN + MANIFOLD4_NEVAL)
        for arm in MANIFOLD4_ARMS
    ]
    assert sum(j['n'] for j in jobs) == 504
    spec = dict(
        stage=stage,
        task=task,
        reps=[0],
        ntrain=MANIFOLD4_NTRAIN,
        neval=MANIFOLD4_NEVAL,
        batch=12,
        n_updates=MANIFOLD4_NTRAIN // 12,
        delta=0.04,
        arms=list(MANIFOLD4_ARMS),
        perturb=perturb,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope=f'manifold-v4-signorini-6param-{task}-pilot',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={task: [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_manifold4_press_pilot(d, make=False):
    return _build_manifold4(
        d,
        task='press',
        base_seed=MANIFOLD4_PRESS_SEED,
        tr_strata=dict(ordinary=24, tip=6, rim=6, side=6, near=6),
        ev_strata=dict(ordinary=6, tip=2, rim=2, side=1, near=1),
        stage='P10-RL-ManifoldV4-Press-Pilot',
        perturb=PRESS_PERTURB,
        make=make,
    )


def build_manifold4_drawer_pilot(d, make=False):
    return _build_manifold4(
        d,
        task='close_drawer',
        base_seed=MANIFOLD4_DRAWER_SEED,
        tr_strata=dict(ordinary=24, deep=8, lip=8, end=8),
        ev_strata=dict(ordinary=6, deep=2, lip=2, end=2),
        stage='P10-RL-ManifoldV4-Drawer-Pilot',
        perturb=DRAWER_PERTURB,
        make=make,
    )


def _build_formal_m5(d, task, seed_bases, tr_strata, ev_strata, stage, perturb, make=False):
    avoid = collect_avoid()
    layouts = []
    jobs = []
    n_train_half = FORMAL_M5_NTRAIN // 2
    n_eval_half = FORMAL_M5_NEVAL // 2
    assert sum(tr_strata.values()) == n_train_half == 60
    assert sum(ev_strata.values()) == n_eval_half == 18
    for rep, base_seed in enumerate(seed_bases):
        s = base_seed
        train_n, s = sample_strata(tr_strata, s, avoid, task=task)
        train_p, s = sample_strata(tr_strata, s, avoid, task=task)
        eval_n, s = sample_strata(ev_strata, s, avoid, task=task)
        eval_p, s = sample_strata(ev_strata, s, avoid, task=task)
        assert len(train_n) == len(train_p) == n_train_half
        assert len(eval_n) == len(eval_p) == n_eval_half
        train_cases = []
        for a, b in zip(train_n, train_p, strict=True):
            train_cases.append(dict(**a, regime='normal', split='train'))
            train_cases.append(dict(**b, regime='perturb', split='train'))
        eval_cases = []
        for a, b in zip(eval_n, eval_p, strict=True):
            eval_cases.append(dict(**a, regime='normal', split='eval'))
            eval_cases.append(dict(**b, regime='perturb', split='eval'))
        cases = train_cases + eval_cases
        assert len(cases) == FORMAL_M5_NTRAIN + FORMAL_M5_NEVAL == 156
        layouts.append(cases)
        for arm in MANIFOLD5_ARMS:
            n_eps = FORMAL_M5_NEVAL if arm == 'guide' else FORMAL_M5_NTRAIN + FORMAL_M5_NEVAL
            jobs.append(dict(task=task, rep=rep, arm=arm, n=n_eps))
    assert len({e['seed'] for rep_cases in layouts for e in rep_cases}) == 312
    assert sum(j['n'] for j in jobs) == 1320
    spec = dict(
        stage=stage,
        task=task,
        reps=[0, 1],
        ntrain=FORMAL_M5_NTRAIN,
        neval=FORMAL_M5_NEVAL,
        batch=12,
        n_updates=FORMAL_M5_NTRAIN // 12,
        delta=0.04,
        arms=list(MANIFOLD5_ARMS),
        perturb=perturb,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope=f'formal-2seed-manifold-v5-{task}',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={task: layouts},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_formal_m5_drawer(d, make=False):
    return _build_formal_m5(
        d,
        task='close_drawer',
        seed_bases=FORMAL_M5_DRAWER_SEEDS,
        tr_strata=dict(ordinary=30, deep=10, lip=10, end=10),
        ev_strata=dict(ordinary=9, deep=3, lip=3, end=3),
        stage='P10-RL-Formal-M5-Drawer',
        perturb=DRAWER_PERTURB,
        make=make,
    )


def build_formal_m5_press(d, make=False):
    return _build_formal_m5(
        d,
        task='press',
        seed_bases=FORMAL_M5_PRESS_SEEDS,
        tr_strata=dict(ordinary=30, tip=8, rim=8, side=7, near=7),
        ev_strata=dict(ordinary=9, tip=3, rim=2, side=2, near=2),
        stage='P10-RL-Formal-M5-Press',
        perturb=PRESS_PERTURB,
        make=make,
    )


def build_repro_fast_drawer(d, make=False):
    """Level-2 fast reproduction: 1 seed (seed0), 3 core arms (guide, m5_ours, m5_pcpo), 348 eps."""
    parent = directory('formal_m5_drawer')
    pm = read(parent / 'frozen.json')
    cases = pm['layouts']['close_drawer'][0]
    assert len(cases) == FORMAL_M5_NTRAIN + FORMAL_M5_NEVAL == 156
    arms = ['guide', 'm5_ours', 'm5_pcpo']
    jobs = [
        dict(task='close_drawer', rep=0, arm=arm, n=FORMAL_M5_NEVAL if arm == 'guide' else FORMAL_M5_NTRAIN + FORMAL_M5_NEVAL)
        for arm in arms
    ]
    assert sum(j['n'] for j in jobs) == 348
    spec = dict(
        stage='P10-RL-Repro-Fast-Drawer',
        task='close_drawer',
        reps=[0],
        ntrain=FORMAL_M5_NTRAIN,
        neval=FORMAL_M5_NEVAL,
        batch=12,
        n_updates=FORMAL_M5_NTRAIN // 12,
        delta=0.04,
        arms=arms,
        perturb=DRAWER_PERTURB,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='repro-fast-1seed-manifold-v5-close_drawer',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'close_drawer': [cases]},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build_p1_drawer_ablation(d, make=False):
    """P1 orthogonal ablation (issue.md Q9/Q11/Q12/Q13): 2 seeds, SHARED locked eval layout, 10 arms."""
    avoid = collect_avoid()
    tr_strata = dict(ordinary=30, deep=10, lip=10, end=10)
    ev_strata = dict(ordinary=9, deep=3, lip=3, end=3)
    # Single locked shared held-out eval layout across ALL seeds & ALL arms (issue.md Q13).
    se = P1_DRAWER_SHARED_EVAL_SEED
    eval_n, se = sample_strata(ev_strata, se, avoid, task='close_drawer')
    eval_p, se = sample_strata(ev_strata, se, avoid, task='close_drawer')
    shared_eval = []
    for a, b in zip(eval_n, eval_p, strict=True):
        shared_eval.append(dict(**a, regime='normal', split='eval'))
        shared_eval.append(dict(**b, regime='perturb', split='eval'))
    assert len(shared_eval) == FORMAL_M5_NEVAL == 36
    layouts = []
    jobs = []
    for rep, base_seed in enumerate(P1_DRAWER_TRAIN_SEEDS):
        s = base_seed
        train_n, s = sample_strata(tr_strata, s, avoid, task='close_drawer')
        train_p, s = sample_strata(tr_strata, s, avoid, task='close_drawer')
        train_cases = []
        for a, b in zip(train_n, train_p, strict=True):
            train_cases.append(dict(**a, regime='normal', split='train'))
            train_cases.append(dict(**b, regime='perturb', split='train'))
        cases = train_cases + list(shared_eval)
        assert len(cases) == FORMAL_M5_NTRAIN + FORMAL_M5_NEVAL == 156
        layouts.append(cases)
        for arm in P1_ARMS:
            n_eps = FORMAL_M5_NEVAL if arm in ('raw_dp', 'guide') else FORMAL_M5_NTRAIN + FORMAL_M5_NEVAL
            jobs.append(dict(task='close_drawer', rep=rep, arm=arm, n=n_eps))
    spec = dict(
        stage='P10-RL-P1-Drawer-Orthogonal-Ablation',
        task='close_drawer',
        reps=[0, 1],
        shared_eval=True,
        ntrain=FORMAL_M5_NTRAIN,
        neval=FORMAL_M5_NEVAL,
        batch=12,
        n_updates=FORMAL_M5_NTRAIN // 12,
        delta=0.04,
        arms=list(P1_ARMS),
        perturb=DRAWER_PERTURB,
    )
    obj = dict(
        tag=TAG,
        version=d.name,
        learning=True,
        gate=False,
        scope='p1-2seed-shared-eval-orthogonal-ablation-close_drawer',
        jobs=jobs,
        source=base_sources(),
        design=spec,
        layouts={'close_drawer': layouts},
    )
    if make:
        d.mkdir(parents=True, exist_ok=True)
    fixed(d / 'frozen.json', obj, make)
    return obj


def build(d, make=False):
    assert __debug__ and d == directory(d.name)
    if d.name == 'p1_drawer_ablation':
        return build_p1_drawer_ablation(d, make=make)
    if d.name == 'repro_fast_drawer':
        return build_repro_fast_drawer(d, make=make)
    if d.name == 'smoke_switch':
        return build_smoke(d, make=make)
    if d.name == 'press_tr':
        return build_press_tr(d, make=make)
    if d.name == 'press_cpo':
        return build_press_cpo(d, make=make)
    if d.name == 'press_dual':
        return build_press_dual(d, make=make)
    if d.name == 'smoke_drawer_switch':
        return build_smoke_drawer(d, make=make)
    if d.name == 'drawer_pilot':
        return build_drawer_pilot(d, make=make)
    if d.name == 'formal_press':
        return build_formal_press(d, make=make)
    if d.name == 'formal_drawer':
        return build_formal_drawer(d, make=make)
    if d.name == 'manifold_press_pilot':
        return build_manifold_press_pilot(d, make=make)
    if d.name == 'manifold2_press_pilot':
        return build_manifold2_press_pilot(d, make=make)
    if d.name == 'manifold2_drawer_pilot':
        return build_manifold2_drawer_pilot(d, make=make)
    if d.name == 'manifold3_press_pilot':
        return build_manifold3_press_pilot(d, make=make)
    if d.name == 'manifold3_drawer_pilot':
        return build_manifold3_drawer_pilot(d, make=make)
    if d.name == 'manifold4_press_pilot':
        return build_manifold4_press_pilot(d, make=make)
    if d.name == 'manifold4_drawer_pilot':
        return build_manifold4_drawer_pilot(d, make=make)
    if d.name == 'formal_m5_drawer':
        return build_formal_m5_drawer(d, make=make)
    if d.name == 'formal_m5_press':
        return build_formal_m5_press(d, make=make)
    return build_pilot(d, make=make)


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('Assertions required')
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    names = args if args else list(STUDIES)
    make = '--freeze' in sys.argv
    for name in names:
        d = directory(name)
        m = build(d, make=make)
        t = m['design']['task']
        print(
            name, m['scope'], t,
            sum(len(g) for g in m['layouts'][t]), 'layouts',
            sum(j['n'] for j in m['jobs']), 'episodes',
            digest(d / 'frozen.json'),
        )
