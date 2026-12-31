"""Read-only cross-check of the completed P9 experiment using the standard library.

This complements the individual slow model and simulator checks. Recounts
the two panels, including matched non-learning controls and the separate
repeatability audit. Does not modify or launch an experiment.
"""
import csv
import hashlib
import json
import math
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
TASKS = ('close_drawer', 'press')
LEARNED = ('ours', 'ablate', 'pcpo', 'ppo_lag')
ARMS = LEARNED + ('guide',)
PANELS = ('results', 'challenge')


def read(name):
    return json.loads((BASE / name).read_text())


def rows(name):
    with (BASE / name).open(newline='') as f:
        return list(csv.DictReader(f))


def records(folder):
    return [json.loads(line) for line in (folder / 'evaluation.jsonl').read_text().splitlines()]


def unique(items, keys):
    d = {tuple(r[k] for k in keys): r for r in items}
    assert len(items) == len(d), (keys, len(items), len(d))
    return d


def outcome(x):
    peak = x['peak']
    assert x['limit'] == 10 and 0 <= peak < math.inf and x['steps'] > 0
    assert x['phase'] == 'eval' and x['pair_ok']
    assert (peak > 10) == x['exceed']
    assert (x['success'] and 0 < peak <= 10) == x['safe']
    assert (x['safe'] and not x['palm_over']) == x['measured_safe']
    assert (x['target_safe'] and not x['non_target']) == x['clean_target_safe']
    assert not x['target_safe'] or x['measured_safe']
    assert 0 <= x['work'] < math.inf and 0 <= x['energy'] < math.inf


def check_summary(g, s):
    assert len(g) == int(s['n']) == 48
    for k in ('success', 'exceed', 'safe', 'palm_over', 'target_safe', 'clean_target_safe', 'measured_safe'):
        assert sum(r[k] for r in g) == int(s[k]), (k, s['task'], s['arm'])
    for k in ('energy', 'work', 'peak'):
        assert math.isclose(math.fsum(r[k] for r in g) / len(g), float(s[k]), abs_tol=1e-8)


def compare(g, other, p):
    diff = [int(a['safe']) - int(b['safe']) for a, b in zip(g, other, strict=True)]
    w, l = diff.count(1), diff.count(-1)
    assert (w, l, w-l, diff.count(0)) == tuple(int(p[k]) for k in ('wins', 'losses', 'net', 'ties'))
    n = w + l
    one = sum(math.comb(n, x) for x in range(w, n+1)) / 2**n
    two = min(1, 2 * sum(math.comb(n, x) for x in range(min(w, l)+1)) / 2**n)
    assert math.isclose(float(p['one_sided']), one) and math.isclose(float(p['two_sided']), two)
    split = [sum(diff[:24]), sum(diff[24:])]
    assert json.loads(p['per_rep']) == split
    delta = lambda k: sum(int(a[k])-int(b[k]) for a, b in zip(g, other, strict=True))
    return min(split) > 0 and w-l >= 5 and one <= .05 and delta('success') >= -1 and delta('exceed') <= 0


def panel(name, controls=True):
    d = BASE / name
    arms = ARMS if controls else LEARNED
    raw = records(d)
    summaries = rows(d/'summary.csv')
    paired = unique(rows(d/'paired.csv'), ('task','opponent'))
    assert len(raw) == 384 and len(summaries) == 8 and len(paired) == 6
    if controls:
        gd = d/'reference' if name == 'challenge' else BASE/'reference'
        gs = rows(gd / 'summary.csv')
        guide = records(gd)
        assert len(guide) == 96 and all(r['arm'] == 'guide' for r in guide)
        raw.extend(guide)
        summaries += [s for s in gs if s['arm'] == 'guide']
    s = unique(summaries, ('task', 'arm'))
    z = unique(raw, ('task', 'arm', 'rep', 'seed'))
    starts = read('starts.json')
    held = read('challenge/starts.json')['tasks']
    gate = read('results/decision.json')
    assert len(z) == 96*len(arms) and len(s) == len(arms)*2
    for r in raw:
        outcome(r)
    for t in TASKS:
        seen = set()
        order = []
        for i in range(2):
            sets = starts[t][str(i)]
            assert [r['seed'] for r in sets['challenge']] == [r['seed'] for r in held[t][str(i)]]
            for phase in ('train', 'ordinary', 'challenge'):
                ids = [r['seed'] for r in sets[phase]]
                assert len(ids) == len(set(ids)) == 24 and not seen.intersection(ids)
                seen.update(ids)
                if phase == ('ordinary' if name == 'results' else 'challenge'):
                    order.extend((i, seed) for seed in ids)
                    for seed in ids:
                        first = [z[t,a,i,seed]['opening'] for a in arms]
                        for k in ('cache', 'cpu', 'gpu', 'pose', 'plan'):
                            assert len({r[k] for r in first}) == 1, (name,t,i,seed,k)
        groups = {a: [z[t,a,i,seed] for i,seed in order] for a in arms}
        for a,g in groups.items():
            check_summary(g, s[t,a])
        passes = {a: compare(groups['ours'], groups[a], paired[t,a]) for a in LEARNED[1:]}
        if name == 'results':
            check = gate['tasks'][t]
            assert check['pass_vs'] == passes
            limits = t != 'close_drawer' or (int(s[t,'ours']['safe']) / 48 >= .8 and int(s[t,'ours']['exceed']) / 48 <= .12)
            assert check['limits_ok'] == limits and check['ready'] and check['mechanism']
            assert check['passed'] == (all(passes.values()) and limits)
    assert gate['complete'] and gate['verified_arms'] == 16 and gate['flagged_attempts'] == 0
    assert gate['passed'] == all(gate['tasks'][t]['passed'] for t in TASKS)
    assert not gate['passed'] and not gate['long_queued']
    return z


def updates():
    key = ('task','arm','rep','update')
    u = unique(rows('results/updates.csv'), key)
    h = unique(rows('post/pathways.csv'), key)
    assert u.keys() == h.keys() and len(u) == 32
    assert set(u) == {(t,a,i,j) for t in TASKS for a in LEARNED for i in ('0','1') for j in ('1','2')}
    for k,r in u.items():
        a = h[k]
        assert int(r['frame_visits']) == int(r['used_frames']) == int(a['frames']) > 0
        assert r['accepted'] == 'True' and 0 <= float(r['total_kl']) <= .005001
        assert int(a['episodes']) == 12 and int(a['over']) == 0
        if r['arm'] == 'pcpo':
            assert a['projection_used'] == 'False'
        else:
            assert float(a['penalty']) == 0 and a['pg_unchanged_if_zero_cost'] == 'True'
            assert 0 <= float(r['gradient_check']) < 1e-5
        if r['arm'] == 'ours':
            assert a['single_prediction_changes_actor'] == 'True'
            if r['update'] == '1':
                assert a['recreated_single_head'] == 'True'
    x = rows('results/deployment.csv')
    assert len(x) == 4 and all(int(r['changed_commands']) == 0 and int(r['changed_forecasts']) > 0 for r in x)
    return sum(int(r['used_frames']) for r in u.values())


def repeats(z):
    matches = unique(rows('repeat/first_differences.csv'), ('task','rep','seed'))
    totals = unique(rows('repeat/repeatability.csv'), ('task','rep'))
    expected = {(t,str(i),str(seed)) for t,a,i,seed in z if a == 'ours'}
    assert set(matches) == expected and len(matches) == 96 and len(totals) == 6
    for (t,i,seed),r in matches.items():
        assert int(r['original']) == z[t,'ours',int(i),int(seed)]['safe']
        assert int(r['repeated']) in (0,1)
        assert int(r['diff']) == int(r['repeated']) - int(r['original'])
    for (t,i),s in totals.items():
        g = [r for (task,j,_),r in matches.items() if t == task and i in (j,'all')]
        assert len(g) == int(s['n']) == (48 if i == 'all' else 24)
        for k in ('original','repeated','cameras_changed','pose_changed','plan_changed','only_camera_and_plan'):
            assert sum(int(r[k]) for r in g) == int(s[k])
        assert sum(abs(int(r['diff'])) for r in g) == int(s['flips'])


def crosscheck(data):
    roll = rows('post/rolling.csv')
    hits = rows('post/rolling_pairs.csv')
    key = ('split','task','arm','rep','seed','link')
    labels = {'results':'普通', 'challenge':'困难'}
    expected = {}
    for name, z in data.items():
        for (t,a,i,seed),r in z.items():
            if a == 'guide':
                continue
            for link, channel in [('指尖','exceed'), ('掌部','palm_over')]:
                if t == 'press' or link == '指尖':
                    expected[labels[name],t,a,str(i),str(seed),link] = int(r[channel])
    assert {k:int(r['event']) for k,r in unique(roll,key).items()} == expected
    assert set(unique(hits,key)) == {k for k,y in expected.items() if y}
    assert len(rows('post/stages.csv')) == 768 and len(rows('post/authority.csv')) == 960
    meta = read('post/overview.json')
    digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    for f,h in meta['source'].items():
        assert digest(BASE / f) == h
    for f,h in meta['results'].items():
        assert digest(BASE / 'post' / f) == h
    assert meta['script'] == digest(BASE/'post/overview.py')
    return len(hits)


def links():
    doc = [BASE/'README.md', BASE/'protocol.md', BASE/'post/resume_0001/README.md']
    for folder in ('results','post','challenge','challenge/reference','reference','repeat','probes','advance',
                   'post/recovery','post/vision'):
        doc.extend((BASE/folder).glob('*.md'))
    for p in doc:
        for ref in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' not in ref and not ref.startswith('#'):
                assert (p.parent / ref.split('#')[0]).exists(), (p, ref)
    return len(doc)


def documents():
    sig = read('post/P9_summary.json')
    sha = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    assert sha(BASE/'post/P9_summary.pdf') == sig['report']
    assert all(sha(BASE/k) == v for k,v in sig['input'].items())
    live = rows('post/replan.csv')
    assert len(live) == 96 and len(unique(live, ('task','rep','seed'))) == 96
    assert all(float(r['reconstruction']) < 2.e-6 for r in live)
    stage = unique(rows('post/stage_summary.csv'), ('distribution','task','arm'))
    assert len(stage) == 16
    for (where,t,a),r in stage.items():
        assert sum(int(r[k]) for k in ('loss_early','loss_after','short_time','interrupted','over','zero','safe')) == 48
    p = stage['hard','press','ours']
    assert [int(p[k]) for k in ('loss_early','loss_after','short_time','miss_no_tip')] == [5,1,4,6]
    assert sum(int(stage[d,'close_drawer','ours']['loss_after']) for d in ('standard','hard')) == 4
    reach = rows('post/reachability.csv')
    assert len(reach) == 292
    assert sum(int(r['frames']) for r in reach if r['stage']=='末60帧') == 240
    assert sum(int(r['frames'])>0 for r in reach if r['panel']=='训练' and r['task']=='close_drawer') == 1
    coupling=rows('post/coupling.csv')
    assert len(coupling)==len(unique(coupling,('seed','frame')))==240
    assert all(float(x['x'])<0 for x in coupling)
    assert [sum(float(x[k])>0 for x in coupling)
            for k in ('match','mm1','mm2','mm5','free')]==[0,3,45,230,240]


def supplements():
    root=BASE/'post/recovery'
    d=read(root/'frozen.json')
    sha=lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
    assert all(sha(BASE.parent/k)==v for k,v in d['inputs'].items())
    assert not d['learning'] and not d['visual_replanning']
    for t,n in zip(TASKS,(65,146)):
        r=read(root/(t+'_decision.json'))
        folder=root/'windows'/t
        assert r['source']==sha(root/'frozen.json') and not r['long_training']
        assert r['n']==n and r['branches']==8*n and r['records']==sha(folder/'records.json')
        assert sha(folder/'windows.json')==d['tasks'][t]['windows']==sha(BASE/'probes/windows'/t/'windows.json')
        assert len(read(folder/'records.json'))==n
        cases=rows(root/(t+'_cases.csv'))
        assert len(cases)==n*6==len(unique(cases,('seed','option')))
        criteria=rows(root/(t+'_criteria.csv'))
        assert len(criteria)==4 and [s['option'] for s in criteria if s['qualifies']=='True']==r['passed']
    root=BASE/'post/vision'
    frozen=read(root/'frozen.json')
    assert frozen['train_only'] and not frozen['outcomes']
    assert all(sha(BASE.parent.parent/k)==v for k,v in frozen['files'].items())
    cs=unique(rows(root/'cases.csv'),('task','seed'))
    ss=unique(rows(root/'summary.csv'),('task','mode'))
    assert len(cs)==96 and len(ss)==16
    for t in TASKS:
        d=read(root/t/'done.json')
        assert d['tag']==sha(root/'frozen.json') and len(d['outputs'])==len(frozen['tasks'][t])==48
        for meta in frozen['tasks'][t]:
            key=str(meta['seed'])
            q=cs[t,key]
            assert int(q['rep'])==meta['rep'] and float(q['pose_err'])<=1.e-7 and float(q['scene_err'])<=1.e-6
            assert q['source']==d['outputs'][key+'.npz']==sha(root/t/(key+'.npz'))
        for mode in ('same','cam1','cam2','pair','box3','box5','shift3','shift5'):
            m=ss[t,mode]
            z=sorted(float(q[mode]) for q in cs.values() if q['task']==t)
            assert len(z)==int(m['n'])==48 and math.isclose(float(m['median']),(z[23]+z[24])/2)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without Python optimization flags.')
    data = {name:panel(name) for name in PANELS}
    frames = updates()
    repeats(data['challenge'])
    events = crosscheck(data)
    documents()
    supplements()
    print(f'P9 checked: 32 updates, {frames} frame reads, 768 comparisons, 192 controls, 96 repeats, '
          f'{events} load events, 211 training windows, 96 camera checks, {links()} linked documents. Both gates failed. No long run queued.')
