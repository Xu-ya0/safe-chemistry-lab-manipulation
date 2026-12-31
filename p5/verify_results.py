"""Read-only validation of the Our-V1 P5.1 pilot and all published tables.

Run from Our-V1-Universal with python -m p5.verify_results --slow.
--slow additionally reconstructs every update from stored training traces.
No data collection and no write access to model or output files is needed.
"""
import csv
import math
import re
import sys
from pathlib import Path
from scipy.stats import binomtest
import torch

from p1.report import read, lines
from p4 import history, risk
from p5.protocol import (HERE, ROOT, U, SCENES, METHODS, REPS, EVAL, LIMIT, BATCH,
                         seed_at, digest, folder)
from p5.analysis import load_ck
from p5.report import collect, score, render, uniform, OUT
from p5.schedule import jobs

PILOT = '62e2063709bbe82a20eea17c369e9d14d8b093e1f308605f8945dfdb786830cb'
PREFIX = '589886ed6c9d70b782e971bf09f9595f891a500e744ff74edf17af17217f13d3'
ORIGINAL = 'dfcbe1ac1033a74717db60ac09a1cf0a760b4513a4f09d8691852c1bc926f52e'


def historical_data():
    """Trace every historical record to a training episode on disk."""
    assert digest(U/'p4/pilot/manifest.json') == ORIGINAL
    assert digest(ROOT / 'manifest.json') == PILOT
    assert digest(ROOT / 'collection.json') == PREFIX
    assert read(ROOT / 'collection.json')['source'] == ORIGINAL
    assert read(ROOT / 'manifest.json')['tag'] == PREFIX
    used = set()
    for task in SCENES:
        for kind, count in [('fit', 256), ('check', 192)]:
            file = history.data(task, kind)
            meta = read(file.with_suffix('.json'))
            assert meta['file'] == digest(file)
            assert meta['source'] == digest(Path(history.__file__))
            batch = load_ck(file)
            assert batch['records'] == meta['records']
            assert len(batch['records']) == count
            assert sum(r['n'] for r in batch['records']) == len(batch['X'])
            expected = []
            for d, n, start in history.groups(task, kind):
                raw = d / 'episodes.jsonl'
                assert read(d / 'complete.json')['sha256'] == digest(raw)
                for j, episode in enumerate(lines(raw)[:n]):
                    p = d / f'ep{j:04d}.npz'
                    assert episode['phase'] == 'train' and episode['seed'] == start+j
                    assert p not in used
                    used.add(p)
                    expected.append((str(p.relative_to(U)), digest(p), start+j, d.name,
                                     episode['steps'], episode['success'], episode['exceed']))
            actual = [(r['path'], r['sha'], r['seed'], r['arm'], r['n'], r['success'], r['exceed'])
                      for r in batch['records'] if r['phase'] == 'train']
            assert actual == expected and len(actual) == count
            del batch
        for dual in (False, True):
            ck = load_ck(risk.warm_path(task, dual))
            assert ck['source'] == digest(Path(risk.__file__))
            assert ck['historical'] == digest(history.data(task, 'fit'))
            assert ck['look'] == 12 and ck['dual'] == dual and ck['updates'] == 900
    assert len(used) == 896


def audit_inputs(groups):
    train = set()
    evaluation = set()
    for (i, t, a), rows in groups.items():
        assert len(rows) == 48 and (i,t,a) in set(jobs())
        prefix = folder(i,t,'prefix')
        hashes = [digest(prefix / f'ep{j:04d}.npz') for j in range(BATCH)]
        assert hashes == [r['sha'] for r in read(prefix / 'complete.json')['checks']]
        assert hashes == read(folder(i,t,a) / 'prefix.json')['episodes']
        assert hashes == [r['sha'] for r in rows[:BATCH]]
        for j, r in enumerate(rows):
            assert (r['task'], r['arm'], r['rep'], r['episode']) == (t,a,i,j)
            assert r['seed'] == seed_at(i,24,j)
            assert r['phase'] == ('train' if j < 24 else 'eval')
            assert r['success'] == (r['longest'] >= 60)
            assert r['limit'] == LIMIT == 10.
            assert r['exceed'] == (r['peak'] > LIMIT)
            assert r['safe'] == (r['success'] and 0 < r['peak'] <= LIMIT)
            assert r['zero_tip_success'] == (r['success'] and r['peak'] == 0)
            assert not (r['guard_penalty'] or r['pre'] or r['post'])
            (train if j < 24 else evaluation).add((t,r['seed']))
    assert not (train & evaluation)
    if len(groups) == 16:
        assert len(train) == len(evaluation) == 96
        done = read(ROOT / 'done.json')
        assert done['manifest'] == PILOT and done['long_training'] is False


def exact(x, n, side):
    return 1. if n == 0 else float(binomtest(x,n,p=.5,alternative=side).pvalue)


def check_recomputed_diagnostics(groups):
    """Check logged intervention metrics independently of reading the actor checkpoint."""
    from p5.batch import initial, reconstruct
    for (i,t,a),rows in groups.items():
        if a not in ('ours','ablate'):
            continue
        d = folder(i,t,a)
        records = lines(d/'updates.jsonl')
        policy = initial(i,t,a)
        for j,record in enumerate(records):
            batch = rows[j*BATCH:(j+1)*BATCH]
            assert len(batch)==BATCH and all(r['phase']=='train' for r in batch)
            policy.begin(batch[-1]['seed'])
            actual = policy.update(reconstruct(d,batch))
            # Equal random seeds and two CPU threads, as in the simulator.
            # Include the same-direction shuffle, fixed heads and step-size checks.
            assert set(record)==set(actual)
            for k in record:
                assert record[k] == actual[k], (i,t,a,j,k,record[k],actual[k])
            policy.restore(load_ck(d/f'backup/update_{j+1:02d}.pt')['policy'])


def independent_pairs(groups, stats, comparisons):
    by_seed = {}
    for (i,t,a), rows in groups.items():
        for r in rows:
            if r['phase'] == 'eval':
                key = (t,a,i,r['seed'])
                assert key not in by_seed
                by_seed[key] = r
    for (t,a), s in stats.items():
        rows = [r for (task,arm,_,_),r in by_seed.items() if (task,arm)==(t,a)]
        assert s['n'] == len(rows)
        for k in ('safe','success','exceed','zero_tip_success','target_safe','palm_over'):
            assert s[k] == sum(r[k] for r in rows)
        for k in ('energy','work','peak'):
            assert math.isclose(s[k],math.fsum(r[k] for r in rows) / len(rows))
    for c in comparisons:
        t,a = c['task'],c['opponent']
        q = [(r,by_seed[t,a,i,seed]) for (task,b,i,seed),r in by_seed.items()
             if (task,b) == (t,'ours') and (t,a,i,seed) in by_seed]
        assert len(q) == c['n'] == EVAL*len(c['reps'])
        wins = sum(r['safe'] and not v['safe'] for r,v in q)
        losses = sum(v['safe'] and not r['safe'] for r,v in q)
        n = wins+losses
        assert (wins,losses,len(q)-n)==(c['wins'],c['losses'],c['ties'])
        per_rep = [sum(int(r['safe'])-int(v['safe']) for r,v in q if r['rep']==i)
                   for i in c['reps']]
        assert per_rep==c['per_rep'] and wins-losses==c['net']
        assert math.isclose(c['one_sided'],exact(wins,n,'greater'))
        assert math.isclose(c['two_sided'],exact(wins,n,'two-sided'))
        success = sum(int(r['success'])-int(v['success']) for r,v in q)
        over = sum(int(r['exceed'])-int(v['exceed']) for r,v in q)
        ok = (len(q)==48 and min(per_rep)>0 and wins-losses>=5 and
              exact(wins,n,'greater')<=.05 and success>=-1 and over<=0)
        assert ok == c['pass_vs_baseline']


def csv_matches(path, rows):
    if not rows:
        assert not path.exists(), path
        return
    with path.open(encoding='utf-8', newline='') as f:
        got = list(csv.DictReader(f))
    assert len(got) == len(rows), path
    for i, (observed,expected) in enumerate(zip(got, rows, strict=True)):
        for k, v in expected.items():
            assert observed[k] == ('' if v is None else str(v)), (path, i, k)
        assert set(observed) == set(expected), path


def outputs(groups, updates, checks, target):
    stats, reps, cmp, mech, paired, bad, gate = score(groups, updates, checks)
    independent_pairs(groups,stats,cmp)
    ev = [r for group in groups.values() for r in group if r['phase']=='eval']
    assert ev == lines(target/'evaluation.jsonl')
    for name, rows in [
        ('summary', list(stats.values())), ('replicates', reps), ('paired', cmp),
        ('mechanism', mech), ('updates', uniform(updates)), ('paired_episodes', paired),
        ('limits', checks), ('flags', bad),
        ('evaluation', [{k:v for k,v in r.items() if k not in ('opening','initial')} for r in ev])
    ]:
        csv_matches(target/(name+'.csv'), rows)
    assert gate == read(target/'decision.json') and not gate['long_queued']
    assert render(stats,reps,cmp,mech,gate,updates) == (target/'README.md').read_text()
    if gate['complete']:
        assert len(ev)==384 and len(updates)==32 and len(paired)==288 and len(checks)==768
        assert len(cmp)==6 and gate['passed']==all(v['passed'] for v in gate['tasks'].values())
    return gate


def supplemental(groups, updates):
    from p5 import development
    from p5.coverage import analyze as coverage
    from p5.attribution import swap
    from p5.failure import analyze
    from p5.risk_check import cross, summarize
    from p5.steering import analyze as steering
    from p5.deployment_check import analyze as deployment
    from p5.sensitivity import analyze as sensitivity, render as sensitivity_md
    from p5.approach import analyze as approach, render as approach_md
    from p5.contact import analyze as contact, render as contact_md
    from p5.common_step import analyze as common_step, render as common_md
    common = common_step(groups)
    assert len(common)==32
    csv_matches(OUT/'common_step.csv',common)
    assert (OUT/'common_step.md').read_text() == common_md(common)
    data=contact(groups)
    assert len(data[0])==384 and len(data[1])==8
    for name, rows in zip(('episodes','summary','pairs'),data,strict=True):
        csv_matches(OUT/f'contact_{name}.csv',rows)
    assert (OUT/'contact.md').read_text() == contact_md(*data)
    motion = approach(groups)
    for name, rows in zip(('history_direction','history_direction_summary','approach','approach_pairs'),motion,strict=True):
        csv_matches(OUT/(name+'.csv'),rows)
    assert (OUT/'approach.md').read_text() == approach_md(*motion)
    secondary = sensitivity(groups)
    for name, rows in zip(('criteria','energy_pairs','energy_split'), secondary, strict=True):
        csv_matches(OUT/(name+'.csv'),rows)
    assert (OUT/'sensitivity.md').read_text() == sensitivity_md(*secondary)
    data, agg, discordant = analyze(groups)
    for name, rows in [('events',data),('failure_counts',agg),('exceptions',discordant)]:
        csv_matches(OUT/(name+'.csv'),rows)
    windows = cross(groups)
    csv_matches(OUT/'risk_windows.csv',windows)
    csv_matches(OUT/'risk_order.csv',summarize(windows))
    factors = [r for t in SCENES for i in REPS for r in swap(i,t)]
    csv_matches(OUT/'factorial.csv',factors)
    audit, stage = steering(groups)
    csv_matches(OUT/'steering.csv',audit)
    csv_matches(OUT/'steering_summary.csv',stage)
    csv_matches(OUT/'deployment.csv',deployment(groups))
    sampled = coverage(groups, updates)
    csv_matches(OUT/'optimizer.csv',sampled)
    assert len(sampled)==32 and all(r['frames']==r['used'] for r in sampled)
    for stem in ('paired',):
        for ext, header in [('png',b'\x89PNG'),('pdf',b'%PDF-')]:
            assert (OUT/(stem+'.'+ext)).read_bytes().startswith(header)
    detail=development.summary()
    csv_matches(HERE/'development.csv',detail)
    assert (HERE/'development.md').read_text()==development.render(detail)
    development.link_parameters()
    for p in [HERE/'README.md', HERE/'METHOD.md', HERE/'development.md', *OUT.glob('*.md')]:
        for url in re.findall(r'\]\(([^)]+)\)', p.read_text()):
            if url.startswith(('http://','https://','#')):
                continue
            assert (p.parent/url.split('#')[0]).exists(), (p, url)


def main():
    if not __debug__:
        raise RuntimeError('Do not disable assertions during verification')
    torch.set_num_threads(2)
    historical_data()
    partial = '--partial' in sys.argv
    groups, updates, checks = collect('--slow' in sys.argv, complete=not partial)
    audit_inputs(groups)
    if '--slow' in sys.argv:
        check_recomputed_diagnostics(groups)
    gate = outputs(groups, updates, checks, HERE/'progress' if partial else OUT)
    if not partial:
        supplemental(groups, updates)
    print(f"Verified {len(groups)}/16 groups, {len(groups)*EVAL} evaluations, "
          f"{len(updates)} updates and 896 train-only historical records. "
          f"Flags={gate['flagged_attempts']}, gate={gate['passed']}, long_queued=False.")


if __name__ == '__main__':
    main()
