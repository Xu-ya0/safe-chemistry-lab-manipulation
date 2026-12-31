"""Recover only stable, pre-existing training trajectories. No outcome selection."""
from pathlib import Path
from collections import Counter
import random,torch,numpy as np
from p1.report import lines,read
from p6.boundary.windows import source as old_source
from p6.geometry.samples import raw_data
from p6.windows import state_hash
from p8.protocol import U,DT,SCENES,METHODS,REPS,LIMIT,atomic,digest,dump
from p8.analysis import load_ck
from p8.servo.features import start
from p9.probes.directions import OPTIONS

HERE=Path(__file__).resolve().parent
SHEET=HERE/'windows'

def train(t):
    for f,r in raw_data(t):
        if r['version'] in ('p3','p4','p5'):
            yield f,r
    for v in ('p7','p8'):
        for i in REPS:
            for a in METHODS:
                d=U/v/'pilot'/f'seed{i}'/t/a
                m=read(d/'complete.json')
                assert digest(d/'episodes.jsonl')==m['signatures']['episodes.jsonl']
                assert m['ntrain']==24 and m['audit']==digest(d/'verified.json')
                for j,r in enumerate(lines(d/'episodes.jsonl')[:24]):
                    if j<12 and a!='ours':continue
                    assert r['phase']=='train' and r['episode']==j
                    yield d/f'ep{j:04d}.npz',dict(r,rep=i,arm=a,version=v)

def source(t,r):
    if r['version'] in ('p3','p4','p5'):return old_source(t,r)
    assert r['version'] in ('p7','p8') and r['rep'] in REPS and r['arm'] in METHODS
    d=U/r['version']/'pilot'/f"seed{r['rep']}"/t/r['arm']
    m=read(d/'complete.json')
    assert digest(d/'episodes.jsonl')==m['signatures']['episodes.jsonl']
    assert digest(d/'verified.json')==m['audit'] and m['ntrain']==24
    j=r['episode'];rows=lines(d/'episodes.jsonl')[:24]
    assert 0<=j<24 and rows[j]['seed']==r['seed'] and all(x['phase']=='train' for x in rows)
    f=d/f'ep{j:04d}.npz'
    assert digest(f)==read(d/'verified.json')['rows'][j]['sha']==r['sha'] and f==U/r['path']
    return d,rows

def selected(t):
    rng=random.Random(237901 if t=='press' else 237902)
    strata={'close_drawer':('withdraw','low','normal'),'press':('dwell',)}
    bins={k:{} for k in strata[t]}
    for f,r in train(t):
        assert r['phase']=='train' and 0<=r['episode']<24
        if r['episode']%12==0:continue
        n=r['steps']
        with np.load(f,allow_pickle=False) as z:
            b=z['local'][:n]
            x=z['trace'][:n]
            p=x[:,20];g=b[:,6];load=b[:,7]
            mask=(np.arange(n)>16)&(np.arange(n)+80<n)
            if t=='close_drawer':
                eligible=mask&(np.maximum.accumulate(p)<.130)&(p>.068)&(g>-.005)&(g<.046)&(load<4.)
                drive_x=((x[:,:7]-x[:,84:91])*x[:,108:115]).sum(1)
                gates={'withdraw':eligible&(b[:,1]<.035)&(drive_x<-.005),
                       'low':eligible&(x[:,59]<-.018),'normal':eligible&(x[:,59]>=-.018)}
            else:
                gates={'dwell':mask&(np.arange(n)>=650)&(np.minimum.accumulate(g)>.111)&(g<.210)&(p<.003)&(load<.1)}
            for k,gateset in gates.items():
                ix=np.flatnonzero(gateset)
                if not len(ix):continue
                j=int(ix[0])
                meta={q:r[q] for q in ('version','arm','episode','seed','rep')}
                meta.update(path=str(f.relative_to(U)),sha=digest(f),start=j,stop=min(n,j+300),
                            state_sha=state_hash(z['states'][j]),stratum=k)
                bins[k].setdefault(r['seed'],[]).append(meta)
    if t=='press':
        data=read(U/'p8/face/windows/press/windows.json')
        assert len(data)==128
        used={r['seed'] for r in data}
        data.extend(rng.choice(bins['dwell'][s]) for s in sorted(set(bins['dwell'])-used))
    else:
        data=[rng.choice(bins['withdraw'][s]) for s in sorted(bins['withdraw'])]
        for k in ('low','normal'):
            for version in ('p3','p4','p5','p7','p8'):
                used={r['seed'] for r in data}
                pool=[s for s,v in sorted(bins[k].items()) if v[0]['version']==version and s not in used]
                rng.shuffle(pool)
                data.extend(rng.choice(bins[k][s]) for s in pool[:4])
    rng.shuffle(data)
    assert len(data)==len(set(r['seed'] for r in data))
    for r in data:source(t,r)
    return data

def actors():return {t:{'standard':start(t)} for t in SCENES}
def frozen(make=False):
    file=SHEET/'plan.json'
    a=SHEET/'actors.pt'
    if make:
        SHEET.mkdir(exist_ok=True)
        model=actors()
        if not a.exists():atomic(a,lambda f:torch.save(model,f))
        old=load_ck(a)
        for t in SCENES:
            assert all(torch.equal(v,old[t]['standard'][k]) for k,v in model[t]['standard'].items())
    names=['windows.py','directions.py','probe.py','run.sh','plan.md','readout.py','evaluate.py']
    files=[HERE/k for k in names]+[a]
    for g in ('p8/pilot/manifest.json','p8/pilot/collection.json','p8/edge/windows/plan.json',
            'p8/face/windows/plan.json','p8/face/windows/press/windows.json','p8/guide/selection.json',
            'p8/servo/features.py','p8/servo/kinematics.py','p8/edge/readout.py','p8/face/readout.py',
            'p8/face/directions.py','p8/edge/directions.py','p7/features.py','p7/guide/selection.json',
            'p6/geometry/samples.py','p6/boundary/windows.py','p6/boundary/directions.py','p6/windows.py',
            'p5/repair/geometry.py','p3/basis.py','p3/actuation.py','p1/probe.py','p1/launch.py','residual.py'):
        files.append(U/g)
    counts={}
    for t in SCENES:
        p=SHEET/t/'windows.json'
        if make:
            p.parent.mkdir(exist_ok=True)
            rows=selected(t)
            if not p.exists():dump(p,rows)
            assert read(p)==rows
        counts[t]=dict(Counter(x['stratum'] for x in read(p)))
        files.extend([p,U/'p2/calibration'/t/'contact.pt',U/'p7/guide'/(t+'.pt')])
    data=dict(inputs={str(v.relative_to(U)):digest(v) for v in files},counts=counts,
              branches=list(OPTIONS),training_only=True,visual_replanning=False,post_filter=False)
    if make and not file.exists():dump(file,data)
    assert read(file)==data
    if make:print(counts)
    return digest(file)
if __name__=='__main__':
    import sys
    torch.set_num_threads(2)
    print(frozen('--make' in sys.argv))
