"""Select train-only near misses and stalled withdrawals by present measurements."""
import random
import torch
import numpy as np
from collections import Counter
from pathlib import Path
from p5.protocol import U,SCENES,DT,digest,dump,atomic,LIMIT,folder
from p5.repair.windows import selections as button_choices
from p5.repair.windows import actors as button_actors
from p5.windows import source as history_source
from p5.analysis import load_ck
from p6.geometry.samples import raw_data
from p6.options import shared
from p6.windows import state_hash
from p6.boundary.directions import OPTIONS
from p1.report import lines,read

HERE=Path(__file__).resolve().parent
SHEET=HERE/'windows'

def source(t,r):
    if r['version']!='p5':return history_source(t,r)
    d=folder(r['rep'],t,r['arm'])
    assert r['episode']<24
    assert digest(d/'episodes.jsonl')==read(d/'complete.json')['signatures']['episodes.jsonl']
    rows=lines(d/'episodes.jsonl')[:24]
    i=r['episode'];raw=d/f'ep{i:04d}.npz'
    assert all(x['phase']=='train' for x in rows)
    assert rows[i]['seed']==r['seed'] and U/r['path']==raw
    assert digest(raw)==r['sha']==read(d/'verified.json')['rows'][i]['sha']
    return d,rows

def drawer_choices():
    t='close_drawer'
    data={'withdraw':{},'control':{}}
    for f,r in raw_data(t):
        if r['version']=='p2' or r['episode']%12==0:continue
        assert r['phase']=='train'
        with np.load(f,allow_pickle=False) as z:
            n=r['steps'];x=z['trace'][:n];b=z['local'][:n]
            assert np.allclose(z['gripper'],z['physical'][:,:3],atol=1.e-6)
            slow=(b[:,7]<.1)&(b[:,9]>.025)&(b[:,9]<.130)&(abs(b[:,1])<.020)&(np.maximum.accumulate(x[:,20])<.130)
            gate=(np.convolve(slow,np.ones(6),'full')[:n]==6)&(b[:,6]>-.004)&(b[:,6]<.065)
            for k,choose in [('withdraw',b[:,0]<.002),('control',b[:,0]>=.002)]:
                ix=np.flatnonzero(gate&choose)
                if not len(ix):continue
                j=int(ix[0])
                if j<12 or n-j<70:continue
                rec={key:r[key] for key in ('arm','seed','episode','version','rep')}
                rec.update(path=str(f.relative_to(U)),sha=digest(f),start=j,stop=min(j+300,n),stratum=k,
                           state_sha=state_hash(z['states'][j]))
                data[k].setdefault(r['seed'],[]).append(rec)
    rng=random.Random(1829355)
    picked=[]
    for seed in sorted(data['withdraw']):
        picked.append(rng.choice(data['withdraw'][seed]))
    for version in ('p3','p4','p5'):
        pool=[i for i,ls in sorted(data['control'].items()) if i not in data['withdraw'] and ls[0]['version']==version]
        rng.shuffle(pool)
        assert len(pool)>=6
        for i in pool[:6]:picked.append(rng.choice(data['control'][i]))
    rng.shuffle(picked)
    for r in picked:source(t,r)
    assert len(picked)==len({r['seed'] for r in picked})
    return picked

def selected(t):
    if t=='press':
        expected=read(U/'p5/repair/windows/press/windows.json')
        assert expected==button_choices()
        return expected
    return drawer_choices()

def actors():
    return dict(close_drawer=dict(standard=shared('close_drawer')['guide']),**button_actors())

def frozen(make=False):
    g=SHEET/'plan.json';a=SHEET/'actors.pt'
    if make:
        torch.set_num_threads(2)
        SHEET.mkdir(exist_ok=True)
        models=actors()
        if not a.exists():atomic(a,lambda f:torch.save(models,f))
        loaded=load_ck(a)
        for t,weights in models.items():
            for k,h in weights.items():
                for p,v in h.items():assert torch.equal(v,loaded[t][k][p])
    files=[HERE/f for f in ('windows.py','directions.py','probe.py','run.sh','plan.md','readout.py')]
    files+=[a,U/'p6/geometry/dimensions.json',U/'p6/geometry/signals.py',U/'p6/geometry/samples.py',
           U/'p5/repair/windows/plan.json',U/'p5/repair/geometry.py',U/'p5/repair/windows.py',
           U/'p5/features.py',U/'p6/options.py',U/'p3/actuation.py',U/'p3/basis.py',U/'residual.py']
    counts={}
    for t in SCENES:
        path=SHEET/t/'windows.json'
        if make:
            path.parent.mkdir(exist_ok=True)
            picks=selected(t)
            if not path.exists():dump(path,picks)
            assert picks==read(path)
        counts[t]=dict(Counter(r['stratum'] for r in read(path)))
        files+=[path,U/'p2/calibration'/t/'contact.pt']
    cfg=dict(inputs={str(v.relative_to(U)):digest(v) for v in files},counts=counts,
             branches=list(OPTIONS),training_only=True,visual_replanning=False,post_filter=False)
    if make and not g.exists():dump(g,cfg)
    assert read(g)==cfg
    if make:print(counts)
    return digest(g)

if __name__=='__main__':
    import sys
    print(frozen('--make' in sys.argv))
