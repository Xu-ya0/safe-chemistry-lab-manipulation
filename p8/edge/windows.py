"""Historical training episodes only. One start per independent layout seed."""
import random
from collections import Counter
from pathlib import Path
import torch
import numpy as np
from p5.protocol import U,DT,digest,dump,atomic,LIMIT
from p6.boundary.windows import source
from p5.analysis import load_ck
from p6.geometry.samples import raw_data
from p6.windows import state_hash
from p8.edge.directions import OPTIONS
from p7.features import start
from p1.report import lines,read

SCENES=('close_drawer',)
HERE=Path(__file__).resolve().parent
SHEET=HERE/'windows'

def selected(t):
    assert t=='close_drawer'
    rng=random.Random(2210422)
    data={'trapped':{},'low':{},'normal':{}}
    for f,r in raw_data(t):
        if r['version']=='p2' or r['episode']%12==0:continue
        assert r['phase']=='train'
        with np.load(f,allow_pickle=False) as z:
            n=r['steps'];x=z['trace'][:n];b=z['local'][:n]
            assert np.allclose(z['gripper'],z['physical'][:,:3],atol=1.e-6)
            p=x[:,20];g=b[:,6];zz=x[:,59]
            use=(p>.018)&(np.maximum.accumulate(p)<.130)&(b[:,7]<5.)&(g<.026)&(g>-.011)&(np.arange(n)+80<n)
            for k,mask in [('trapped',(zz<-.021)&(g<.001)),('low',zz<-.018),
                           ('normal',(p>.03)&(abs(zz)<.014))]:
                ii=np.flatnonzero(use&mask)
                if not len(ii):continue
                j=int(ii[0])
                if j<12:continue
                rec={key:r[key] for key in ('arm','seed','episode','version','rep')}
                rec.update(path=str(f.relative_to(U)),sha=digest(f),start=j,stop=min(n,j+300),stratum=k,
                           state_sha=state_hash(z['states'][j]))
                data[k].setdefault(r['seed'],[]).append(rec)
    picked=[]
    assert set(data['trapped'])<=set(data['low'])
    for seed in sorted(data['low']):
        group='trapped' if seed in data['trapped'] else 'low'
        picked.append(rng.choice(data[group][seed]))
    for version in ('p3','p4','p5'):
        pool=[i for i,ls in sorted(data['normal'].items()) if i not in data['low'] and ls[0]['version']==version]
        rng.shuffle(pool)
        assert len(pool)>=6,len(pool)
        for i in pool[:6]:picked.append(rng.choice(data['normal'][i]))
    rng.shuffle(picked)
    for r in picked:source(t,r)
    assert len(picked)==len({r['seed'] for r in picked})
    return picked

def actors():
    return dict(close_drawer=dict(standard=start('close_drawer')))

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
    files+=[U/k for k in ('p7/features.py','p7/guide/selection.json','p7/guide/close_drawer.pt','p6/boundary/windows.py','p6/boundary/directions.py','p5/windows.py','p6/windows.py','p1/sensors.py','p2/objects.py')]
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
