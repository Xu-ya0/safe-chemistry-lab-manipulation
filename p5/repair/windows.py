"""Training-only windows for the wrist and near-contact anomaly investigation."""
import torch
from pathlib import Path
import random
import numpy as np
from p5.protocol import U,folder,REPS,METHODS,dump,atomic,digest,LIMIT,DT
from p5.train_only import batches
from p5.repair.geometry import forward
from p5.repair.posture import OPTIONS
from p5.windows import source as past
from p1.report import read,lines
from p5.analysis import load_ck
from p6.windows import state_hash

HERE=Path(__file__).resolve().parent
SHEET=HERE/'windows'
def source(t,r):
    assert t=='press' and r['episode']<24
    if r['version']!='p5':return past(t,r)
    d=folder(r['rep'],t,r['arm'])
    assert digest(d/'episodes.jsonl')==read(d/'complete.json')['signatures']['episodes.jsonl']
    rows=lines(d/'episodes.jsonl')[:24]
    i=r['episode'];raw=d/f'ep{i:04d}.npz'
    assert all(x['phase']=='train' for x in rows)
    assert rows[i]['seed']==r['seed'] and U/r['path']==raw
    assert digest(raw)==r['sha']==read(d/'verified.json')['rows'][i]['sha']
    return d,rows


def selections():
    all_rows=list(batches('press'))
    for i in REPS:
        for a in METHODS:
            d=folder(i,'press',a)
            for v in lines(d/'episodes.jsonl')[:24]:
                assert v['phase']=='train'
                if a!='ours' and v['episode']<12:continue
                all_rows.append((d/f"ep{v['episode']:04d}.npz",dict(v,arm=a,version='p5',rep=i)))
    cases={}
    for f,r in all_rows:
        if r['episode']%12==0:continue
        with np.load(f,allow_pickle=False) as z:
            i=r['seed'];x=z['trace'][:r['steps']];a=z['local'][:len(x)]
            first=np.flatnonzero((a[:,6]<.095)&(a[:,9]<.003)&(a[:,7]<.1))
            if not len(first):continue
            j=int(first[0])
            if j<12 or len(x)-j<70:continue
            pose=forward(torch.tensor(x[j,84:92]))[1]
            tilt=abs(float(pose[2,1]))
            if i==6274015:
                if r['arm']!='ppo_lag':continue
                kind='incident'
            elif tilt>.5:kind='tilted'
            elif abs(x[j,58])>.065:kind='lateral'
            else:kind='control'
            entry={k:r[k] for k in ('arm','seed','episode','version','rep')}
            e=dict(**entry,path=str(f.relative_to(U)),start=j,stop=min(len(x),j+230) if kind!='incident' else len(x),
                   stratum=kind,tilt=tilt,sha=digest(f),state_sha=state_hash(z['states'][j]))
            cases.setdefault(kind,{}).setdefault(i,[]).append(e)
    output=[];taken=set()
    rng=random.Random(1859410)
    for k,n in [('incident',1),('tilted',1000),('lateral',10),('control',12)]:
        ids=sorted(set(cases[k])-taken)
        rng.shuffle(ids)
        for seed in ids[:n]:
            r=rng.choice(cases[k][seed])
            source('press',r)
            output.append(r);taken.add(seed)
    assert len(output)==len(taken)
    assert output[0]['seed']==6274015 and output[0]['stratum']=='incident'
    return output

def actors():
    from p6.options import shared
    target=folder(1,'press','ppo_lag')/'backup/update_01.pt'
    ck=load_ck(target)
    assert len(ck['rows'])==12 and ck['policy']['n_updates']==1
    m=shared('press')['guide']
    return {'press':{'standard':m, 'incident':ck['policy']['actor']}}

def frozen(make=False):
    d=SHEET/'press';a=SHEET/'actors.pt';w=d/'windows.json'
    if make:
        d.mkdir(parents=True,exist_ok=True)
        pick=selections()
        if not w.exists():dump(w,pick)
        assert read(w)==pick
        exp=actors()
        if not a.exists():atomic(a,lambda f:torch.save(exp,f))
        saved=load_ck(a)
        for name in ('standard','incident'):
            for k,v in exp['press'][name].items():assert torch.equal(v,saved['press'][name][k])
        from collections import Counter
        print(Counter(r['stratum'] for r in pick))
    files=[HERE/f for f in ('geometry.py','posture.py','windows.py','probe.py','run.sh','protocol.md')]
    files+=[a,w,U/'p5/pilot/manifest.json',U/'p5/features.py',U/'p6/options.py',U/'p3/actuation.py',
            U/'p2/calibration/press/contact.pt',U/'p3/basis.py',U/'residual.py',
            folder(1,'press','ppo_lag')/'backup/update_01.pt']
    record=dict(tags={str(f.relative_to(U)):digest(f) for f in files},branches=list(OPTIONS),
                train_only=True,dataset='press',external_action_filter=False)
    path=SHEET/'plan.json'
    if make and not path.exists():dump(path,record)
    assert read(path)==record
    return digest(path)

if __name__=='__main__':
    torch.set_num_threads(2)
    print(frozen(True))
