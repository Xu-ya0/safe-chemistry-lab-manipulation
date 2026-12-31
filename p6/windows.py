"""Precommitted counterfactuals on old training episodes. No benchmark scoring."""
from p6.options import *
from p5.train_only import batches
from p5.windows import source
from p1.report import read
import numpy as np
import random

def candidates(t):
    records={}
    for f,r in batches(t):
        assert r['phase']=='train' and r['version'] in ('p3','p4')
        # Previous reset replicated by seed-1, never use batch starts.
        if r['episode']%12==0:continue
        with np.load(f,allow_pickle=False) as z:
            n=r['steps']
            x=z['trace'][:n];aux=z['local'][:n]
            p=x[:,20];gap=aux[:,6];load=aux[:,7]
            free=load<.1
            if t=='close_drawer':
                early=(p<.001)&(gap>0)&(gap<.013)&free&(abs(x[:,58])<.050)&(abs(x[:,59])<.045)
                slow=(p>.008)&(p<.130)&(abs(aux[:,1])<.020)&free
                stall=(np.convolve(slow,np.ones(6),'full')[:n]==6)&(np.maximum.accumulate(p)<.130)
                gates={'approach':early,'recover':stall}
                cap=160
            else:
                gates={'approach':(p<.002)&(gap<.061)&(gap>.04)&free}
                cap=130
            for stage,gate in gates.items():
                ix=np.flatnonzero(gate)
                if not len(ix):continue
                j=int(ix[0])
                if j<12 or n-j<72:continue
                stop=min(n,j+cap)
                # Priority is based only on information at the branch.
                # For recovery, give a stalled hand priority over a moving one.
                priority=float(aux[j,0]) if stage=='recover' else 0.
                row={k:r[k] for k in ('version','arm','rep','seed','episode')}
                rec=dict(**row,path=str(f.relative_to(U)),sha=digest(f),start=j,stop=stop,stratum=stage,
                         state_sha=state_hash(z['states'][j]))
                records.setdefault((r['seed'],stage),[]).append((priority,rec))
    return records

def state_hash(state):
    from hashlib import sha256
    return sha256(np.asarray(state).tobytes()).hexdigest()

def select(t):
    rng=random.Random(139883)
    raw=candidates(t)
    out=[]
    for v in ('p3','p4'):
        avail={s for s,stage in raw if raw[s,stage][0][1]['version']==v}
        slow=sorted(s for s in avail if (s,'recover') in raw)
        rng.shuffle(slow)
        prefer=set(slow[:22])
        for seed in sorted(avail):
            stage='recover' if seed in prefer else 'approach'
            vals=raw.get((seed,stage),[])
            if not vals:continue
            rng.shuffle(vals)
            row=min(vals,key=lambda x:x[0])[1]
            assert row['version']==v and row['seed']==seed and row['episode']>=1
            source(t,row)
            out.append(row)
    assert len({r['seed'] for r in out})==len(out)
    rng.shuffle(out)
    return out

def frozen(make=False):
    plan=SHEET/'plan.json'
    files=[HERE/k for k in ('options.py','windows.py','fork.py','run_fork.sh','design.md')]
    files.extend(U/'p5'/k for k in ('windows.py','train_only.py','batch.py','features.py','direction.py',
                                  'probe.py','pilot/manifest.json','pilot/collection.json'))
    files.extend([U/'p3/actuation.py',U/'p3/basis.py',U/'p2/features.py',U/'residual.py'])
    if make:SHEET.mkdir(exist_ok=True)
    for t in SCENES:
        d=SHEET/t
        if make:d.mkdir(exist_ok=True)
        w=d/'windows.json'
        if make and not w.exists():dump(w,select(t))
        rows=read(w)
        if make:assert rows==select(t)
        files.extend([w,U/'p5/pilot/seed0'/t/'prefix'/'complete.json'])
        print(t,len(rows),'approach',sum(r['stratum']=='approach' for r in rows),'recover',
              sum(r['stratum']=='recover' for r in rows),flush=True)
    actors=SHEET/'actors.pt'
    if make:
        torch.set_num_threads(2)
        state={t:shared(t) for t in SCENES}
        if not actors.exists():atomic(actors,lambda f:torch.save(state,f))
        logged=torch.load(actors,weights_only=True)
        for t in SCENES:
            for k in ALL[2:]:
                assert all(torch.equal(u,logged[t][k][l]) for l,u in state[t][k].items())
    files.append(actors)
    cfg=dict(inputs={str(f.relative_to(U)):digest(f) for f in files},versions=['p3','p4'],
             training_only=True,visual_replanning=False,branches=list(ALL),counts={
                 t:len(read(SHEET/t/'windows.json')) for t in SCENES})
    if make and not plan.exists():dump(plan,cfg)
    assert read(plan)==cfg,'intervention data changed'
    return digest(plan)

if __name__=='__main__':
    import sys
    print(frozen(make='--make' in sys.argv))
