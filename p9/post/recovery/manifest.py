"""Immutable inputs and train-only scope for the P9 post hoc window check."""
from pathlib import Path
import torch
import numpy as np
from p9.probes.windows import (U,DT,LIMIT,SCENES,read,dump,atomic,load_ck,digest,source,state_hash,
                               SHEET as PRE,frozen as original,actors)
from p9.post.recovery.servo import OPTIONS,EXTRA,baseline,variant
from p9.advance.memory import History,batch

HERE=Path(__file__).resolve().parent
SHEET=HERE/'windows'
REF=dict(close_drawer='reference',press='v2')
KEYS=tuple(k for k in OPTIONS if k not in ('ref_repeat','repeat'))


def frozen(make=False):
    import shutil
    files=[HERE/v for v in ('servo.py','manifest.py','probe.py','verify.py','plan.md','run.sh')]
    files.extend([U/v for v in ('p9/advance/memory.py','p9/selection.json')])
    data=dict(original=original(),tag='P9-training-only-window-check',limits='original',
              methods=list(OPTIONS),learning=False,visual_replanning=False,reference=REF,
              inputs={str(f.relative_to(U)):digest(f) for f in files})
    selected=read(U/'p9/selection.json')['selected']
    assert selected=={'close_drawer':None,'press':'v2'}
    data['tasks']={}
    for t in SCENES:
        src=PRE/t
        d=SHEET/t
        done=read(src/'done.json')
        assert done['sha']==digest(src/'records.json')
        assert not done['trial'] and done['tag'][0]==data['original']
        plans=read(src/'windows.json')
        assert len(plans)==len({r['seed'] for r in plans})==done['n']==(65 if t=='close_drawer' else 146)
        fields=[(src/'windows.json',d/'windows.json'),(PRE/'actors.pt',SHEET/'actors.pt')]
        for a,b in fields:
            if make and not b.exists():
                b.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(a,b)
            assert digest(a)==digest(b)
        data['tasks'][t]={'windows':digest(d/'windows.json'),'n':len(plans),'raw':done['sha']}
        assert done['tag'][-1]==data['tasks'][t]['windows']
    f=HERE/'frozen.json'
    if make and not f.exists():
        dump(f,data)
    assert read(f)==data
    return digest(f)


def prefix(t,aux,start):
    ctx=History(t)
    seq=torch.from_numpy(aux[:start+1])
    for a in seq[:start]:
        ctx.observe(a)
    import copy
    snap=copy.deepcopy(ctx)
    assert torch.allclose(snap.observe(seq[start]),batch(t,seq,[len(seq)])[-1],rtol=1e-6,atol=1e-7)
    return ctx


def preflight():
    from p8.servo.features import lift
    from p9.features import start,sequence
    from p3.actuation import command
    from p1.analysis.common import LO,HI
    import torch.nn.functional as F
    torch.set_num_threads(1)
    n=0
    result={}
    for t in SCENES:
        generated=actors()[t]['standard']
        old=load_ck(PRE/'actors.pt')[t]['standard']
        assert all(torch.equal(generated[k],old[k]) for k in old)
        cur=start(t)
        frames=0
        pos={tag:0 for tag in EXTRA}
        for r in read(PRE/t/'windows.json'):
            source(t,r)
            j,k=r['start'],r['stop']
            assert r['stratum']!='incident'
            orig=U/r['path']
            assert r['sha']==digest(orig)
            with np.load(orig) as z:
                assert state_hash(z['states'][j])==r['state_sha']
                a=z['local'][:k]
                ctx=prefix(t,a,j)
                X=torch.from_numpy(z['states'][:k])
                x=torch.from_numpy(z['trace'][:k]).float()
                J=x[:,108:129].reshape(-1,3,7)
                b=torch.from_numpy(a)
            Z=lift(t,X,b,J)
            h=batch(t,b,[k])
            s9=sequence(t,X,b,J,[k])
            mu=baseline(t,F.linear(Z,old['weight'],old['bias']),X,b,J,Z)
            assert torch.allclose(F.linear(s9,cur['weight'],cur['bias']),mu,rtol=1.e-5,atol=1.e-5)
            assert torch.allclose(ctx.observe(b[j]),h[j],rtol=1e-6,atol=1e-7)
            lim=x[:,80].bool()
            command0=command(mu[j],x[j,:8],x[j,84:92],LO,HI,lim[j])
            fn=f"{r['arm']}_{r['seed']}"
            meta=read(PRE/t/(fn+'.json'))
            assert meta['strict'] and digest(PRE/t/(fn+'.npz'))==meta['branch_digest']
            with np.load(PRE/t/(fn+'.npz')) as z:
                ix=list(z['keys']).index(REF[t])
                assert np.abs(z['commands'][ix]-command0.numpy()).max()<2.e-5
            take=slice(j,k)
            for tag in EXTRA:
                alt=variant(t,tag,mu[take],X[take],b[take],J[take],h[take],x[take,:8],lim[take])
                single=variant(t,tag,mu[j],X[j],b[j],J[j],h[j],x[j,:8],lim[j])
                assert torch.allclose(alt[0],single,rtol=3.e-5,atol=3.e-5),r
                out=command(alt,x[take,:8],x[take,84:92],LO,HI,lim[take])
                assert torch.all(torch.isfinite(out))
                assert torch.all(out[:,:7]>=LO[:7]) and torch.all(out[:,:7]<=HI[:7])
                assert torch.equal(out[:,7],x[take,7])
                pos[tag]+=int((torch.abs(alt-mu[take]).amax(1)>1.e-6).sum())
            frames+=k-j
            n+=1
        assert all(v>0 for v in pos.values())
        result[t]=dict(frames=frames,changed=pos)
    assert n==211
    print(n,'training windows checked',result)


if __name__=='__main__':
    preflight()
    print('Frozen',frozen(True))
