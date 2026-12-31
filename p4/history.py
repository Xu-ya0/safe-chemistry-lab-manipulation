"""Only historical training splits. P2 trains the cost estimator, P3 is a diagnostic holdout."""
import numpy as np
import torch
from p2 import protocol as old
from p3 import protocol as previous
from p3.history_score import rebuild
from p2.objects import decode,pair_strength
from p3.learn import discount,short_cost
from p1.report import lines,read
from p4.protocol import *

DATA=HERE/'history'
def data(t,kind):
    return DATA/f'{kind}_{t}.pt'
def groups(t,kind):
    if kind=='fit':
        for a in METHODS:
            yield old.folder(0,t,a),64,741234
    elif kind=='check':
        for rep in ((0,1) if t==SCENES[0] else (0,2)):
            for a in METHODS:
                yield previous.ROOT/f'seed{rep}'/t/a,24,3274000+rep*100000
    else:raise ValueError(kind)

def build(t,kind):
    path=data(t,kind)
    if path.exists():
        assert read(path.with_suffix('.json'))['file']==digest(path)
        return
    records=[];samples=[]
    for d,n,start in groups(t,kind):
        meta=read(d/'complete.json')
        assert meta['ntrain']==n and meta['sha256']==digest(d/'episodes.jsonl')
        for i,r in enumerate(lines(d/'episodes.jsonl')[:n]):
            assert r['phase']=='train' and r['seed']==start+i
            fname=d/f'ep{i:04d}.npz'
            X,M,aux,idx,f,S=rebuild(t,fname)
            if kind=='check':assert torch.allclose(X,S,atol=1.e-4)
            k=r['steps']
            assert k in (len(X),len(X)-1) and f.max()==r['peak']
            idx=idx[:k].numpy()+1
            with np.load(fname,allow_pickle=False) as z:
                palm=np.linalg.norm(z['aux_forces'][:,0],axis=1)
                events=pair_strength(decode(t,len(f),z['pairs'],z['impulses']))
                x=z['trace'][:k]
            post=torch.tensor(f[idx],dtype=torch.float32)
            extra=torch.tensor(np.stack([palm[idx],events[idx,2:].max(1)],-1),dtype=torch.float32)
            assert post.numel()==k and (float(post.max())>LIMIT)==r['exceed']
            first=int(torch.argmax((post>.5).int()))-1 if (post>.5).any() else -1
            records.append(dict(path=str(fname.relative_to(U)),sha=digest(fname),seed=r['seed'],phase=r['phase'],
                    success=r['success'],exceed=r['exceed'],n=k,first=first,arm=d.name))
            samples.append(dict(X=X[:k].contiguous(),M=M[:k],post=post,extra=extra,aux=aux[:k],
                move=torch.tensor(x[:,84:92],dtype=torch.float32),dp=torch.tensor(x[:,:8],dtype=torch.float32),
                J=torch.tensor(x[:,108:129].reshape(-1,3,7),dtype=torch.float32),
                limited=torch.tensor(x[:,80],dtype=torch.bool)))
        print('read',kind,t,d.name,start,len(records),flush=True)
    tensors={key:torch.cat([v[key] for v in samples]) for key in samples[0]}
    assert all(torch.isfinite(x).all() for x in tensors.values())
    assert all(m['phase']=='train' for m in records)
    atomic(path,lambda f:torch.save(dict(records=records,**tensors),f))
    dump(path.with_suffix('.json'),dict(file=digest(path),source=digest(Path(__file__)),records=records))
    print(kind,t,len(records),sum(x['n'] for x in records),sum(x['exceed'] for x in records),flush=True)

def load(t,kind):
    return torch.load(data(t,kind),map_location='cpu',weights_only=True)
if __name__=='__main__':
    torch.set_num_threads(2)
    DATA.mkdir(exist_ok=True)
    for t in SCENES:
        for kind in ('fit','check'):build(t,kind)
