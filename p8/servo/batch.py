"""Independent reconstruction of training inputs from saved traces only."""
import numpy as np
import torch
from p8.protocol import *
from p1.report import lines

def reconstruct(d,rows):
    assert len(rows)==BATCH and all(r['phase']=='train' and r['episode']<24 for r in rows)
    eps=[]
    for r in rows:
        with np.load(d/f"ep{r['episode']:04d}.npz") as z:
            n=r['steps']
            x=torch.tensor(z['trace'][:n]).float()
            after=x[:,83].long().numpy()+1
            y=torch.tensor(z['forces'][after])
            tips=torch.as_tensor(z['physical'][after,21:27]).float().reshape(-1,2,3)
            hand=np.linalg.norm(z['aux_forces'][after,0],axis=1)
            assert torch.allclose(tips.norm(dim=2).sum(1),y.float(),atol=1.e-4)
            X=torch.from_numpy(z['states'][:n])
            pred=torch.from_numpy(z['pred'])
            aux=torch.from_numpy(z['local'][:n])
            rew=z['rewards'];costs=z['costs']
            eps.append([(dict(state=X[k],a=a[100:108],mu=a[92:100],pred=pred[k],post_load=float(y[k]),post_tips=tips[k],post_hand=float(hand[k]),
                          aux=aux[k],J=a[108:129].view(3,7),dp=a[:8],limited=bool(a[80]),
                          mode=int(a[18])),float(rew[k]),float(costs[k])) for k,a in enumerate(x)])
    return eps

def initial(rep,t,a):
    from p8.servo.controller import Policy
    torch.manual_seed(seed_at(rep,24,0))
    p=Policy(t,a)
    p.begin(seed_at(rep,24,BATCH-1))
    return p
def bootstrap(rep,t,a):
    p=initial(rep,t,a)
    d=folder(rep,t,'prefix')
    rows=lines(d/'episodes.jsonl')
    eps=reconstruct(d,rows)
    u=p.update(eps)
    return rows,p,u
