"""Independent reconstruction of training inputs from saved traces only."""
import numpy as np
import torch
from p4.protocol import *
from p1.report import lines

def reconstruct(d,rows):
    assert len(rows)==BATCH and all(r['phase']=='train' and r['episode']<24 for r in rows)
    eps=[]
    for r in rows:
        with np.load(d/f"ep{r['episode']:04d}.npz") as z:
            n=r['steps']
            x=torch.tensor(z['trace'][:n]).float()
            y=torch.tensor(z['forces'][x[:,83].long().numpy()+1])
            X=torch.from_numpy(z['states'][:n])
            pred=torch.from_numpy(z['pred'])
            aux=torch.from_numpy(z['local'][:n])
            rew=z['rewards'];costs=z['costs']
            eps.append([(dict(state=X[k],a=a[100:108],mu=a[92:100],pred=pred[k],post_load=float(y[k]),
                          aux=aux[k],J=a[108:129].view(3,7),dp=a[:8],limited=bool(a[80]),
                          mode=int(a[18])),float(rew[k]),float(costs[k])) for k,a in enumerate(x)])
    return eps

def initial(rep,t,a):
    from p4.controller import Policy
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
if __name__=='__main__':
    torch.set_num_threads(2)
    for rep in REPS:
        for t in SCENES:
            for a in METHODS:
                rows,p,u=bootstrap(rep,t,a)
                z=' '.join(f'{k}={u[k]:.4f}' for k in ('kl','total_kl','projection','risk_scale',
                      'vs_physics_mrad','permuted_mrad','mid_mrad','fixed_mrad','low_mrad') if k in u)
                print(rep,t,a,z,u['axis_counts'],flush=True)
