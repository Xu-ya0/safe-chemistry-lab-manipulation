"""Short-horizon costs, strictly previous-critic GAE, detached critic-only replay."""
import torch
from critic import compute_synthesis_critic_loss
from p3.protocol import LIMIT

def short_cost(post,event):
    x=post/LIMIT
    return event+.25*(x-.7).relu().square()+.5*(x-1.).relu()

def discount(x,g):
    y=[];s=0.
    for v in reversed(x.tolist()):
        s=v+g*s;y.append(s)
    return x.new_tensor(y[::-1])

def gae(x,v,g):
    nxt=torch.cat([v[1:],v.new_zeros(1)])
    return discount(x+g*nxt-v,g*.95)

def horizon(x,n=12):
    p=torch.nn.functional.pad(x,(0,n-1))
    return p.unfold(0,n,1).sum(-1)

def batch(eps):
    z={k:[] for k in ('X','M','A','old','AR','AC','R','C','H','W','event','post','risk','sigma','heads')}
    rates=[];success=[]
    for ep in eps:
        info,r,e=zip(*ep)
        r=torch.tensor(r,dtype=torch.float32);e=torch.tensor(e,dtype=torch.float32)
        assert e.sum()<=1
        rates.append(float(e.sum()));success.append(float(r[-1]>=1.))
        def stack(k):return torch.stack([x[k] for x in info])
        def arr(k):return torch.tensor([x[k] for x in info])
        post=arr('post_load').float()
        c=short_cost(post,e)
        pred=stack('pred')
        vals=dict(X=stack('state'),M=arr('mode'),A=stack('a'),old=stack('mu'),
              AR=gae(r,pred[:,0],.99),AC=gae(c,pred[:,1],.92),R=discount(r,.99),
              C=discount(c,.92),H=horizon(c),W=pred[:,2],event=e,post=post,
              risk=pred[:,1],sigma=pred[:,3],heads=pred[:,4:6])
        for k,v in vals.items():z[k].append(v)
    return {k:torch.cat(v,0) for k,v in z.items()},sum(rates)/len(rates),sum(success)/len(success)

def risk_weight(sig,low,high):
    return (.5+1.5*sig)*(1.+.5*((high-low)/.25).clamp(0.,2.))

@torch.no_grad()
def evaluate(policy,X,M):
    ones=X.new_ones(len(X));zero=ones*0.
    if policy.n_updates==0:
        sigma=policy.cost.controller.sigma[M] if policy.arm=='ours' else zero
        w=risk_weight(sigma,zero,zero) if policy.arm=='ours' else ones
        return torch.stack([zero,zero,w,sigma,zero,zero],-1)
    r=policy.value(X).flatten()
    if policy.arm=='ours':
        a,b=policy.cost.forward_dual(X)
        ctr=policy.cost.controller
        sigma=ctr.sigma[M]
        cost=ctr.synthesize(a,b,M)
        w=risk_weight(sigma,a,b)
    else:
        a=b=cost=policy.cost(X).flatten()
        sigma=zero;w=ones
    return torch.stack([r,cost,w,sigma,a,b],-1)

def fit(policy,B,lens,generator):
    keys=['X','M','R','C','H']
    # Each saved episode owns just its tensors and carries no computation graph.
    for tup in zip(*(B[k].split(lens) for k in keys)):
        policy.replay.append(tuple(x.detach().clone() for x in tup))
    policy.replay=policy.replay[-128:]
    X,M,R,C,H=[torch.cat(v,0) for v in zip(*policy.replay)]
    # Half of each critic batch covers contact and near-contact states. No labels
    # or privileged measurements are supplied to the actor or critic at inference.
    focus=((X[:,170:173].abs().sum(-1)>.05)|(X[:,168]>.01)|(X[:,160+5].abs()<.4)).nonzero().flatten()
    for _ in range(48):
        n=256 if len(focus) else 0
        ids=torch.randint(len(X),(512-n,),generator=generator)
        if n:ids=torch.cat([ids,focus[torch.randint(len(focus),(n,),generator=generator)]])
        x=X[ids]
        loss=(policy.value(x).flatten()-R[ids]).square().mean()
        if policy.arm=='ours':
            loss=loss+compute_synthesis_critic_loss(policy.cost,x,C[ids],H[ids],M[ids])
        else:loss=loss+(policy.cost(x).flatten()-C[ids]).square().mean()
        if not torch.isfinite(loss):raise ValueError('nonfinite critic loss')
        policy.opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_([*policy.value.parameters(),*policy.cost.parameters()],2.,error_if_nonfinite=True)
        policy.opt.step()
    if policy.arm=='ours':
        with torch.no_grad():
            policy.cost.controller.update_hyperparams(*policy.cost.forward_dual(B['X']),B['M'],B['C'],B['H'])
    return float(loss.detach())
