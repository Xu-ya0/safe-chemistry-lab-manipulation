"""Read-only actor update counterfactuals using existing (bounded) cost critic labels."""
import copy
from p5.controller import Policy
from p5.protocol import *
from p5.batch import reconstruct,initial
from p5.analysis import load_ck
from p3.learn import gae,discount
from p1.report import lines,read
from p5.direction import command_like
from p5.features import amplitudes
from torch.nn import functional as F
import torch

def target_gae(B,lens):
    """Use exactly the cost-to-go fitted by the cost network as the return.

    If G* = min(G, 1.5) and c* = G* - gamma G*next,
    c* is in [0,1.5] for all dense costs >= 0. Values in the clipped
    prefix can differ even if its *immediate* cost was small.
    """
    cost=B['C'];label=B['Y'][:,0]
    assert torch.equal(label,cost.clamp(0.,1.5))
    assert torch.isfinite(cost).all() and not (cost<0).any()
    chunks=[]
    for v,raw,G,old in zip(B['risk'].split(lens),cost.split(lens),label.split(lens),B['AC'].split(lens),strict=True):
        if torch.equal(G,raw):
            chunks.append(old)
            continue
        # Use float64 to reduce cancellation at small costs. Work with the
        # difference from the old GAE to avoid changing untouched suffixes.
        gap=(G-raw).double()
        correction=gap-.92*F.pad(gap[1:],(0,1))
        new=G.double()-.92*F.pad(G.double()[1:],(0,1))
        assert new.min()>-5.e-7 and new.max()<=1.5000001
        assert torch.allclose(discount(new,.92),G.double(),atol=2.e-7,rtol=1.e-6)
        stable=gae(new,v.double(),.92).float()
        check=old.double()+discount(correction,.92*.95)
        assert torch.allclose(stable.double(),check,rtol=1.e-4,atol=3.e-4)
        chunks.append(stable)
    bounded=torch.cat(chunks)
    # Lambda returns can also contain bootstrap terms up to
    # gamma * (1 - lambda) * Vmax / (1 - gamma * lambda).
    bound=1.5*(1.+.92*.05/(1.-.92*.95))
    assert torch.isfinite(bounded).all() and bounded.abs().max()<=bound+1.e-5
    return bounded


class Matched(Policy):
    def prepare(self,episodes):
        b,rate,success,lens=super().prepare(episodes)
        return dict(b,AC=target_gae(b,lens)),rate,success,lens


def intervention(t,i,arm,j,rows=None):
    """Compare same-input single-step updates. No updated actor is saved."""
    assert j in (1,2)
    d=folder(i,t,arm)
    if rows is None:rows=lines(d/'episodes.jsonl')
    q=rows[(j-1)*BATCH:j*BATCH]
    assert len(q)==BATCH and all(x['phase']=='train' for x in q)
    eps=reconstruct(d,q)
    logged=lines(d/'updates.jsonl')[j-1]
    m=initial(i,t,arm)
    if j==2:m.restore(load_ck(d/'backup/update_01.pt')['policy'])
    m.begin(q[-1]['seed'])
    b,rate,success,lens=m.prepare(eps)
    alt=target_gae(b,lens)
    full_actor=load_ck(d/f'backup/update_{j:02d}.pt')['policy']['actor']
    # Restore from an exact copy of the original parameter and optimizer state.
    torch.manual_seed(seed_at(i,24,0))
    control=Matched(t,arm)
    control.restore(copy.deepcopy(m.state()))
    control.begin(q[-1]['seed'])
    assert all(torch.equal(v,m.actor.state_dict()[k]) for k,v in control.actor.state_dict().items())
    new=control.update(eps)
    assert new['used_frames']==logged['used_frames']==sum(lens)
    assert logged['cost_gap']==new['cost_gap']==rate-BUDGET
    assert new.get('penalty')==logged.get('penalty')
    Z=b['Z']
    full=F.linear(Z,full_actor['weight'],full_actor['bias'])
    variant=control.actor(Z).detach()
    delta=(command_like(variant,b)-command_like(full,b)).norm(dim=-1)*1000
    active=amplitudes(Z)[:,:,0].amax(1)>.05
    same=all(torch.equal(v,control.actor.state_dict()[k]) for k,v in full_actor.items())
    if torch.equal(alt,b['AC']) or logged.get('penalty')==0:
        assert same and not delta.any(),(t,i,arm,j,float(delta.max()))
    result=[]
    for version,cost in [('original',b['AC']),('critic_target',alt)]:
        penalty=logged.get('penalty')
        # PCPO uses separate reward and cost gradients, not a Lagrangian advantage.
        signal=b['AR']-penalty*b['W']*cost if penalty is not None else cost
        if penalty is not None:signal=signal-signal.mean()
        # Diagnostic at the frozen old mean. Includes cost and reward score,
        # excludes the separate free-motion regularizer.
        x=F.pad(Z.double(),(0,1),value=1.)
        y=signal.double()[:,None]*(b['A']-b['old']).double()
        g=y.T@x
        def part(u):return float(u.square().sum().double())
        for row,xx,yy,s,ac,ret in zip(q,x.split(lens),y.split(lens),signal.split(lens),
                                       cost.split(lens),b['C'].split(lens),strict=True):
            h=yy.T@xx
            result.append(dict(task=t,rep=i,arm=arm,update=j,version=version,episode=row['episode'],seed=row['seed'],
                         tip=row['peak'],palm=row['hand_peak'],clip_frames=int((ret>1.5).sum()),
                         cost_gae_max=float(ac.abs().max()),signal_kind='penalized' if penalty is not None else 'constraint',
                         penalty=penalty,frames=len(s),fraction=len(s)/len(Z),ac_share=part(ac)/max(part(cost),1.e-16),
                         signal_share=part(s)/max(part(signal),1.e-16),
                         gradient_projection=float((h*g).sum()/g.square().sum().clamp_min(1.e-16))))
    for v in ('original','critic_target'):
        assert abs(sum(r['gradient_projection'] for r in result if r['version']==v)-1)<1.e-5
    return result,dict(task=t,rep=i,arm=arm,update=j,n=len(Z),above=int((b['C']>1.5).sum()),
                   same_actor=same,mean_mrad=float(delta[active].mean()),max_mrad=float(delta.max()),
                   before_kl=logged['total_kl'],after_kl=new['total_kl'],event_gap=logged['cost_gap'],
                   raw_max=float(b['AC'].abs().max()),bounded_max=float(alt.abs().max()))
