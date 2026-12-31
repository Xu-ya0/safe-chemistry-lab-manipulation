"""Same physical targets, actor basis and KL caps for all methods.

Safe direction adaptation is an actor update, not an action filter. We keep the
physical guidance after the PG step, learn a per-state signed displacement via
ridge projection, then project the combined step once in the sampled Gaussian KL.
"""
from types import SimpleNamespace
from p5.features import *
from p3.direction import fit_directions
from p3.actuation import command
from p1.analysis.common import LO,HI
from p5.protocol import DELTA
from math import sqrt

CAP=(.55,.32)
RISK_CAP=(.05,.05)
def weights_for(t,Z,heads,sigma):
    X=Z[:,:STATE_DIM];A=amplitudes(Z)
    target=correction(t,X,heads,sigma)
    base=prior(t,X)
    mods=[];common=[];counts=[]
    for k in range(N_AXIS):
        a=A[:,k];m=a[:,0]>.015
        counts.append(int(m.sum()))
        if counts[-1]<4:
            mods.append(X.new_zeros(N_MOD,2));common.append(mods[-1]);continue
        a=a[m].double()
        ridge=torch.eye(N_MOD,dtype=a.dtype)*(1.+.001*len(a))
        ridge[0,0]=.5
        # Preserve each phase's physical prior. Only within-phase variation
        # in the fused signal (including the encoder) is fitted.
        desired=target[m,k,:].double()
        wt=a[:,:1].square()
        average=(desired*wt).sum(0)/wt.sum()
        b=(desired-average)*a[:,:1]
        delta=torch.linalg.solve(a.T@a+ridge,a.T@b)
        # Shrink all local coefficients together if a weakly visited region
        # would require an extreme extrapolation on the unit context box.
        upper=delta[0].abs()+delta[1:].abs().sum(0)
        delta=delta/(upper/1.5).clamp_min(1.)
        guide=torch.zeros_like(delta)
        guide[0]=base[k].double()*(a[:,0].square().sum()/(a[:,0].square().sum()+.5))
        common.append(guide.float());mods.append(delta.float())
    return torch.stack(common),torch.stack(mods),counts

def embedded(coef):
    # [axes,contexts,2] -> tied diagonal joint blocks and scalar gate.
    v=torch.cat([coef[:,:,:1].expand(-1,-1,7),coef[:,:,1:2]],-1)
    return torch.diag_embed(v).permute(2,0,1,3).reshape(8,-1)

def command_like(mu,B):
    X=B['X'];q=X[:,128:136]
    return command(mu,B['dp'],q,LO,HI,B['limited'])[:,:7]

def kl(d,std):return float(d.square().sum(1).mean()/(2*std**2))
def scale(d,std,cap):return min(1.,sqrt(cap/max(kl(d,std),1.e-16)))

@torch.no_grad()
def fit(model,B,initial):
    t=model.scene;Z=B['Z'];X=B['X'];old=B['old'];p=model.actor
    std=model.std;step=model.n_updates
    cap=CAP[step]
    # Keep the same P3 teacher for all four arms. No risk multiplier here.
    proxy=SimpleNamespace(actor=p,arm='ablate',scene=t,std=std)
    out=fit_directions(proxy,dict(B,X=Z))
    heads=B['heads'];sigma=B['sigma']
    shared,local,counts=weights_for(t,Z,heads,sigma)
    G=p.weight[:,STATE_DIM:]
    # Keep unvisited parameter blocks untouched, including the PG step.
    learnable=G.new_tensor([int(n>=4) for n in counts]).repeat_interleave(N_MOD*8)
    G.add_(.82*learnable*(embedded(shared)-G))
    fixed_w=p.weight.clone();fixed_b=p.bias.clone()
    pre=p(Z)
    out.update(common_kl=kl(pre-old,std),axis_counts=counts)
    dw=fixed_w-initial['weight'];db=fixed_b-initial['bias']
    d0=F.linear(Z,dw,db)
    base_scale=scale(d0,std,cap)
    base_norm=d0.double().square().sum().clamp_min(1.e-14)
    def trial(mod):
        move=dw.clone()
        offset=db.clone()
        if mod is not None:
            delta=.82*embedded(mod)
            side=Z[:,STATE_DIM:]@delta.T
            along=float((side.double()*d0.double()).sum()/base_norm)
            orth=side-along*d0
            # Orthogonalize in empirical Gaussian Fisher space. The risk
            # update has the same total KL as this exact PG + teacher update.
            size=scale(orth,std,min(RISK_CAP[step],.16*kl(d0,std)))
            move.mul_(1.-size*along)
            move[:,STATE_DIM:]+=size*delta
            offset.mul_(1.-size*along)
        else:size=0.
        candidate=F.linear(Z,move,offset)
        factor=base_scale*sqrt(float(base_norm/candidate.double().square().sum().clamp_min(1.e-14)))
        w=initial['weight']+factor*move
        bias=initial['bias']+factor*offset
        mu=F.linear(Z,w,bias)
        return w,bias,mu,command_like(mu,B),size,factor
    plain=trial(None)
    adaptive=model.arm in ('ours','ablate')
    w,bias,mu,action,r_scale,clip=trial(local if adaptive else None)
    p.weight.copy_(w);p.bias.copy_(bias)
    change=mu-old
    out.update(total_kl=kl(change,std),cap=cap,projection=clip,risk_scale=r_scale,
        total_rms=float(change.square().mean().sqrt()),std=std,local_kl=kl(mu-plain[2],std),
        common_actor_kl=kl(plain[2]-old,std),risk_active=adaptive,
        coefficients=local.tolist() if adaptive else [],physical_extra=shared.tolist())
    assert out['total_kl']<=cap+1.e-5 and torch.isfinite(mu).all()
    assert abs(out['total_kl']-out['common_actor_kl'])<1.e-5
    if not adaptive:return out
    score0=score(X,heads,sigma)
    amplit=amplitudes(Z)[:,:,0]
    use=amplit.amax(1)>.05
    assert use.any()
    out.update(active_n=int(use.sum()),mean_score=float(score0[use].mean()),
            mean_width=float((heads[:,1]-heads[:,0])[use].mean()),mean_axis_risk=[
            float(score0[v>.05].mean()) if (v>.05).any() else None for v in amplit.T])
    def compare(name,ref):
        diff=(action-ref[3]).norm(dim=1)[use]*1000.
        out[name+'_mrad']=float(diff.mean())
        out[name+'_p95_mrad']=float(diff.quantile(.95))
        out[name+'_changed']=float((diff>.1).float().mean())
        # Compare *directions* of the changes from the same old actor. Do
        # not let a change in step size masquerade as a rotation.
        baseline=command_like(old,B)
        left=action-baseline;right=ref[3]-baseline
        valid=use&(left.norm(dim=1)>.00025)&(right.norm(dim=1)>.00025)
        out[name+'_angle_n']=int(valid.sum())
        if valid.any():
            a=F.normalize(left[valid].double(),dim=1)
            b=F.normalize(right[valid].double(),dim=1)
            cosine=(a*b).sum(1).clamp(-1.,1.)
            out[name+'_angle_deg']=float(torch.rad2deg(torch.acos(cosine)).mean())
            out[name+'_rotation_pct']=float(100.*(cosine<.9961946981).double().mean())
            out[name+'_orthogonal_mrad']=float(1000.*
                ((1.-cosine.square()).clamp_min(0.).sqrt()*left[valid].norm(dim=1)).mean())
        yaw=mu-old;ab=ref[2]-old
        if ab.norm()>1.e-8 and yaw.norm()>1.e-8:
            out[name+'_equal_step']=float((yaw-ab*(yaw.norm()/ab.norm())).norm()/yaw.norm())
    compare('vs_physics',plain)
    # Intervention on the forecast only. Same data, optimizer, PG, teacher,
    # contact prior and projection rule. No resimulation or return claims.
    order=torch.arange(len(X))
    ids=use.nonzero().flatten()
    order[ids]=ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(7267))]
    within=torch.arange(len(X))
    generator=torch.Generator().manual_seed(7271)
    for k in range(N_AXIS):
        select=(use&(amplit.argmax(1)==k)).nonzero().flatten()
        within[select]=select[torch.randperm(len(select),generator=generator)]
    mid=heads.mean(1,keepdim=True).expand_as(heads)
    for name,h,s in [('permuted',heads[order],sigma[order]),('within',heads[within],sigma[within]),('mid',mid,sigma),
               ('fixed',heads[use].mean(0).expand_as(heads),sigma[use].mean().expand_as(sigma)),
               ('low',heads[:,:1].expand_as(heads),sigma)]:
        ref=trial(weights_for(t,Z,h,s)[1])
        compare(name,ref)
    return out
