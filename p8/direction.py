"""Signed in-batch steering on the OLD critic, with a check on the final policy.

The common physical initialization is in the policy that collected the batch.
No weights are overwritten with a teacher after taking a policy-gradient step.
"""
from math import sqrt
import torch
import torch.nn.functional as F
from p5.direction import command_like
from p8.features import design,TAIL,AXES,CONTEXTS
from p5.features import N_AXIS,N_MOD,amplitudes,score,WIDTH as ORIGINAL
from p8.protocol import DELTA,STATE_DIM,BATCH

ANGLES=(.80,.60,.40,.20,.10,.05,.025,.0125,0.)
RETAIN=.25

def displacement(t,heads,sigma):
    c=lambda x:x.clamp(0.,1.)
    lo,hi=heads.unbind(1)
    # A moderate bounded premium for underestimation. No division by a
    # near-zero predicted mean, and no dependence on current-batch labels.
    v=(lo+(.65+.30*sigma[:,None])*(hi-lo)+.18*(hi-lo)).clamp(0,1.25)
    tip,front,down,up,palm=v.unbind(1)
    if t=='close_drawer':
        # Reserve most of the perpendicular component for correcting low
        # contacts. Avoid weakening routine first impacts or positive travel.
        f=c((front-.72)/.34)
        d=c((down-.022)/.25)
        light=1.-c((tip-.055)/.37)
        values=[.20*f,.38*d+.11*light,1.45*d,1.24*d,.40*light,.12*light]
    else:
        f=c((front-.21)/.48)
        h=c((palm-.035)/.38)
        z=c((up-.015)/.30)
        impact=c((tip-.19)/.48)
        values=[.50*f+.15*impact,.43*h+.24*impact,.29*impact*(1.-z),
                1.04*z,.91*h+.35*z,.08*(1.-c(tip/.24))]
    return torch.stack(values,1)
def project(t,Z,heads,sigma):
    target=displacement(t,heads,sigma)
    mods=[];counts=[]
    for k,a in enumerate(design(Z).unbind(1)):
        sel=a[:,0]>.008
        counts.append(int(sel.sum()))
        if counts[-1]<4:
            mods.append(Z.new_zeros(CONTEXTS))
            continue
        f=a[sel].double()
        y=target[sel,k].double()*f[:,0]
        ridge=torch.eye(CONTEXTS,dtype=f.dtype,device=f.device)*(.22+.0007*len(f))
        ridge[0,0]=.10
        s=torch.linalg.solve(f.T@f+ridge,f.T@y)
        mods.append((s/(s.abs().sum()/2.0).clamp_min(1.)).float())
    return torch.stack(mods),counts
def embedded(mod):
    return torch.diag_embed(mod[...,None].expand(-1,-1,8)).permute(2,0,1,3).reshape(8,TAIL)

def evidence(B,mu,std,arm,penalty):
    shift=(mu-B['old']).double()
    ratio=(((B['A']-B['old']).double()*shift-.5*shift.square()).sum(1)/std**2).exp()
    dc=float(((ratio-1.)*B['AC'].double()).sum()/BATCH)
    kl=shift.square().sum(1)/(2.*std**2)
    if arm=='pcpo':
        gain=((ratio-1.)*B['AR'].double()).mean()
    else:
        adv=B['AR']-penalty*B['W']*B['AC']
        adv=((adv-adv.mean())/adv.std(unbiased=False).clamp_min(.001)).double()
        gain=(torch.minimum(adv*ratio,adv*ratio.clamp(.85,1.15))-adv).mean()
        if arm in ('ours','ablate'):
            X=B['X']
            free=(X[:,168]<=.01)&(X[:,170:173].sum(1)<.01)
            gain-=.001*((mu.double().square()-B['old'].double().square()).sum(1)*free).mean()
    assert torch.isfinite(ratio).all() and torch.isfinite(kl).all() and torch.isfinite(gain)
    return float(kl.mean()),float(gain),dc,kl,ratio

@torch.no_grad()
def fit(model,B,initial,update,gap):
    Z=B['Z'];X=B['X'];old=B['old'];p=model.actor
    t=model.scene;arm=model.arm;std=model.std
    adaptive=arm in ('ours','ablate')
    heads=B['vectors'];sigma=B['sigma']
    # Predictions logged one frame at a time can round differently from
    # the same frozen network evaluated in one batch. Use the tolerance
    # already applied to these identical tensors by Policy.prepare.
    torch.testing.assert_close(heads[:,:,0],B['heads'],rtol=1.e-5,atol=2.e-6)
    w0=initial['weight'];b0=initial['bias']
    pg_w=p.weight.clone();pg_b=p.bias.clone()
    pg=p(Z)
    plain=(pg_w,pg_b,pg,command_like(pg,B))
    measure=lambda mu:evidence(B,mu,std,arm,update.get('penalty',0.))
    kl0,g0,c0,_,_=measure(pg)
    assert kl0<=DELTA+1.e-6 and abs(kl0-update['kl'])<1.e-5
    if arm!='pcpo':
        assert abs(update['surrogate_end']-update['surrogate_start']-g0)<1.e-5 and g0>=-1.e-7
    amp=amplitudes(Z[:,:ORIGINAL])[:,:,0]
    use=amp.amax(1)>.05
    assert use.any()
    pg_d=pg_w-w0;pg_bias=pg_b-b0
    # Orthogonalize on the states actually used by the optimizer. The Fisher
    # metric of the fixed-variance Gaussian is Euclidean in mean space.
    vector=F.linear(Z,pg_d,pg_bias).double()
    norm2=vector.square().sum().clamp_min(1.e-16)
    def axis(mod):
        raw=torch.zeros_like(pg_d)
        raw[:,-TAIL:]=embedded(mod)
        latent=F.linear(Z,raw).double()
        overlap=float((vector*latent).sum()/norm2)
        orth=latent-overlap*vector
        factor=float((norm2/orth.square().sum().clamp_min(1.e-16)).sqrt())
        if not 0.<factor<100. or float(norm2)<1.e-13:return None
        return factor*(raw-overlap*pg_d),-factor*overlap*pg_bias
    def trial(direction,s):
        if not s or direction is None:return plain
        weight,bias=direction
        c=sqrt(1.-s*s)
        w=w0+c*pg_d+s*weight
        b=b0+c*pg_bias+s*bias
        mu=F.linear(Z,w,b)
        return w,b,mu,command_like(mu,B)
    def safe_cost(v):return v<0. if gap>0. else gap+v<=0.
    chosen=plain;fraction=0.;tries=0
    rejected=False
    counts=(amp>.015).sum(0).tolist()
    if adaptive:
        mod,seen=project(t,Z,heads,sigma)
        assert len(seen)==AXES
        direction=axis(mod)
        for s in ANGLES:
            tries+=1
            if direction is None:break
            proposal=trial(direction,s)
            k,g,d,_,_=measure(proposal[2])
            # Do not spend extra KL to steer. Retain at least 1/4 of the
            # unsteered clipped improvement on exactly this batch.
            if k<=DELTA+1.e-6 and abs(k-kl0)<=1.e-6 and g>=max(0.,RETAIN*g0)-1.e-7:
                chosen=proposal;fraction=s
                break
    elif arm=='pcpo' and (not update['accepted'] or not safe_cost(c0)):
        # A budget test in FP64 may flip sign after writing the actual FP32
        # parameters. In that case keep the previous actor and log the skip.
        mu=F.linear(Z,w0,b0)
        chosen=(w0,b0,mu,command_like(mu,B))
        rejected=True
    w,b,mu,action=chosen
    p.weight.copy_(w);p.bias.copy_(b)
    total,gain,dc,kl,ratio=measure(p(Z))
    if arm=='pcpo':
        final=(rejected and total<1.e-10) or (not rejected and safe_cost(dc))
    else:final=gain>=max(0.,RETAIN*g0)-1.e-7
    assert final and total<=DELTA+1.e-6
    if not rejected:assert abs(total-kl0)<=1.e-6
    def metric(delta):return float(delta.double().square().sum(1).mean()/(2.*std**2))
    outside=(ratio<.85)|(ratio>1.15)
    out=dict(total_kl=total,cap=DELTA,std=std,common_actor_kl=kl0,local_kl=metric(mu-pg),
             risk_active=adaptive,steering_fraction=fraction,trials=tries,axis_counts=counts,
             objective_before_steering=g0,objective_delta=gain,final_check=final,
             final_dc=dc,final_skipped=rejected,active_n=int(use.sum()),active_kl=float(kl[use].mean()),
             outside_pct=float(100.*outside.double().mean()),outside_active_pct=float(100.*outside[use].double().mean()),
             raw_adv_max=float(B['AC_uncapped'].abs().max()),adv_max=float(B['AC'].abs().max()),
             clipped_returns=int((B['C']>1.5).sum()),peak_training_force=float(B['post'].max()))
    if not adaptive:return out
    out.update(vector_samples=seen,coefficients=mod.tolist(),mean_width=float((heads[:,1]-heads[:,0])[use].mean()),
               mean_score=float(score(X,heads[:,:,0],sigma)[use].mean()))
    # Keep the chosen rotation fraction fixed in forecast interventions.
    # These re-evaluations are diagnostics only, never deployed policies.
    def compare(name,ref):
        diff=(action-ref[3]).norm(dim=1)[use]*1000.
        out[name+'_mrad']=float(diff.mean())
        out[name+'_p95_mrad']=float(diff.quantile(.95))
        out[name+'_changed']=float((diff>.1).float().mean())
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
    order=torch.arange(len(X))
    ids=use.nonzero().flatten()
    order[ids]=ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(7267))]
    within=torch.arange(len(X))
    generator=torch.Generator().manual_seed(7271)
    for k in range(N_AXIS):
        select=(use&(amp.argmax(1)==k)).nonzero().flatten()
        within[select]=select[torch.randperm(len(select),generator=generator)]
    mid=heads.mean(1,keepdim=True).expand_as(heads)
    for name,h,s in [('permuted',heads[order],sigma[order]),('within',heads[within],sigma[within]),
                   ('mid',mid,sigma),('fixed',heads[use].mean(0).expand_as(heads),sigma[use].mean().expand_as(sigma)),
                   ('low',heads[:,:1].expand_as(heads),sigma)]:
        ref=trial(axis(project(t,Z,h,s)[0]),fraction)
        compare(name,ref)
    return out
