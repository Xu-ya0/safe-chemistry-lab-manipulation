"""Pre-training physics probes. Uses only past and current P9 observations."""
import torch
import torch.nn.functional as F
from p1.analysis.common import LO,HI
from p3.actuation import command, alpha
from p5.features import normal_fit
from p9.probes.directions import terms as initial_delta

OPTIONS=('recorded','repeat','reference','ref_repeat','axial','aligned','advance','attenuated')
EXTRA=OPTIONS[4:]


def baseline(t,mu,X,a,J,Z):
    return mu if t=='close_drawer' else mu+initial_delta(t,X,a,J,Z)['v2']


def compensate(mu,dp,q,J,desired,speed,direction):
    """Joint residual in tanh-space, in the existing action box."""
    clip=lambda v:v.clamp(-.998,.998)
    av=alpha(torch.cat([mu[:,:7],speed[:,None]],1))[:,None]
    bias=av*(dp[:,:7]-q[:,:7])
    lo=(LO[:7].to(mu)-q[:,:7]-bias)/.025
    hi=(HI[:7].to(mu)-q[:,:7]-bias)/.025
    lo=clip(lo);hi=clip(hi)
    clamp=lambda v:torch.minimum(torch.maximum(v,lo),hi)
    cur=clamp(mu[:,:7].tanh())
    scale=mu.new_tensor(direction)
    A=J*scale[None,:,None]
    b=desired*scale
    eye=torch.eye(3,dtype=mu.dtype,device=mu.device)
    for _ in range(5):
        err=(b-torch.bmm(A,(bias+.025*cur).unsqueeze(-1)).squeeze(-1))/.025
        g=(A.transpose(1,2)@err[:,:,None]).squeeze(-1)
        blocked=((cur<=lo+1.e-6)&(g<0))|((cur>=hi-1.e-6)&(g>0))
        w=A*(~blocked)[:,None,:].to(mu)
        step=w.transpose(1,2)@torch.linalg.solve(w@A.transpose(1,2)+.0007*eye,err[:,:,None])
        cur=clamp(cur+step.squeeze(-1))
    return torch.cat([cur,speed[:,None]],1)


def variant(t,tag,mu,X,b,J,h,dp,limited):
    """One causally gated residual variant. Never receives a target label."""
    if tag not in EXTRA:
        assert tag in ('reference','ref_repeat')
        return mu
    if mu.ndim==1:
        return variant(t,tag,mu[None],X[None],b[None],J[None],h[None],dp[None],limited[None])[0]
    n=EXTRA.index(tag)
    c=lambda a:a.clamp(0.,1.)
    q=X[:,128:136]
    xyz=lambda a:(J@a[:,:7,None]).squeeze(-1)
    planned=xyz(dp-q)
    base=xyz(command(mu,dp,q,LO.to(mu),HI.to(mu),limited)-q)
    x,y0,z0=base.unbind(1)
    y=X[:,166]*.075
    z=X[:,167]*.05
    sp,obj,_,_,_,_,gap,load,held,p=b.unbind(1)
    elapsed,d20,d60,d120=h.unbind(1)
    beta,rho,bias=normal_fit(t)
    v=(sp-beta*planned[:,0]-bias)/rho
    approach=torch.maximum(beta*x+rho*v+bias,v*.9)
    rx=planned[:,0]
    slow=mu.new_full((len(b),),-3.1)
    if t=='close_drawer':
        # Axial motion should persist for long enough to move the object.
        # Skip low fingertips within the handle plane and leave the release alone.
        pre=c((p-.067)/.012)*c((.130-p)/.0004)
        valid=c((.054-gap)/.014)*c((gap+.004)/.004)*c((.062-y.abs())/.018)
        valid*=c((z+.026)/.005)*c((.029-z)/.011)
        retreat=c((.002-rx)/.010)
        light=c((4.-load)/2.)
        blocked=c((.031-obj)/.021)*c((.045-approach)/.025)
        slow_history=c((.009-d60)/.005)*c((.006-d20)/.004)
        k=(.0038,.0046,.0078,.0058)[n]
        target=k+(.0018,.0028,.0034,.0027)[n]*c(gap/.012)
        if n==2:
            target=target*(.73+.27*slow_history)
        if n==3:
            target*=1.-.50*c((.006-gap)/.006)*c((.018+z)/.012)
            target*=1.-.40*c((.014+obj)/.031)*c((.008-gap)/.008)
            target=target.clamp_min(.0024)
        blend=pre*valid*retreat*light*blocked*c((target-x)/.0015)
        speed=torch.minimum(mu[:,7],slow)
        if n:
            dz=((-.006-z)*.48).clamp(-.002,.007)
            dz=torch.maximum(z0.clamp_max(.006),dz)
            dy=torch.lerp(y0,(-.25*y).clamp(-.005,.005),.60 if n==1 else .87)
            desired=torch.stack([target,dy,dz],1)
            direction=(1.,.26,.62) if n==1 else ((1.,.20,.39) if n==2 else (1.,.5,.88))
        else:
            desired=torch.stack([target,y0,z0],1)
            direction=(1.,.12,.25)
    elif t=='press':
        # Only boost late noncontact motion. Revert to normal braking
        # well outside the previous near-contact and hold regimes.
        free=c((.003-p)/.002)*c((.35-load)/.25)
        far=c((.247-gap)/.034)*c((gap-.106)/.021)
        in_view=c((.114-y.abs())/.033)*c((.076-z.abs())/.03)
        late=c((elapsed-540.)/95.)
        poor=c((.020-d60)/.014)*c((.014-d20)/.012)
        if n in (2,3):
            poor=torch.maximum(poor,.68*c((.034-d120)/.022))
        k=(.012,.015,.021,.016)[n]
        target=k*(.70+.30*c((gap-.111)/.037))
        if n==3:
            target*=1.-.32*c((y.abs()-.032)/.040+((z.abs()-.015)/.025).relu())
        blend=free*far*in_view*late*poor*c((.084-approach)/.033)*c((target-x)/.003)
        speed=torch.where((rx<-.002)|((rx<.005)&(planned[:,1:].norm(dim=1)>.011)),
                          torch.minimum(mu[:,7],slow),mu[:,7])
        if n:
            k2=(0.,.26,.33,.37)[n]
            dy=(-k2*y).clamp(-.014,.014)
            dz=(-k2*z).clamp(-.011,.011)
            desired=torch.stack([target,dy,dz],1)
            direction=(1.,.65,.72) if n==3 else (1.,.34,.51)
        else:
            desired=torch.stack([target,y0,z0],1)
            direction=(1.,.10,.25)
    else:
        raise ValueError(t)
    if not torch.any(blend>0):
        return mu
    alt=compensate(mu,dp,q,J,desired,speed,direction)
    # Blend the realized tanh coordinates; a nearly saturated logit should
    # not suppress a needed, bounded joint-space displacement.
    front=torch.lerp(mu[:,:7].tanh(),alt[:,:7],blend[:,None])
    current=torch.lerp(mu[:,7].tanh(),alt[:,7].tanh(),blend)
    out=torch.cat([front,current[:,None]],1).clamp(-.999999,.999999).atanh()
    assert torch.isfinite(out).all()
    return torch.where((blend>0)[:,None],out,mu)
