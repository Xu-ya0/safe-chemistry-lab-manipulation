"""Train-only model of one-step motion used in a fixed-plan physical probe."""
from functools import lru_cache
import torch
from p1.report import read
from p3.actuation import command
from p1.analysis.common import LO,HI
from p5.features import normal_fit
from p9.post.recovery.servo import compensate,baseline
from p9.post.response.fit import D

EXTRA=('joint','timing','combined','refit')
OPTIONS=('recorded','repeat','reference','ref_repeat')+EXTRA


@lru_cache(maxsize=1)
def coefficients():
    z=read(D/'fit.json')['coeff']
    return {k:torch.tensor(v,dtype=torch.float32) for k,v in z.items()}


def response(J,v,desired,mode):
    """Map velocity goal to the same scale as the kinematic solve."""
    if mode=='timing':return J,desired
    coeff=coefficients()
    scale=coeff['prior'][:,0].to(J)
    if mode=='refit':
        a=coeff['scalar'].to(J)
        M=J*a[None,:,0,None]
        steady=torch.bmm(J,v[:,:,None]).squeeze(-1)*a[:,1]+a[:,2]
    else:
        a=coeff['joint'].to(J)
        M=J*a[None,None,:7]
        steady=torch.bmm(J,(v*a[7:14])[:,:,None]).squeeze(-1)+a[14:]
    return M/scale[None,:,None],desired-steady/scale


def variant(t,tag,mu,X,b,J,h,dp,limited,vel):
    assert t=='press'
    if tag in ('reference','ref_repeat'):return mu
    assert tag in EXTRA
    if mu.ndim==1:
        return variant(t,tag,mu[None],X[None],b[None],J[None],h[None],dp[None],limited[None],vel[None])[0]
    c=lambda u:u.clamp(0.,1.)
    q=X[:,128:136]
    project=lambda x:(J@x[:,:7,None]).squeeze(-1)
    plan=project(dp-q)
    x=project(command(mu,dp,q,LO.to(mu),HI.to(mu),limited)-q)[:,0]
    y=X[:,166]*.075
    z=X[:,167]*.05
    gap=b[:,6]
    load=b[:,7]
    p=b[:,9]
    elapsed,d20,d60,d120=h.unbind(1)
    rx=plan[:,0]
    beta,rho,bias=normal_fit(t)
    v=(b[:,0]-beta*rx-bias)/rho
    approach=torch.maximum(beta*x+rho*v+bias,v*.9)
    free=c((.003-p)/.002)*c((.35-load)/.25)
    in_view=c((.114-y.abs())/.033)*c((.076-z.abs())/.03)
    late=c((elapsed-540.)/95.)
    poor=c((.020-d60)/.014)*c((.014-d20)/.012)
    poor=torch.maximum(poor,.68*c((.034-d120)/.022))
    far=c((.247-gap)/.034)
    if tag=='joint':
        fade=c((gap-.106)/.021)
        target=.021*(.70+.30*c((gap-.111)/.037))
        blend=free*far*fade*in_view*late*poor*c((.084-approach)/.033)*c((target-x)/.003)
        speed=torch.where((rx<-.002)|((rx<.005)&(plan[:,1:].norm(dim=1)>.011)),
                           torch.minimum(mu[:,7],mu.new_full((len(mu),),-3.1)),mu[:,7])
    else:
        # Retain the original final 90 mm and do not brake a healthy nominal approach.
        fade=c((gap-.090)/.018)
        lost=c((.070-approach)/.039)*c((.024-d20)/.013)
        need=torch.maximum(poor,lost)
        target=.021*(.74+.26*c((gap-.098)/.039))
        blend=free*far*fade*in_view*late*need*c((.090-approach)/.034)*c((target-x)/.004)
        speed=torch.where((rx<.006)|(plan[:,1:].norm(dim=1)>.015),
                           torch.minimum(mu[:,7],mu.new_full((len(mu),),-3.1)),mu[:,7])
    if not torch.any(blend>0):return mu
    desired=torch.stack([target,(-.33*y).clamp(-.014,.014),(-.33*z).clamp(-.011,.011)],1)
    M,bias=response(J,vel,desired,tag)
    alt=compensate(mu,dp,q,M,bias,speed,(1.,.34,.51))
    front=torch.lerp(mu[:,:7].tanh(),alt[:,:7],blend[:,None])
    finish=torch.lerp(mu[:,7].tanh(),alt[:,7].tanh(),blend)
    action=torch.cat([front,finish[:,None]],1).clamp(-.999999,.999999).atanh()
    assert torch.isfinite(action).all()
    return torch.where(blend[:,None]>0,action,mu)
