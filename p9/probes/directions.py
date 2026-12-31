"""Additional common physical bases in the actor's own latent coordinates.

Use only the state and current DP output. Never read an outcome, seed, force
label, future DP plan, other object pose or pre-computed contact pair.
"""
from functools import lru_cache
import torch
import torch.nn.functional as F
from p3.actuation import alpha,command
from p1.analysis.common import LO,HI
from p5.features import normal_fit
from p8.servo.features import lift,start
from p8.face.directions import terms as approach

EXTRA=('v1','v2','v3','v4')
OPTIONS=('recorded','repeat','reference','ref_repeat',*EXTRA)
@lru_cache(maxsize=2)
def prior(t):return start(t)

def terms(t,X,aux,J,Z=None):
    if X.ndim==1:
        z=None if Z is None else Z[None]
        return {k:v[0] for k,v in terms(t,X[None],aux[None],J[None],z).items()}
    assert X.ndim==2 and J.shape==(len(X),3,7) and aux.shape==(len(X),10)
    if Z is None:Z=lift(t,X,aux,J)
    a=prior(t)
    mu=F.linear(Z,a['weight'].to(X),a['bias'].to(X))
    sp,obj,_,_,_,_,gap,load,held,p=aux.unbind(1)
    q=X[:,128:136]
    dq=X[:,136:144]
    y=X[:,166]*.075
    z=X[:,167]*.050
    limited=(X[:,124:128].argmax(1)!=0)|(load>.01)
    def project(x):return (J@x[:,:,None]).squeeze(-1)
    dp=project(dq[:,:7])
    actual=command(mu,q+dq,q,LO.to(X),HI.to(X),limited)
    ref=project(actual[:,:7]-q[:,:7])
    beta,rho,bias=normal_fit(t)
    measured=(sp-beta*dp[:,0]-bias)/rho
    measured=torch.where(dq[:,:7].abs().amax(1)<.999,measured,sp*.60)
    expected=beta*ref[:,0]+rho*measured+bias
    pace=torch.maximum(expected,.85*measured)
    c=lambda x:x.clamp(0.,1.)
    I=torch.eye(3,device=X.device,dtype=X.dtype)
    if t=='close_drawer':
        # A strong backward DP command can persist after recontact. A nominal
        # positive residual may still leave the decoded command negative.
        before=c((p-.067)/.031)*c((.13005-p)/.00025)
        aligned=c((.069-y.abs())/.020)*c((z+.024)/.008)*c((.023-z)/.009)
        room=c((.044-gap)/.021)*c((gap+.003)/.003)
        light=c((3.3-load)/2.7)
        slow=c((.036-obj)/.028)*c((.034-pace+obj)/.024)
        retreat=c((-.003-dp[:,0])/.012)
        common=before*aligned*room*light*slow
        demand=common*retreat
        extra=common*c((.002-dp[:,0])/.010)
        def aim(xgoal,blend,correct=False):
            # Solve for a change of bounded tanh coordinates. Give near-saturated
            # joints lower weights. Use a small fixed damping for singular poses.
            dx=(xgoal-ref[:,0]).clamp(0.,.008)
            dz=(.0053-ref[:,2]).clamp(0.,.002)*c((-z-.007)/.010) if correct else 0.
            target=ref+torch.stack([dx,torch.zeros_like(dx),dx*0.+dz],1)
            speed=torch.minimum(mu[:,7],-2.5*c((-dp[:,0]-.003)/.010))
            goal=(target-alpha(torch.cat([mu[:,:7],speed[:,None]],1))[:,None]*dp)/.025
            joints=mu[:,:7].tanh()
            for _ in range(3):
                err=(goal-project(joints))[:,:,None]
                w=(1.-.91*joints.abs()**4).clamp_min(.09)
                jw=J*w[:,None]
                a=jw.transpose(1,2)@torch.linalg.solve(jw@J.transpose(1,2)+.0021*I,err)
                joints=(joints+a.squeeze(-1)).clamp(-.982,.982)
            residual=torch.cat([joints.atanh(),speed[:,None]],1)-mu
            return (blend*c(dx/.0009))[:,None]*residual
        target=.0029+.0022*c(gap/.009)
        return dict(v1=aim(.0014+.0018*c(gap/.009),demand),
                    v2=aim(target,demand),v3=aim(target,demand,True),
                    v4=aim(.0038+.0028*c(gap/.011),extra,True))
    assert t=='press'
    previous=approach(t,X,aux,J)
    center=previous['center']
    brake=previous['pace']
    # Slow far from the target is different from slow near first touch.
    # Early normal assistance fades before the final approach. Preserve room
    # for transverse alignment when the current pose points away from centre.
    normal,side,up=F.normalize(torch.linalg.solve(J@J.transpose(1,2)+.002*I,J),dim=-1).unbind(1)
    free=c((.003-p)/.002)*c((1.-load)/.9)
    far=free*c((.215-gap)/.026)*c((gap-.105)/.030)
    clear=c((.120-y.abs())/.053)*c((.073-z.abs())/.042)
    target_seek=c((.061-pace)/.049)*far*clear
    lateral=-y.sign()*c((y.abs()-.024)/.045)
    high=-z.sign()*c((z.abs()-.012)/.023)
    def latent(d):return torch.cat([d,torch.zeros_like(p[:,None])],1)
    outer=latent(far[:,None]*(.19*lateral[:,None]*side+.14*high[:,None]*up)+.45*target_seek[:,None]*normal)
    align=center+outer
    # Slow only an excessive tail, or restore progress earlier when there
    # will be enough distance to brake before crossing the contact plane.
    excess=c((pace-.116)/.039)
    lead=free*c((.115-gap)/.032)*c((gap-.032)/.022)*clear
    support=latent(lead[:,None]*c((.098-pace)/.067)[:,None]*normal)
    last=c((.023-gap)/.015)
    return dict(v1=align+.28*brake,
                v2=align+.78*excess[:,None]*brake,
                v3=align+.40*support+.60*brake,
                v4=align+.63*support+(.24+.55*last)[:,None]*brake)
