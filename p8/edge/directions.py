"""Causal support-edge tests. The returned vectors are ACTOR features, in logits.
No joint commands, measured force directions, progress labels, or lookahead enter this file.
"""
import torch
from functools import lru_cache
from p3.actuation import alpha
from p7.features import lift, start

EXTRA=('level','clear','sequence','finish')
OPTIONS=('recorded','repeat','reference','ref_repeat',*EXTRA)

@lru_cache(maxsize=1)
def anchor():
    return start('close_drawer')

def terms(t,X,aux,J,Z=None):
    assert t=='close_drawer'
    if X.ndim==1:
        z=None if Z is None else Z[None]
        return {k:v[0] for k,v in terms(t,X[None],aux[None],J[None],z).items()}
    if Z is None:Z=lift(t,X,aux,J)
    assert J.shape==(len(X),3,7)
    a=anchor()
    mu=Z@a['weight'].to(X).T+a['bias'].to(X)
    sp,obj,_,_,_,_,gap,load,held,p=aux.unbind(-1)
    c=lambda x:x.clamp(0,1)
    y=X[:,166]*.075
    z=X[:,167]*.050
    dp=X[:,136:143]
    old=mu[:,:7].tanh()
    D=(J@dp[:,:,None]).squeeze(2)
    ref=alpha(mu)[:,None]*D+.025*(J@old[:,:,None]).squeeze(2)
    before=c((p-.012)/.021)*c((.130-p)/.001)
    corridor=before*c((.055-gap)/.024)*c((gap+.020)/.008)*c((.079-y.abs())/.024)
    low=c((-z-.012)/.007)
    edge=c((-z-.019)/.004)
    behind=c((.004-gap)/.003)
    # Once below the bottom edge, upward torque can wedge the fingers.
    # Unload to the front before resuming upward motion. The neutral z
    # position increment compensates the downward drift of the position servo.
    retreat=edge*behind
    free=c((.009+gap)/.006)*c((6.-load)/4.)
    allow=torch.maximum(free,retreat)
    inch=c((.005-gap)/.004)*edge
    neutral=ref[:,2].clamp(max=.0020)
    lift_goal=torch.maximum(ref[:,2],.006+.004*c((-z-.012)/.014))
    level=low*free*(1.-retreat)
    clear=retreat*c((18.-load)/7.)
    smooth_x=(2.*(gap-.004)).clamp(-.006,.001)
    back=torch.minimum(ref[:,0],smooth_x)
    # Replay with frozen DP may still withdraw after making progress.
    # Request a bounded re-engagement only for slow handles and light loads,
    # when the tool is inside the front-face height band.
    nudge=c((z+.022)/.006)*c((.018-z)/.010)*c((.052-obj)/.031)*c((.019-sp+obj)/.024)
    nudge=nudge*c((.021-gap)/.011)*c((gap+.004)/.004)*c((3.-load)/2.)*c((p-.069)/.028)
    press_goal=torch.maximum(ref[:,0],.004+.002*c(gap/.008))
    # All targets are local J*dq, not changes to the simulator. Damped
    # Cartesian correction then bounded reallocation across saturated joints.
    def toward(dx,dz,blend,slow_down):
        v=torch.stack([dx,ref[:,1],dz],1)
        slow=torch.lerp(mu[:,7],torch.minimum(mu[:,7],mu.new_full((len(X),),-1.78)),slow_down)
        L=torch.cat([mu[:,:7],slow[:,None]],1)
        goal=(v-alpha(L)[:,None]*D)/.025
        I=.0018*torch.eye(3,device=J.device,dtype=J.dtype)
        joints=old.clone()
        for _ in range(3):
            r=goal-(J@joints[:,:,None]).squeeze(2)
            W=(1.-.94*joints.abs()**6).clamp_min(.06)
            JW=J*W[:,None]
            inc=JW.transpose(1,2)@torch.linalg.solve(JW@J.transpose(1,2)+I,r[:,:,None])
            joints=(joints+inc.squeeze(2)).clamp(-.969,.969)
        delta=torch.cat([joints.atanh(),slow[:,None]],1)-mu
        return (blend*corridor)[:,None]*delta
    up=toward(ref[:,0],lift_goal,level,0.)
    away=toward(back,neutral,clear,1.)
    x=ref[:,0]+inch*(back-ref[:,0])
    zref=lift_goal+retreat*(neutral-lift_goal)
    combined=low*allow*c((18.-load)/7.)
    seq=toward(x,zref,combined,retreat)
    x2=torch.lerp(x,press_goal,nudge)
    z2=torch.lerp(ref[:,2],zref,low)
    last=toward(x2,z2,torch.maximum(combined,nudge),torch.maximum(retreat,nudge*c((-D[:,0]-.007)/.013)))
    return dict(level=up,clear=away,sequence=seq,finish=last)
