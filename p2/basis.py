"""Shared causal contact features and local axes. No action is returned here.

The actor is one zero-initialized linear map. All controllers have the same
inputs and can learn either sign on every channel. The direction and step
size constraints are imposed on parameter updates in barrier.py only.
"""
import json
import torch
from torch.nn import functional as F
from p2.features import OFFSETS, CAL, KEYS

AUX=['speed','allow','approach','side_y','side_z','gate','drive','contact','held','side']
N_AUX=len(AUX)
STATE_DIM=144+len(KEYS)+10+3+7*3
NORM=12.  # shared physical feature scaling before the linear actor
def spec(scene):
    return json.loads((CAL/scene/'model.json').read_text())

def speeds(J,dq,vel,coeff):
    return ((J@dq.unsqueeze(-1)).squeeze(-1)*coeff[...,0]
           +(J@vel.unsqueeze(-1)).squeeze(-1)*coeff[...,1]+coeff[...,2])

def observed(scene,P,xyz,progress,dp,q,J,vel,force,palm,coeff):
    """Vectorized in leading dims. State used identically in data replay and rollout."""
    speed=speeds(J,dp[...,:7]-q[...,:7],vel,coeff)
    v=speed[...,0]
    unit=F.normalize(J,dim=-1)
    x,y,z=xyz.unbind(-1)
    p8=1-P[...,0]
    p3=P[...,12]
    long=P[...,13]
    contact=torch.maximum(force,palm)
    free=(contact<=.10).to(v)
    if scene=='close_drawer':
        # Gap to nominal handle. Estimate closing speed relative to the drawer
        # conservatively with the free-motion approach model before impact.
        gap=-x-OFFSETS[scene]
        allow=(.067**2+2*.22*gap.clamp(0,.025)).sqrt()
        hold=(progress>.12).to(v)
        gate=(.22*p8+.78*p3)*free
        side=torch.zeros_like(gate)
        ay=az=side
    else:
        # Joint urgency combines imminent contact, mount/palm risk and
        # misalignment. Tangent channels remain visible further upstream.
        gap=-x+progress-OFFSETS[scene]
        hold=(progress>.005).to(v)
        risk=(P[...,2:6].sum(-1)+P[...,14:16].sum(-1)).clamp(0,1)
        allow=(.100**2+2*.20*gap.clamp(0,.03)).sqrt()-.025*risk
        gate=(.28*p8+.72*p3)*free*(1.-hold)
        # Only context features. No measured future contact or scene ID.
        side=((x+.175)/.090).clamp(0,1)*(1.-hold)*free
        side=side*(.45+.3*long+.25*risk)
        ay=torch.sign(y)*((y.abs()-.018)/.04).clamp(0,1)*side
        az=torch.sign(z)*((z.abs()-.010)/.020).clamp(0,1)*side
    excess=((v-allow+.008)/.030).clamp(0,1.25)
    approach=gate*excess
    extras=torch.stack([v,allow,approach,ay,az,gate,gap,contact,hold,side],-1)
    context=torch.stack([v/.1, allow/.1, p8, p3, long, gap/.04,
                         y/.075,z/.05,contact/10.,hold],-1).clamp(-2,2)
    axes=torch.stack([approach,ay,az],-1)
    local=torch.cat([P,context,NORM*axes,NORM*(axes[...,None]*unit).flatten(-2)],-1)
    assert local.shape[-1]==STATE_DIM-144
    return local,extras

def from_x(scene,x,palm,P,coeff):
    xx=torch.as_tensor(x,dtype=P.dtype)
    palm=torch.as_tensor(palm,dtype=P.dtype)
    return observed(scene,P,xx[:,57:60],xx[:,20],xx[:,:8],xx[:,84:92],
                    xx[:,108:129].reshape(-1,3,7),xx[:,60:67],xx[:,16],
                    palm.norm(dim=-1),coeff)
