"""Contact coordinates from current observations, shared by all actors.

Each scalar is paired with its projection on the arm joints. No task IDs,
future readings, other objects' simulator poses or pair labels enter the actor.
"""
import torch
import torch.nn.functional as F
from p2.features import OFFSETS
from p2.basis import speeds
from p3.protocol import DT,STATE_DIM
AUX=['speed','obj_speed','brake','follow_or_y','relief_or_z','near','gap','load','held','progress']

def observed(scene,P,xyz,progress,prev,dp,q,J,vel,force,palm,coeff):
    speed=speeds(J,dp[...,:7]-q[...,:7],vel,coeff)[...,0]
    vobj=((progress-prev)/DT).clamp(-.20,.20)
    unit=F.normalize(J,dim=-1)
    normal=unit[...,0,:]
    x,y,z=xyz.unbind(-1)
    load=torch.maximum(force,palm)
    c=lambda a:a.clamp(0.,1.)
    if scene=='close_drawer':
        gap=-x-OFFSETS[scene]
        err=speed-vobj
        gate=c((.014-gap)/.009)*c((gap+.005)/.004)
        b=gate*c((err-.057)/.030)
        u=gate*c((.048-err)/.035)*c((4-load)/3)*c(progress/.003)*c((.16-progress)/.02)
        v=gate*c((load-4.)/4.)
        held=(progress>.13).float()
        axes=torch.stack([normal,normal,normal],-2)
    else:
        gap=-x+progress-OFFSETS[scene]
        gate=c((.149-gap)/.047)*c((gap+.010)/.027)*c((.004-progress)/.004)
        u=gate*y.sign()*c((y.abs()-.025)/.045)
        v=gate*z.sign()*c((z.abs()-.008)/.024)
        b=c((.030-gap)/.018)*c((gap+.006)/.008)*c((.005-progress)/.004)*c((speed-.125)/.065)
        held=(progress>.005).float()
        # Orthogonal tangents do not explicitly push along the contact normal.
        axes=unit-(unit*normal[...,None,:]).sum(-1,keepdim=True)*normal[...,None,:]
        axes[...,0,:]=normal
    extra=torch.stack([speed,vobj,b,u,v,gate,gap,load,held,progress],-1)
    context=torch.stack([speed/.1,vobj/.1,(speed-vobj)/.1,progress/.05,gate,gap/.04,
                         y/.075,z/.05,load/10.,held],-1).clamp(-2,2)
    phase=torch.stack([b,u,v],-1)
    amplitude=phase if scene=='close_drawer' else phase.abs()
    local=torch.cat([P,context,amplitude,(phase[...,None]*axes).flatten(-2)],-1)
    assert local.shape[-1]==STATE_DIM-144
    return local,extra
