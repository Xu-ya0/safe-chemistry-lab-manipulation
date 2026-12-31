"""Franka tool and finger pose from the deployed f5.1.usd joint frames (no IK or privileged pose).
Units are metres and radians. Only used for geometry and training/diagnostic features.
"""
import torch
from torch.nn import functional as F
from math import pi

LINKS=((0.,0.,.333),(0.,0.,0.),(0.,-.316,0.),(.0825,0.,0.),
       (-.0825,.384,0.),(0.,0.,0.),(.088,0.,0.))
TWISTS=(0,-1,1,1,-1,1,1)
TOOL=.107+.1034

def forward(q):
    if q.ndim==1:return tuple(a[0] for a in forward(q[None]))
    assert q.ndim==2 and q.shape[1]>=7
    world=q.new_tensor([-.4,0.,.71])[None].expand(len(q),-1)
    rot=torch.eye(3,dtype=q.dtype,device=q.device)[None].expand(len(q),-1,-1)
    angles=q[:,:7]+q.new_tensor([0.,0.,0.,0.,0.,0.,-pi/4])
    c=angles.cos();s=angles.sin()
    loc=[];axes=[]
    for j,(offset,twist) in enumerate(zip(LINKS,TWISTS)):
        world=world+rot@q.new_tensor(offset)
        e,f,g=rot.unbind(2)
        if twist:
            f,g=twist*g,-twist*f
        u=e*c[:,j:j+1]+f*s[:,j:j+1]
        v=f*c[:,j:j+1]-e*s[:,j:j+1]
        rot=torch.stack([u,v,g],2)
        loc.append(world);axes.append(g)
    tool=world+TOOL*rot[:,:,2]
    axis=torch.stack(axes,1)
    arm=tool[:,None]-torch.stack(loc,1)
    return tool,rot,axis.transpose(1,2),torch.linalg.cross(axis,arm).transpose(1,2)


def fingers(q):
    """Two pad centres near the distal finger mesh, offsets relative to TCP."""
    tool,R,omega,J=forward(q)
    pads=q[:,7:8].clamp(0.,.04)+.007
    d=.006*R[:,:,2]
    offset=torch.stack([d+pads*R[:,:,1],d-pads*R[:,:,1]],1)
    return offset
