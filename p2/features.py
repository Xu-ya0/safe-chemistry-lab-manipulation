"""Strictly causal per-frame object and approach features, shared by all policies.

Batched calculations use only data at t and earlier. This module has no access to
PhysX pair reports, the simulator object ID, future plans, or success labels.
"""
from pathlib import Path
import torch
import numpy as np
from torch import nn
from p2.protocol import HERE, DT, H
from p2.objects import CLASSES

CAL=HERE/'calibration'
OFFSETS={'close_drawer':.028515210184191578,'press':.05120576581359799}
DIMS=38
N_CLASS=len(CLASSES)
KEYS=['p_'+k for k in CLASSES]+['now_'+k for k in CLASSES]+['in_3','in_18','high_tip','high_palm']
# The network predicts the next dominant pair class within H, current pair,
# short/long contact probability and 12-step force risk.
def features(scene,xyz,dp,q,J,vel,tips,palm,progress,prev):
    # All inputs are numpy arrays with optional leading dimension.
    pos=xyz.copy()
    if scene=='press':pos[...,0]-=progress
    norm=lambda v: np.linalg.norm(v,axis=-1)
    d=dp[...,:7]-q[...,:7]
    velocity=(J@vel[...,None])[...,0]
    drive=(J@d[...,None])[...,0]
    lateral=norm(pos[...,1:])
    gap=-pos[...,0]-OFFSETS[scene]
    speed=(xyz-prev)/DT
    f=norm(tips).sum(-1)
    hand=norm(palm)
    # Fixed physical scales, entered in metres, seconds, newtons.
    a=np.stack([gap/.01,gap/.05,lateral/.05,pos[...,1]/.05,pos[...,2]/.03,
                progress/.02,q[...,7]/.005,dp[...,7]/.005,
                f/5.,hand/5.,norm(d)/.1],-1)
    x=np.concatenate([a,speed/.12,velocity/.12,drive/.02,
                      J[...,0,:6]/.5,J[...,2,:3]/.5,
                      tips.reshape((*gap.shape,6))/5.,palm/5.],-1)
    assert x.shape[-1]==DIMS
    return np.clip(x,-5,5).astype(np.float32)

def from_trace(scene,x,palm):
    xyz=x[:,57:60]
    return features(scene,xyz,x[:,:8],x[:,84:92],x[:,108:129].reshape(-1,3,7),
                    x[:,60:67],x[:,74:80].reshape(-1,2,3),palm,x[:,20],
                    np.concatenate([xyz[:1],xyz[:-1]]))

class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(DIMS,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU(),
                               nn.Linear(48,len(KEYS)))
    def forward(self,x):return self.net(x)
    def probabilities(self,x):
        z=self(x)
        return torch.cat([z[...,:6].softmax(-1),z[...,6:12].softmax(-1),z[...,12:].sigmoid()],-1)

def load_net(scene):
    p=CAL/scene/'contact.pt'
    with torch.random.fork_rng(devices=[]):
        net=PairNet()
    net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
    return net.eval().requires_grad_(False)

class Stream:
    def __init__(self,scene):
        self.scene=scene
        self.net=load_net(scene)
        self.reset()
    def reset(self):
        self.prev=None
    @torch.no_grad()
    def read(self,xyz,dp,q,J,vel,tips,palm,progress):
        args=[np.asarray(v,dtype=float) for v in (xyz,dp,q,J,vel,tips,palm,progress)]
        prev=args[0] if self.prev is None else self.prev
        x=features(self.scene,*args,prev)
        self.prev=args[0].copy()
        return self.net.probabilities(torch.from_numpy(x))
