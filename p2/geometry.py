"""Object context extension. Scene geometry at reset is privileged simulation
state, shared by every residual policy. Never read the rollout seed online.
"""
import random
import numpy as np
import torch
from torch import nn
from p2.features import CAL, PairNet, DIMS, KEYS, Stream, features
from p2.protocol import digest

def replay_layout(seed):
    """Offline reconstruction of positions from PressTask.reset on P1 train.
    The observed target is checked in every training record. Online we use
    measured positions directly and save them to the episode.
    """
    rng=random.Random(seed)
    y=rng.uniform(-.06,.04)
    ys=[y,y+rng.uniform(-.25,-.15),y+rng.uniform(-.40,-.30)]
    rng.shuffle(ys)
    z=1.1+np.random.RandomState(seed).uniform(-.1,.1)
    return np.array([[.4,j,z] for j in ys])

def context(xyz,layout):
    # Same local coordinates regardless of which distractor was created first.
    v=xyz[...,None,:]+(layout[0]-layout[1:])
    x,y,z=[v[...,k] for k in range(3)]
    r=np.sqrt(y*y+z*z)
    k=r.argmin(-1)
    select=lambda arr:np.take_along_axis(arr,k[...,None],axis=-1)[...,0]
    pose=select(y)
    s=select(r)
    f=np.stack([pose/.075,s/.075,np.abs(pose)/.05,
                (s-.05)/.025,(s-.10)/.025,r.max(-1)/.18,
                (select(x)+.03)/.020,(select(x)+.052)/.020,
                np.minimum(np.abs(xyz[...,1]),np.abs(pose))/.04,
                (np.abs(xyz[...,1])-np.abs(pose))/.06],-1)
    return f.clip(-4,4).astype(np.float32)

class ContextNet(PairNet):
    def __init__(self):
        nn.Module.__init__(self)
        self.net=nn.Sequential(nn.Linear(DIMS+10,72),nn.SiLU(),nn.Linear(72,48),nn.SiLU(),
                               nn.Linear(48,len(KEYS)))

def load():
    with torch.random.fork_rng(devices=[]):
        net=ContextNet()
    net.load_state_dict(torch.load(CAL/'context'/'contact.pt',map_location='cpu',weights_only=True))
    return net.eval().requires_grad_(False)

class PairStream(Stream):
    def __init__(self,scene):
        super().__init__(scene)
        self.context_net=load() if scene=='press' else None

    @torch.no_grad()
    def read_both(self,xyz,dp,q,J,vel,tips,palm,progress,layout):
        args=[np.asarray(v,dtype=float) for v in (xyz,dp,q,J,vel,tips,palm,progress)]
        prev=args[0] if self.prev is None else self.prev
        x=features(self.scene,*args,prev)
        self.prev=args[0].copy()
        first=self.net.probabilities(torch.from_numpy(x))
        if self.context_net is None:return first,first
        v=np.concatenate([x,context(args[0],layout)])
        return first,self.context_net.probabilities(torch.from_numpy(v))

def input_context(ep):
    from p2.dataset import source
    layout=replay_layout(ep.seed)
    d,_=source(ep.task,ep.rep,ep.arm)
    with np.load(d/f"ep{ep.row['episode']:04d}.npz") as z:
        assert abs(z['initial'][:3]-layout[0]).max()<1.e-6
    return np.concatenate([ep.inp,context(ep.x[:,57:60],layout)],1)
