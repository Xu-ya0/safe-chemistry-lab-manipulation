"""Causal progress descriptors; regressors for the offline update only."""
from pathlib import Path
from functools import lru_cache
import torch
from torch import nn
from p5.features import normal_fit

ROOT=Path(__file__).resolve().parent
D=22

def features(t,X,b,J,h):
    # Speeds and distances use untruncated b, unlike the normalized encoder suffix.
    v,obj,_,_,_,_,gap,load,_,p=b.unbind(1)
    dc=(J@X[:,136:143,None]).squeeze(2)
    a,r,offset=normal_fit(t)
    sensed=(v-a*dc[:,0]-offset)/r
    sensed=torch.where(X[:,136:143].abs().amax(1)<.999,sensed,v*.6)
    j,u,w,z=h.unbind(1)
    y=X[:,166]*.075;up=X[:,167]*.050
    drawer=t=='close_drawer'
    residual=.130-p if drawer else gap-.111
    travel=.002 if drawer else .005
    r=torch.stack([gap/(.020 if drawer else .15),residual/.030,p/(.13 if drawer else .005),
            y/.040,up/.018,torch.sqrt(y**2+up**2)/.040,v/.07,obj/.05,sensed/.05,
            (sensed-obj)/.05,load/4.,dc[:,0]/.020,dc[:,1]/.02,dc[:,2]/.02,X[:,156],
            X[:,158:160].amax(1),X[:,135]/.025,(j-530.)/170.,u/travel,w/travel,
            z/(2*travel),(w-u)/travel],1).clamp(-3.,3.)
    assert r.shape==(len(X),D)
    return r

def make_net():
    return nn.Sequential(nn.Linear(D,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
class Progress(nn.Module):
    def __init__(self,dual):
        super().__init__()
        self.models=nn.ModuleList([make_net() for k in range(1+int(dual))])
    def forward(self,x):
        return torch.cat([m(x) for m in self.models],1)
    def estimates(self,x):
        raw=self(x).clamp(0.,1.)
        return torch.stack([raw.amin(1),raw.amax(1)],1)
    def loss(self,x,y):
        pred=self(x)
        e=y[:,None].float()-pred
        tau=x.new_tensor([.15,.9] if len(self.models)==2 else [.5])
        return 2.*(torch.where(e>=0,tau,1.-tau)*e.square()).mean()

def path(t,dual):
    return ROOT/'weights'/(t+('_dual' if dual else '_single')+'.pt')

@lru_cache(maxsize=4)
def existing(t,dual):
    with torch.random.fork_rng(devices=[]):
        net=Progress(dual)
    state=torch.load(path(t,dual),map_location='cpu',weights_only=True)
    assert state['task']==t and state['dual']==dual and state['versions']==['p2','p3','p4']
    net.load_state_dict(state['state'])
    return net.eval().requires_grad_(False)
