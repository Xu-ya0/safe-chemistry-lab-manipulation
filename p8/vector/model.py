"""Directionally resolved 12-step cost supervision. No future information in features."""
import torch
from torch import nn
import torch.nn.functional as F
from gymnasium.spaces import Box
from p2.controller import critic
from critic import DualSynthesisCostCritic
from p2.features import OFFSETS
from p4 import risk
from p5.repair.geometry import forward
from p5.features import normal_fit
from p6.geometry.signals import constants
from pathlib import Path

HERE=Path(__file__).resolve().parent
WEIGHTS=HERE/'weights'
D=68
FIELDS=('cost','peak','front','down','up','palm')

def vector(t,X,J=None):
    assert t in OFFSETS and X.ndim==2
    old=risk.inputs(X)
    q=X[:,128:136]
    dq=X[:,136:143]
    _,R,W,K=forward(q)
    if J is None:J=K
    dx=(J@dq[:,:,None]).squeeze(2)
    omega=(W@dq[:,:,None]).squeeze(2)
    sp=X[:,160]*.1;obj=X[:,161]*.1
    gap=X[:,165]*.04;y=X[:,166]*.075;z=X[:,167]*.05
    beta,rho,offset=normal_fit(t)
    actual=(sp-beta*dx[:,0]-offset)/rho
    actual=torch.where((sp.abs()<.199)&(dq.abs().amax(1)<1.),actual,sp*.6)
    hull,half,_=constants(t)
    # Transform both finger meshes. All boxes are the fixed task geometry.
    rel=(hull.flatten(0,1).to(X)[None]@R.transpose(1,2)).view(len(q),2,-1,3)
    rel=rel+X.new_tensor([1.,-1.])[None,:,None,None]*R[:,None,None,:,1]*q[:,7,None,None,None].clamp(0,.04)
    rel=rel.flatten(1,2)
    pos=rel+torch.stack([-gap-OFFSETS[t],y,z],1)[:,None]
    front=-pos[:,:,0]-half[0].to(X)
    my=half[1].to(X)-pos[:,:,1].abs()
    mz=half[2].to(X)-pos[:,:,2].abs()
    f=torch.maximum(front,torch.maximum(-my,-mz))
    near=f.amin(1)
    ix=torch.arange(len(q),device=q.device)
    i=front.argmin(1)
    tip_y=pos[ix,i,1];tip_z=pos[ix,i,2]
    rot=torch.linalg.cross(omega,rel[ix,i])
    proj=dx+rot
    lift=pos[:,:,2].amax(1)
    bottom=pos[:,:,2].amin(1)
    c=lambda x:x.clamp(0,1)
    near_plane=c((.016-front.amin(1))/.015)
    # Signed top and bottom exposures, continuously tapered by distance.
    below=c((-z-.010)/.015)*near_plane
    above=c((z-.010)/.015)*near_plane
    width=c((y.abs()-.023)/.030)*near_plane
    feat=torch.stack([gap/.012,y/.050,z/.022,dx[:,0]/.020,dx[:,1]/.024,dx[:,2]/.020,
        (actual-obj)/.12,R[:,2,1],R[:,0,1],R[:,2,2],R[:,1,2],
        q[:,7]/.025,omega.norm(dim=1)/.12,tip_y/.04,tip_z/.024,
        near/.014,front.amin(1)/.014,(lift+half[2].to(X))/.022,(bottom-half[2].to(X))/.022,
        proj[:,0]/.02,proj[:,2]/.02,below,above,width,
        below*c((proj[:,2]+.003)/.016),above*c((.003-proj[:,2])/.016),
        near_plane*c((sp-obj)/.105),near_plane*c((actual-obj)/.10)],1)
    assert feat.shape==(len(X),D-risk.D)
    return torch.cat([old,feat.clamp(-2.,2.)],1)

def labels(post,tips,palm,lens):
    first=risk.labels(post,lens)
    vectors=torch.stack([(-tips[:,:,0]).relu().sum(1),(-tips[:,:,2]).relu().sum(1),
                         tips[:,:,2].relu().sum(1),palm],1)
    seq=[]
    for x in vectors.split(lens):
        u=F.pad(x,(0,0,0,risk.LOOK-1)).unfold(0,risk.LOOK,1).amax(2)
        seq.append((u/10.).square().clamp(0,1.25))
    return torch.cat([first,torch.cat(seq)],1)

def build(dual):
    if dual:
        m=DualSynthesisCostCritic(Box(-float('inf'),float('inf'),(D,)),Box(-1.,1.,(8,)),[64,64],'tanh')
        for net in m.net_lst:net[-1]=nn.Linear(64,len(FIELDS))
    else:
        m=critic(D)
        m[-1]=nn.Linear(64,len(FIELDS))
    return m

def path(t,dual):
    return WEIGHTS/(t+('_dual.pt' if dual else '_single.pt'))

def init(t,dual):
    m=build(dual)
    p=torch.load(path(t,dual),map_location='cpu',weights_only=True)
    assert p['task']==t and p['dual']==dual
    m.load_state_dict(p['model'])
    return m

def estimates(m,feats,dual):
    if dual:
        left,right=m.forward_dual(feats)
        low=torch.minimum(left,right);high=torch.maximum(left,right)
    else:low=high=m(feats)
    def clip(z):
        return torch.cat([z[:,:1].clamp(0,1.5),z[:,1:].clamp(0,1.25)],1)
    return clip(low),clip(high)

def training_loss(m,x,y,dual):
    pairs=zip(m.forward_dual(x),(.15,.90)) if dual else ((m(x),.50),)
    loss=0.
    weights=x.new_tensor([2.,2.,1.,1.,1.,1.])
    for out,tau in pairs:
        e=y-out
        loss=loss+2.*(torch.where(e>=0,tau,1.-tau)*weights*e.square()).mean()
    return loss/(2. if dual else 1.)
