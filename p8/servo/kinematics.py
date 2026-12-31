"""Derivative of the complete shared actuation map at the common prior."""
import torch
import torch.nn.functional as F
from p3.actuation import alpha
from p1.analysis.common import LO,HI

def linearize(mu,q,dq,J,limited):
    x=mu[:,:7].tanh()
    vel=mu[:,7]
    gain=torch.where(vel<0.,.75,.15)*(1.-vel.tanh().square())
    joint=q[:,:7]
    raw=joint+alpha(mu)[:,None]*dq[:,:7]+.025*x
    limit_low=LO[:7].to(mu);limit_high=HI[:7].to(mu)
    inc=raw.clamp(limit_low,limit_high)-joint
    valid=(raw>limit_low)&(raw<limit_high)
    deriv=torch.cat([torch.diag_embed(.025*(1.-x.square())),(gain[:,None]*dq[:,:7])[:,:,None]],2)
    deriv=deriv*valid[:,:,None]
    norm=inc.norm(dim=1)
    unit=F.normalize(inc,dim=1)
    remove=deriv-unit[:,:,None]*(unit[:,None]@deriv)
    deriv=torch.where((limited&(norm>.06))[:,None,None],
           (.06/norm.clamp_min(.06))[:,None,None]*remove,deriv)
    end=joint+inc*torch.where(limited,.06/norm.clamp_min(.06),1.)[:,None]
    deriv=deriv*((end>limit_low)&(end<limit_high))[:,:,None]
    return J@deriv

def axes(mu,q,dq,J,limited):
    D=linearize(mu,q,dq,J,limited)
    M=D@D.transpose(1,2)
    # D is in m per unit logit. Attenuate extremely weak directions.
    reg=torch.eye(3,dtype=J.dtype,device=J.device)*(.00125**2)
    basis=torch.linalg.solve(M+reg,D)
    basis=basis/basis.norm(dim=-1,keepdim=True).clamp_min(5.)
    return basis.unbind(1)
