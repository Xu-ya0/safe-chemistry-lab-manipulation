"""Add physical bases for local directions. Same features and initial actor for all."""
from functools import lru_cache
import torch
import torch.nn.functional as F
from p5.features import normal_fit
from p7.features import width as old_width,start as old_start,lift as old_lift
from p8.protocol import HERE,SCENES
from p1.report import read
from p3.actuation import command
from p1.analysis.common import LO,HI
AXES=6
CONTEXTS=4
TAIL=AXES*CONTEXTS*8

@lru_cache(maxsize=2)
def selection(t):
    assert t in SCENES
    return read(HERE/'guide/selection.json')['selected'][t]

def width(t):return old_width(t)+(8 if selection(t) else 0)+TAIL

def addition(t,X,b,J,Z):
    from p8.edge.directions import terms as drawer
    from p8.face.directions import terms as button
    return (drawer if t=='close_drawer' else button)(t,X,b,J,Z)[selection(t)]

def start(t):
    d=old_start(t)
    additional=[torch.eye(8)] if selection(t) else []
    d['weight']=torch.cat([d['weight'],*additional,torch.zeros(8,TAIL)],1)
    assert d['weight'].shape==(8,width(t))
    return d

@lru_cache(maxsize=2)
def prior(t):return old_start(t)

def local(t,X,b,J,Z):
    sp,obj,_,_,_,_,gap,load,held,p=b.unbind(1)
    c=lambda x:x.clamp(0.,1.)
    normal,side,up=F.normalize(torch.linalg.solve(J@J.transpose(1,2)+.0018*torch.eye(3,dtype=J.dtype,device=J.device),J),dim=2).unbind(1)
    q=X[:,128:136];dq=X[:,136:144]
    y=X[:,166]*.075;z=X[:,167]*.05
    beta,rho,bias=normal_fit(t)
    actual=(sp-(J[:,0]*dq[:,:7]).sum(1)*beta-bias)/rho
    actual=torch.where(dq[:,:7].abs().amax(1)<.999,actual,.60*sp)
    a=prior(t)
    mu=F.linear(Z,a['weight'].to(X),a['bias'].to(X))
    model=command(mu,q+dq,q,LO.to(X),HI.to(X),(X[:,124:128].argmax(1)!=0)|(load>.01))
    drive=(J@(model[:,:7]-q[:,:7])[:,:,None]).squeeze(-1)
    approaching=beta*drive[:,0]+rho*actual+bias
    closing=torch.maximum(actual*.85,approaching)-obj
    one=torch.ones_like(p)
    zero=one*0.
    def signal(m,u,s=0.):
        return torch.cat([u*m[:,None],(m*s)[:,None]],1)
    if t=='close_drawer':
        moving=c((p-.004)/.020)*c((.130-p)/.002)
        pre=c((.130-p)/.004)*c((.018-gap)/.011)*c((gap+.009)/.007)
        light=c((5.-load)/3.)
        pace=c((closing-.046)/.034)
        low=c((-z-.009)/.012)
        behind=c((.005-gap)/.006)
        trapped=moving*low*c((-z-.015)/.008)*behind*c((gap+.022)/.011)
        corridor=moving*c((.048-gap)/.024)*c((gap+.015)/.011)
        recovery=corridor*light*c((.04-obj)/.028)*c((.032-closing)/.03)
        raised=c((gap+.001)/.005)
        height=low*corridor*raised*light
        press=recovery*c((z+.022)/.006)*c((.018-z)/.012)
        axis=[signal(pre*pace,-normal,-.69),signal(height,up),
              signal(trapped,-up),signal(trapped,-normal,-.32),
              signal(press,normal,-.4),signal(corridor*light*c((y.abs()-.014)/.027),-y.sign()[:,None]*side)]
        off=torch.maximum(low,c((y.abs()-.018)/.033))
        ctx=[one,c((closing+.015)/.11),c((.012-gap)/.016),off]
    elif t=='press':
        offset_y=c((y.abs()-.018)/.029)
        offset_z=c((z.abs()-.008)/.018)
        off=torch.maximum(offset_y,offset_z)
        pre=c((.005-p)/.004)*c((.111-gap)/.052)*c((gap+.025)/.021)
        face=c((.014-gap)/.022)*c((gap+.10)/.038)
        pace=c((closing-.074)/.064)
        impact=pre*c((.042-gap)/.029)*pace
        exposed=face*torch.maximum(c((z.abs()-.008)/.021),c((-gap-.002)/.02))
        deep=face*torch.maximum(c((.012-gap)/.030),c((p-.006)/.019))
        reach=pre*c((gap-.014)/.032)*c((.032-closing)/.025)*(1.-off)
        axis=[signal(impact,-normal,-.80),signal(pre*offset_y,-y.sign()[:,None]*side),
              signal(pre*offset_z,-z.sign()[:,None]*up),signal(exposed,up),
              signal(deep,-normal,-.58),signal(reach,normal)]
        ctx=[one,c((closing+.005)/.16),c((.046-gap)/.055),off]
    else:raise ValueError(t)
    v=torch.stack(axis,1)[:,:,None,:]*torch.stack(ctx,1)[:,None,:,None]
    return v.flatten(1)
def lift(t,X,aux,J):
    if X.ndim==1:return lift(t,X[None],aux[None],J[None])[0]
    Z=old_lift(t,X,aux,J)
    u=local(t,X,aux,J,Z)
    fields=[Z,addition(t,X,aux,J,Z),u] if selection(t) else [Z,u]
    return torch.cat(fields,1)

def design(Z):
    # All four columns multiply the same unit vector. Recover their signed
    # scalar coordinates by a dot product with the normalized first block.
    u=Z[:,-TAIL:].reshape(-1,AXES,CONTEXTS,8)
    return (u*F.normalize(u[:,:,:1,:],dim=-1)).sum(-1)
