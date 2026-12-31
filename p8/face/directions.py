"""Localized approach calibration in policy coordinates, common to all methods.
Current kinematics, learned velocity model, and the fixed P7 guide only.
"""
from functools import lru_cache
import torch
import torch.nn.functional as F
from p2.features import OFFSETS
from p5.repair.geometry import forward
from p5.features import normal_fit
from p6.geometry.signals import constants
from p1.analysis.common import LO,HI
from p3.actuation import command
from p7.features import lift, start

EXTRA=('pace','center','both','settle')
OPTIONS=('recorded','repeat','reference','ref_repeat',*EXTRA)

@lru_cache(maxsize=1)
def anchor():
    return start('press')

def terms(t,X,aux,J,Z=None):
    assert t=='press'
    if X.ndim==1:
        z=None if Z is None else Z[None]
        return {k:v[0] for k,v in terms(t,X[None],aux[None],J[None],z).items()}
    if Z is None:Z=lift(t,X,aux,J)
    assert J.shape==(len(X),3,7)
    a=anchor()
    mu=Z@a['weight'].to(X).T+a['bias'].to(X)
    sp,obj,_,_,_,_,gap,load,held,p=aux.unbind(-1)
    c=lambda x:x.clamp(0,1)
    def scale(s,v):return s[:,None]*v
    y=X[:,166]*.075;z=X[:,167]*.050
    q=X[:,128:136];dq=X[:,136:144]
    # Work from the planned speed of the existing shared actor. The
    # unmodified DP drive can greatly overstate the speed near the target.
    limited=(X[:,124:128].argmax(1)!=0)|(load>0)
    ref=command(mu,q+dq,q,LO.to(X),HI.to(X),limited)
    drive=(J@(ref[:,:7]-q[:,:7]).unsqueeze(-1)).squeeze(2)
    beta,rho,constant=normal_fit(t)
    measured=(sp-beta*(J[:,0]*dq[:,:7]).sum(1)-constant)/rho
    measured=torch.where(dq[:,:7].abs().amax(1)<.99,measured,sp*.62).clamp(-.3,.32)
    speed=beta*drive[:,0]+rho*measured+constant
    I=torch.eye(3,dtype=X.dtype,device=X.device)
    pinv=torch.linalg.solve(J@J.transpose(1,2)+.0018*I,J)
    normal,side,up=F.normalize(pinv,dim=-1).unbind(1)
    _,rot,_,_=forward(q)
    hull,half,_=constants(t)
    points=(hull.flatten(0,1).to(X)[None]@rot.transpose(1,2)).view(len(q),2,-1,3)
    direction=X.new_tensor([1.,-1.])[None,:,None,None]
    points=points+direction*rot[:,None,None,:,1]*q[:,7,None,None,None].clamp(0.,.04)
    rel=torch.stack([-gap-OFFSETS[t],y,z],1)
    points=points.flatten(1,2)+rel[:,None]
    # Nearest point that can engage the button rather than the first point
    # to reach its plane anywhere in space.
    face=-points[:,:,0]-half[0].to(X)
    margins=half[1:].to(X)-points[:,:,1:].abs()
    dist=torch.maximum(face,-margins.amin(2)).amin(1)
    v=points[torch.arange(len(q),device=X.device),face.argmin(1)]
    fy,fz=v[:,1],v[:,2]
    face_gap=face.amin(1)
    bend=c((rot[:,2,1].abs()-.32)/.42)
    mis=torch.maximum(c((fy.abs()-.027)/.016),c((fz.abs()-.021)/.016))
    tilt=torch.maximum(bend,mis)
    riskzone=c((.0045-p)/.0035)*c((gap+.025)/.021)*c((4.-load)/3.0)
    close=riskzone*c((.030-face_gap)/.020)*c((.055-dist)/.027)
    fast=torch.maximum(speed,.90*measured)
    cap=.117-.020*tilt+.010*c((face_gap-.009)/.020)
    exceed=c((fast-cap)/.062)
    # Lower normal speed during the last few centimetres, independently of
    # whether the original DP action has already been slowed.
    k=close*exceed
    brake=torch.cat([scale(-.61*k,normal),(-.53*k)[:,None]],1)
    ey=.75*y+.25*fy;ez=.68*z+.32*fz
    off_y=c((ey.abs()-.018)/.027);off_z=c((ez.abs()-.009)/.015)
    early=c((.124-gap)/.051)*c((gap+.010)/.024)*riskzone
    away_y=c((drive[:,1]*ey.sign()+.006)/.021)
    away_z=c((drive[:,2]*ez.sign()+.004)/.018)
    sy=-ey.sign()*early*off_y*(.27+.66*away_y)
    sz=-ez.sign()*early*off_z*(.24+.47*away_z)
    align=torch.cat([scale(sy,side)+scale(sz,up),torch.zeros_like(p)[:,None]],1)
    # A shallow press already registers. Reduce driving farther through the
    # moving face and into the surrounding fixture during the hold.
    beyond=torch.maximum(c((-gap-.005)/.020),c((p-.014)/.018))
    passing=c((.010-gap)/.010)*c((gap+.12)/.040)
    excess=c((fast-.035)/.099)
    settle=passing*beyond*(.25+.75*excess)
    hold=torch.cat([scale(-.77*settle,normal),(-.84*settle)[:,None]],1)
    return dict(pace=brake,center=align,both=brake+align,settle=brake+align+hold)
