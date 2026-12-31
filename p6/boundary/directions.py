"""Four independent changes of pre-decode actor coordinates for simulation experiments."""
import torch
from torch.nn import functional as F
from p5.repair.geometry import forward
from p6.geometry.signals import constants
from p2.features import OFFSETS

EXTRA=('brake','correct','both','extended')
OPTIONS=('recorded','repeat','reference','ref_repeat',*EXTRA)
def terms(t,X,aux,J):
    assert X.ndim in (1,2)
    if X.ndim==1:return {k:v[0] for k,v in terms(t,X[None],aux[None],J[None]).items()}
    assert J.shape==(len(X),3,7)
    n=len(X)
    c=lambda x:x.clamp(0.,1.)
    sp,obj,_,_,_,_,gap,load,held,p=aux.unbind(-1)
    y=X[:,166]*.075;z=X[:,167]*.05
    dq=X[:,136:143]
    drive=(J@dq.unsqueeze(-1)).squeeze(-1)
    gram=J@J.transpose(1,2)
    pinv=torch.linalg.solve(gram+.0018*torch.eye(3,dtype=X.dtype,device=X.device),J)
    axis=F.normalize(pinv,dim=-1)
    normal,side,up=axis.unbind(1)
    def latent(q,speed):
        return torch.cat([q,speed[:,None]],1)
    def scale(s,q):return s[:,None]*q
    zeros=torch.zeros_like(p)
    if t=='close_drawer':
        # Unloaded before the goal. Following a coasting drawer is not a stall.
        eligible=c((p-.018)/.021)*c((.132-p)/.003)*c((.055-gap)/.024)*c((gap+.006)/.007)
        eligible=eligible*c((4.5-load)/3.0)*c((.038-obj)/.026)
        withdrawal=torch.maximum(c((.012-sp)/.029),c((-drive[:,0]+.001)/.007))
        demand=eligible*c((.027-(sp-obj))/.035)
        engage=demand*withdrawal
        brake=latent(zeros[:,None]*normal,-2.05*engage)
        # A fraction of the correction persists until contact. Existing load,
        # speed and remaining-travel gates taper it near an impact.
        nudge=1.55*demand*(.30+.70*withdrawal)*(.62+.38*c(gap/.007))
        correct=latent(scale(nudge,normal),zeros)
        center=-.95*c((z.abs()-.006)/.017)*z.sign()*eligible
        extra=latent(scale(center,up),zeros)
    elif t=='press':
        # Approximate the most advanced fingertip and the one most closely
        # aligned with the target. Only the pose and current opening are used.
        q=X[:,128:136];_,rot,W,_=forward(q)
        hull,half,_=constants(t)
        offsets=(hull.to(X).flatten(0,1)[None]@rot.transpose(1,2)).view(n,2,-1,3)
        extension=q[:,7].clamp(0.,.04)
        offsets=offsets+X.new_tensor([1.,-1.])[None,:,None,None]*rot[:,None,None,:,1]*extension[:,None,None,None]
        tip=offsets.flatten(1,2)
        lead=tip[torch.arange(n,device=X.device),tip[:,:,0].argmax(1)]
        lead_gap=gap+OFFSETS[t]-half[0].to(X)-lead[:,0]
        excess=torch.maximum(c(((lead[:,1]+y).abs()-.026)/.020),c(((lead[:,2]+z).abs()-.018)/.018))
        tilt=c((rot[:,2,1].abs()-.28)/.40)
        alignment=torch.maximum(c((y.abs()-.033)/.036),c((z.abs()-.014)/.020))
        miss=torch.maximum(alignment,tilt)
        offset=torch.maximum(miss,.6*excess)
        approach=c((.005-p)/.0038)*c((.104-gap)/.050)*c((gap+.020)/.017)
        motion=c((sp-.042)/.071)
        close=c((.044-lead_gap)/.032)*c((lead_gap+.022)/.016)
        fast=c((sp-.090)/.089)
        hazard=torch.maximum(c((dq.norm(dim=1)-.19)/.38),fast)
        brake_state=approach*motion*offset*(.28*hazard+.72*close)
        brake=latent(scale(-.38*brake_state,normal),-1.02*brake_state)
        # Counter only the components driving an off-centre hand farther away.
        # Keep the original servo in both axes when DP is already correcting.
        away_y=c((drive[:,1]*y.sign()+.002)/.024)
        away_z=c((drive[:,2]*z.sign()+.002)/.023)
        center_y=c((y.abs()-.018)/.031)
        center_z=c((z.abs()-.008)/.017)
        a=approach*torch.maximum(tilt,c((y.abs()-.043)/.033))
        move_y=scale(-a*y.sign()*center_y*(.46+1.06*away_y),side)
        move_z=scale(-a*z.sign()*center_z*(.64+1.12*away_z),up)
        correct=latent(move_y+move_z,zeros)
        passed=c((.0038-p)/.0030)*c((-gap-.009)/.016)*c((gap+.143)/.055)
        error=torch.maximum(c((y.abs()-.045)/.034),c((z.abs()-.024)/.020))
        inward=c((drive[:,0]+.004)/.011)
        # No outer motor override. This term affects the same 8 latent outputs.
        withdraw=passed*error*(.45+.55*inward)
        extra=latent(scale(-2.2*withdraw,normal),-2.1*withdraw)
    else:raise ValueError(t)
    return dict(brake=brake,correct=correct,both=brake+correct,extended=brake+correct+extra)
