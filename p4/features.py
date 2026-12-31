"""Causal local action coordinates for all four linear actors.

Raw progress and gap from the existing contact stream are retained. In the
194-vector they saturate at 100 mm of travel / 80 mm of separation, which
hides the final part of drawer travel and some failed button approaches.
"""
import torch
import torch.nn.functional as F
from p4.protocol import STATE_DIM
N_AXIS=5
N_MOD=6
WIDTH=STATE_DIM+8*N_AXIS*N_MOD

def lift(t,X,aux,J):
    if X.ndim==1:return lift(t,X[None],aux[None],J[None])[0]
    assert X.shape[1]==STATE_DIM and J.shape==(*X.shape[:1],3,7)
    c=lambda x:x.clamp(0.,1.)
    sp,obj,_,_,_,_,gap,load,held,p=aux.unbind(-1)
    unit=F.normalize(J,dim=-1)
    n=unit[:,0];y=X[:,166]*.075;z=X[:,167]*.05
    # Damped inverse in normalized task coordinates. A raw J_x direction
    # on the drawer moves the fingers down faster than it pushes forward.
    gram=unit@unit.transpose(1,2)
    dual=F.normalize(torch.linalg.solve(gram+.012*torch.eye(3,dtype=X.dtype,device=X.device),unit),dim=-1)
    nx,ny,nz=dual.unbind(1)
    warn=X[:,158:160].amax(1)
    wrong=(X[:,146:150].sum(1)).clamp(0.,1.)
    if t=='close_drawer':
        rel=sp-obj
        brake=X[:,170]
        push=X[:,171]
        # Extra effort only when the drawer is slowing down before completing
        # travel, within reach and without a heavy load.
        end=c((p-.045)/.035)*c((.136-p)/.006)
        lag=end*c((.045-obj)/.03)*c((.042-rel)/.036)*c((3.5-load)/3.)
        lag=lag*c((.022-gap)/.010)*c((gap+.004)/.005)
        release=X[:,172]
        # Recover the handle height before asking for extra normal travel.
        center=c(p/.015)*c((.138-p)/.008)*c((.019-gap)/.009)*c((gap+.010)/.006)
        center=center*c((z.abs()-.008)/.013)*c((6-load)/3.)
        amp=torch.stack([brake,push,lag,release,center],1)
        axes=torch.stack([nx,nx,nx,nx,nz*z.sign()[:,None]],1)
        context=torch.stack([torch.ones_like(p),c((rel-.035)/.055),c(gap/.008),
                             c(p/.105),c(obj/.08),torch.maximum(c(warn*2.),c((z.abs()-.008)/.016))],1)
    elif t=='press':
        # Anticipate a miss before reaching the button, without suppressing
        # the sustained press. The fourth axis covers a stalled free approach.
        before=c((.004-p)/.003)*c((gap+.015)/.016)
        close=before*c((.065-gap)/.030)
        b=close*c((sp-.110)/.070)
        side=before*c((.12-gap)/.055)*c((y.abs()-.027)/.043)
        vertical=before*c((.11-gap)/.055)*c((z.abs()-.009)/.022)
        stall=c((.194-gap)/.025)*c((gap-.13)/.022)*c((.018-sp)/.022)*c((2.-load)/2.)
        late=c((.080-gap)/.060)*c((gap+.018)/.016)*c((.005-p)/.003)
        miss=late*torch.maximum(c((y.abs()-.052)/.032),c((z.abs()-.024)/.018))
        amp=torch.stack([b,side,vertical,stall,miss],1)
        axes=torch.stack([nx,ny*y.sign()[:,None],nz*z.sign()[:,None],nx,nx],1)
        context=torch.stack([torch.ones_like(p),c((sp-.085)/.10),c((.045-gap)/.04),
            c((z.abs()-.010)/.025),c((y.abs()-.026)/.055),torch.maximum(wrong,c(warn*3.))],1)
    else:raise ValueError(t)
    # One block per axis × local context, with all 7 projected coordinates
    # and the corresponding DP speed channel. Every policy sees the same map.
    blocks=amp[:,:,None]*context[:,None,:]
    features=blocks[:,:,:,None]*torch.cat([axes,torch.ones_like(amp[:,:,None])],-1)[:,:,None,:]
    return torch.cat([X,features.flatten(1)],1)

def amplitudes(Z):
    return Z[:,STATE_DIM:].reshape(-1,N_AXIS,N_MOD,8)[:,:,:,7]

def prior(t,X):
    # (joint projection, DP speed) supervision in the extra local coordinates.
    # Supplied identically to all methods, in addition to P3 directions.
    if t=='close_drawer':return X.new_tensor([[0.,0.],[0.,0.],[.46,0.],[0.,0.],[-.55,0.]])
    return X.new_tensor([[0.,-.045],[-.48,0.],[-.30,0.],[.16,0.],[-.12,-.08]])

def score(X,heads,sigma):
    # Optimistic and pessimistic short-horizon expectiles. The immediate
    # high-load estimate from the frozen contact encoder covers palm-first
    # impacts, which are rare in the warm-start split.
    low,high=heads.unbind(1)
    w=.65+.30*sigma
    v=torch.lerp(low,high,w)
    signal=X[:,158:160].amax(1)
    return v+(1.-v.clamp(0.,1.))*signal

def correction(t,X,heads,sigma):
    r=score(X,heads,sigma)
    c=lambda a:a.clamp(0.,1.)
    zero=torch.zeros_like(r)
    # Signed change relative to the shared physically guided update. The
    # critic can relax braking, cancel continued effort or ask for unloading.
    if t=='close_drawer':
        danger=c((r-.45)/.53)
        brake=-.32*danger
        follow=-.29*c((r-.025)/.35)
        late=-.75*c((r-.025)/.28)
        relief=-.20*c(r/.6)
        recover=.68*c((r-.015)/.3)
        joint=torch.stack([.22*brake,follow,late,relief,recover],1)
        speed=torch.stack([brake,1.2*follow,zero,relief,zero],1)
    else:
        danger=c((r-.10)/.65)
        side=c((r-.04)/.4)
        # Align first when a low tip-contact forecast coincides with a large
        # lateral miss. Increase vertical correction on predicted heavy impact.
        joint=torch.stack([-.16*danger,.70*side,-1.20*side,
                           -.45*c(r/.25),-.30*danger],1)
        speed=torch.stack([-.40*danger,zero,zero,zero,-.22*danger],1)
    return torch.stack([joint,speed],2)
