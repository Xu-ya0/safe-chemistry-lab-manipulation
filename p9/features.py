"""Shared action features for the four methods. All new steering columns start at zero."""
from functools import lru_cache
import torch
import torch.nn.functional as F
from p1.report import read
from p8.servo import features as old
from p8.servo.kinematics import axes
from p9.probes.directions import terms
from p9.advance.model import features as progress_features,D
from p9.advance.memory import batch
from p9.protocol import SCENES,HERE
from p5.features import normal_fit
from p3.actuation import command
from p1.analysis.common import LO,HI
AXES=old.AXES+4
CONTEXTS=old.CONTEXTS
TAIL=AXES*CONTEXTS*8
EXTRA=(AXES-old.AXES)*CONTEXTS*8

@lru_cache(maxsize=2)
def selection(t):
    assert t in SCENES
    return read(HERE/'selection.json')['selected'][t]

@lru_cache(maxsize=2)
def prior(t):return old.start(t)

def width(t):return old.width(t)+D+EXTRA+(8 if selection(t) else 0)

def start(t):
    d=old.start(t)
    add=[torch.eye(8)] if selection(t) else []
    d['weight']=torch.cat([d['weight'][:,:-old.TAIL],*add,torch.zeros(8,D+TAIL)],1)
    assert d['weight'].shape==(8,width(t))
    return d

def directed(t,X,b,J,h,mu):
    """All temporal coordinates are causal. Only a physical basis, no action override."""
    sp,obj,_,_,_,_,gap,load,held,p=b.unbind(1)
    elapsed,dx20,dx60,dx120=h.unbind(1)
    c=lambda v:v.clamp(0.,1.)
    q=X[:,128:136];dq=X[:,136:144]
    y=X[:,166]*.075;z=X[:,167]*.05
    limited=(X[:,124:128].argmax(1)!=0)|(load>.01)
    nx,ny,nz=axes(mu,q,dq,J,limited)
    drive=command(mu,q+dq,q,LO.to(X),HI.to(X),limited)
    project=lambda u:(J@u[:,:7,None]).squeeze(2)
    dp=project(dq)
    ref=project(drive-q)
    beta,rho,bias=normal_fit(t)
    v=(sp-beta*dp[:,0]-bias)/rho
    v=torch.where(dq[:,:7].abs().amax(1)<.999,v,.60*sp)
    speed=torch.maximum(v*.90,beta*ref[:,0]+rho*v+bias)-obj
    # The three lagged windows measure different things: recent acceleration,
    # true lack of a full second of progress and sustained nonpenetration.
    late=c((elapsed-480.)/180.)
    def signal(g,base):return g[:,None]*base
    if t=='close_drawer':
        moving=c((p-.038)/.030)*c((.130-p)/.00025)
        light=c((4.-load)/3.)
        behind=c((gap+.004)/.004)*c((.053-gap)/.020)
        touch=moving*light*behind
        height=c((z+.025)/.011)*c((.024-z)/.015)
        clear=height*c((.071-y.abs())/.023)
        withdrawing=c((.002-dp[:,0])/.016)
        slow=c((.041-obj)/.030)*c((.036-speed)/.031)
        missing=c((.0025-ref[:,0])/.003)
        wait=c((.007-dx60)/.005)*c((.006-dx20)/.004)
        recover=touch*slow*clear*withdrawing*missing
        # When fingers are low, raise only while there is space in front.
        align=touch*c((gap+.001)/.006)
        tangent=signal(-z.sign()*c((z.abs()-.009)/.013),nz)+signal(-y.sign()*c((y.abs()-.018)/.026),ny)
        follow=touch*clear*slow*wait*c((.009-ref[:,0])/.009)
        excess=c((speed-.070)/.038)
        unload=moving*c((.018-gap)/.017)*c((gap+.004)/.006)*excess
        axis=[signal(recover,nx),signal(align,tangent),signal(follow,nx),signal(unload,-nx)]
        ctx=[torch.ones_like(p),wait,withdrawing,late*c((.017-dx120)/.015)]
    elif t=='press':
        free=c((.004-p)/.003)*c((1.5-load)/1.4)
        wait=c((.014-dx60)/.010)*c((.010-dx20)/.007)
        far=c((.216-gap)/.013)*c((gap-.090)/.023)*free
        clear=c((.129-y.abs())/.061)*c((.077-z.abs())/.051)
        miss_y=c((y.abs()-.017)/.046)
        miss_z=c((z.abs()-.006)/.024)
        off=torch.maximum(miss_y,miss_z)
        # Recover progress only while both the plan and the physical motion
        # are slow; decay this term BEFORE the final approach to the surface.
        slow=c((.069-speed)/.052)*c((.057-sp)/.040)
        target=far*clear*slow*wait*late
        tangent=signal(-miss_y*y.sign(),ny)+signal(-miss_z*z.sign(),nz)
        align=free*c((.216-gap)/.041)*c((gap+.001)/.026)
        align=align*(.28+.72*torch.maximum(late*wait,c((.133-gap)/.050)))
        lead=free*c((.116-gap)/.036)*c((gap-.034)/.024)*clear
        support=lead*c((.102-speed)/.069)
        last=free*c((.039-gap)/.026)*c((gap+.017)/.015)
        over=c((speed-(.117-.023*off))/.042)
        axis=[signal(target,nx),signal(align,tangent),signal(support,nx),signal(last*over,-nx)]
        ctx=[torch.ones_like(p),wait,off,late*c((.024-dx120)/.021)]
    else:raise ValueError(t)
    return (torch.stack(axis,1)[:,:,None,:]*torch.stack(ctx,1)[:,None,:,None]).flatten(1)

def lift(t,X,aux,J,h):
    if X.ndim==1:return lift(t,X[None],aux[None],J[None],h[None])[0]
    assert h.shape==(len(X),4)
    Z=old.lift(t,X,aux,J)
    d=prior(t)
    mu=F.linear(Z,d['weight'].to(X),d['bias'].to(X))
    fields=[Z[:,:-old.TAIL]]
    choice=selection(t)
    if choice is not None:
        added=terms(t,X,aux,J,Z)[choice]
        fields.append(added)
        mu=mu+added
    temporal=progress_features(t,X,aux,J,h)
    # Public descriptors are scaled uniformly across methods. They include
    # the clock and changes in progress, never any learned risk scores.
    fields.extend([temporal*.25,Z[:,-old.TAIL:],directed(t,X,aux,J,h,mu)])
    return torch.cat(fields,1)

def sequence(t,X,aux,J,lens):
    return lift(t,X,aux,J,batch(t,aux,lens))

def design(Z):
    u=Z[:,-TAIL:].reshape(-1,AXES,CONTEXTS,8)
    return (u*F.normalize(u[:,:,:1],dim=-1)).sum(-1)

def progress_inputs(Z):
    return Z[:,-TAIL-D:-TAIL]*4.
