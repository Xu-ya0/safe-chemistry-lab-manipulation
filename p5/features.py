"""Causal local controls. All four arms share this feature space and prior.
An activation is a basis function, not an added command. A fresh actor is zero.
"""
import torch
import torch.nn.functional as F
from p5.protocol import STATE_DIM
from p4.features import score
from p2.basis import spec
from functools import lru_cache

N_AXIS=7
N_MOD=6
WIDTH=STATE_DIM+8*N_AXIS*N_MOD

AXES={'close_drawer':('brake','follow','reacquire','unload','height','lateral','retreat'),
      'press':('brake','lateral','height','advance','miss','align_first','unload')}


@lru_cache(maxsize=2)
def normal_fit(t):
    return tuple(spec(t)['kinematics']['coeff'][0])


def lift(t,X,aux,J):
    if X.ndim==1:
        return lift(t,X[None],aux[None],J[None])[0]
    assert X.shape[1]==STATE_DIM and J.shape==(len(X),3,7)
    c=lambda a:a.clamp(0.,1.)
    sp,obj,_,_,_,_,gap,load,held,p=aux.unbind(-1)
    unit=F.normalize(J,dim=-1)
    gram=unit@unit.transpose(1,2)
    inv=torch.linalg.solve(gram+.012*torch.eye(3,dtype=X.dtype,device=X.device),unit)
    normal,side,up=F.normalize(inv,dim=-1).unbind(1)
    # Signed direction points along the current offset, coefficients are negative to align.
    y=X[:,166]*.075
    z=X[:,167]*.05
    ey=side*y.sign()[:,None]
    ez=up*z.sign()[:,None]
    warn=X[:,158:160].amax(1)
    wrong=X[:,146:150].sum(1).clamp(0.,1.)
    # The free-space model is an estimate based on the unmodified DP command.
    # Recover measured Cartesian speed as well. Both variables are causal.
    projected=(J[:,0]*X[:,136:143]).sum(1)
    beta,rho,offset=normal_fit(t)
    measured=(sp-beta*projected-offset)/rho
    measured=torch.where(X[:,136:143].abs().amax(1)<1.,measured,sp)
    if t=='close_drawer':
        rel=sp-obj
        brake=X[:,170]
        follow=X[:,171]
        unload=X[:,172]
        # Incomplete travel is only observable once the drawer has moved. During
        # ballistic coasting, leave space for the handle. Never push after closing.
        in_travel=c((p-.008)/.025)*c((.133-p)/.003)
        slow=c((.053-obj)/.034)
        within=c((.071-gap)/.021)*c((gap+.012)/.009)
        light=c((4.5-load)/3.0)
        seek=in_travel*slow*within*light
        off=torch.maximum(c((z.abs()-.010)/.014),c((y.abs()-.018)/.026))
        # Don't accelerate into a receding gap if the relative impact speed is high.
        demand=c((.049-rel)/.036)
        catch=seek*demand*(1.-.24*off)*c((gap+.004)/.004)
        # Follow before the handle has stopped. An unloaded, moving drawer
        # can coast to rest short of the goal even at moderate speed.
        coast=in_travel*c((.095-obj)/.033)*c((obj-.003)/.03)*light
        coast=coast*c((.027-gap)/.012)*c((gap+.003)/.005)*c((.028-rel)/.032)
        follow=torch.maximum(follow,coast)
        follow_zone=c((p-.003)/.019)*c((.136-p)/.006)*within*c((6.-load)/3.)
        centering=follow_zone*(.40+.60*slow)
        restore_z=centering*c((z.abs()-.005)/.014)
        restore_y=centering*c((y.abs()-.011)/.024)
        # Suppress unproductive withdrawal when alignment and recontact are needed.
        retreat=seek*torch.maximum(c((.006-sp)/.020),c((-.009-measured)/.028))
        amp=torch.stack([brake,follow,catch,unload,restore_z,restore_y,retreat],1)
        axes=torch.stack([normal,normal,normal,normal,ez,ey,normal],1)
        context=torch.stack([torch.ones_like(p),c((rel-.019)/.064),c(gap/.019),c(p/.12),off,
                             torch.maximum(c(warn*2.),c(load/6.))],1)
    elif t=='press':
        before=c((.0045-p)/.0035)
        facing=c((gap+.022)/.016)*before
        arm=facing*c((.162-gap)/.061)
        # Permit transverse correction before the final centimetres. The
        # normal component independently limits speed there and while misaligned.
        height_err=c((z.abs()-.006)/.022)
        side_err=c((y.abs()-.019)/.051)
        miss=torch.maximum(c((z.abs()-.016)/.021),c((y.abs()-.044)/.043))
        sy=arm*side_err
        sz=arm*height_err
        near=facing*c((.057-gap)/.031)
        approach=torch.maximum(measured,sp*.85)
        fast=near*c((approach-.086)/.090)
        align_first=arm*miss*c((approach-.060)/.073)*c((.112-gap)/.055)
        free=c((.227-gap)/.030)*c((gap-.092)/.04)*c((.030-sp)/.032)*c((2.-load)/2.)
        overshoot=c((.028-gap)/.027)*c((gap+.100)/.032)*miss*before
        high=c((load-5.5)/4.5)*c((.025-gap)/.020)
        # Avoid twisting around a fixture after passing the target plane.
        # Apply normal slowing on approach, then unwind this correction if
        # the hand is already far behind the nominal fingertip contact plane.
        face=c((gap+.027)/.021)
        early=arm*c((y.abs()-.057)/.031)*c((.108-gap)/.05)*c((approach-.012)/.058)
        align_first=torch.maximum(align_first,early)
        overshoot=overshoot*face
        # A deep approach with no depression and large tangential error
        # loads the palm instead of a fingertip. Fit a separate high-gain
        # retreat only in this region. Avoid a speed reduction on DP withdrawal.
        outer=c((y.abs()-.076)/.031)*c((.006-p)/.005)
        behind=c((-gap-.017)/.027)*c((gap+.102)/.025)
        approaching=c((projected+.002)/.008)
        high=torch.maximum(.25*high*face,outer*behind*approaching)
        amp=torch.stack([fast,sy,sz,free,overshoot,align_first,high],1)
        axes=torch.stack([normal,ey,ez,normal,normal,normal,normal],1)
        context=torch.stack([torch.ones_like(p),c((approach-.062)/.135),c((.058-gap)/.052),
                            height_err,side_err,torch.maximum(wrong,c(warn*2.5))],1)
    else:
        raise ValueError(t)
    blocks=amp[:,:,None]*context[:,None,:]
    features=blocks[:,:,:,None]*torch.cat([axes,torch.ones_like(amp[:,:,None])],-1)[:,:,None,:]
    return torch.cat([X,features.flatten(1)],1)


def amplitudes(Z):
    return Z[:,STATE_DIM:].reshape(-1,N_AXIS,N_MOD,8)[:,:,:,7]


def prior(t,X):
    if t=='close_drawer':
        return X.new_tensor([[0.,0.],[.42,.03],[1.18,0.],[-.09,0.],[-.96,0.],[-.66,0.],[.56,-1.96]])
    return X.new_tensor([[-.28,-.41],[-.74,0.],[-1.12,0.],[.18,0.],[-.58,-.25],[-.18,-.29],[-2.45,-2.65]])


def correction(t,X,heads,sigma):
    """Learn a signed within-phase displacement using the old cost heads.

    Risk modulates specific directions. On low-risk states, recover contact
    and prefer tangential progress over additional normal braking.
    """
    c=lambda a:a.clamp(0.,1.)
    r=score(X,heads,sigma)
    spread=(heads[:,1]-heads[:,0]).clamp(0.,1.)
    # Identical function in the single-head ablation, whose spread is zero.
    pressure=c(.84*r+.40*spread)
    zero=torch.zeros_like(r)
    if t=='close_drawer':
        danger=c((pressure-.42)/.48)
        drift=c((pressure-.025)/.30)
        late=c((pressure-.012)/.16)
        joint=torch.stack([-.13*danger,-.30*drift,-.60*late,-.24*drift,
                           -.30*drift,-.21*drift,-.23*late],1)
        speed=torch.stack([-.33*danger,-.19*drift,-.09*late,-.25*drift,zero,zero,-.18*late],1)
    else:
        hazard=c((pressure-.055)/.52)
        aim=c((pressure-.02)/.31)
        joint=torch.stack([-.20*hazard,-.26*aim,-.72*aim,-.34*aim,
                           -.26*hazard,-.18*hazard,-.28*hazard],1)
        speed=torch.stack([-.58*hazard,zero,zero,zero,-.14*hazard,-.33*aim,-.20*hazard],1)
    return torch.stack([joint,speed],2)
