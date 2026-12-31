"""Risk and recovery are distinct opportunities. No learned parameters.
Preliminary candidate definitions, applied to current and previous samples only.
"""
from p10.live.actions import clip,unit
from p6.geometry.signals import measures
from p10.response.bounded import solve,forecast
from p3.actuation import command
from p1.analysis.common import LO,HI
import torch

def query(t,mode,mu,dp,q,J,lim,b,xyz,f,hand,h,vel,passed):
    step,d20,d60,d120=map(float,h)
    _,y,z=map(float,xyz)
    speed,obj,_,_,_,_,gap,load,_,p=map(float,b)
    if step<60 or passed:return None
    assert mode in ('contact','arrival','recovery')
    if t=='close_drawer':
        if p>.130:return None
        if mode=='contact':
            if .030<p<.130 and -.012<gap<.002 and z<-.023:
                vz=float(J[2]@vel)
                if (gap<=-.00035 and z<-.025 and vz>.005) or f[2]<-.35:
                    return 'lip',unit((-.88,0.,-.44)),.009
        if mode=='arrival':
            if .007<p<.124 and .0002<gap<.005 and obj<.022 and load<.5 and speed>.046:
                return 'arrive',(-1.,0.,0.),.006
        if mode=='recovery':
            if .068<p<.130 and -.006<gap<.060 and load<4 and obj<.035 and step>=563:
                normal=float(J[0]@(dp[:7]-q[:7]))
                if (normal<-.005 and (d20<.009 or p>.108)) or (d60<.006 and step>=610):
                    return 'recover',unit((1.,clip(-y*4,.22),clip((-.006-z)*15,.40))),.010
        return None
    if mode=='recovery':
        if p<.003 and .111<gap<.225 and step>=695 and d60<.006 and speed<.05 and load<.25:
            return 'advance',unit((1.,clip(-y*6,.5),clip(-z*9,.45))),.017
    elif mode=='contact':
        if -.028<gap<.045 and load<8.:
            shape=measures(t,q[None],vel[None],xyz[None],b[9:10],b[1:2],dp[None])
            if -.005<shape['gap_shape'][0]<.014 and shape['tip_speed'][0]>.035 and (
                    abs(z)>.018 or shape['edge_best'][0]<.006 or speed>.235):
                return 'graze',unit((-.85,-y/.053,-z/.038)),.012
    else:
        if -.079<gap<.012 and (abs(y)>.050 or abs(z)>.027 or hand>.4):
            return 'slip',unit((-1.,clip(-y/.067,1.),clip(-z/.035,1.))),.013
    return None

def goal(t,kind,age,b,xyz,hand,h,vel,J,retreat,slow):
    """Desired local tool velocity, in m/s. Never stop the environment."""
    gap,load,p=map(float,b[[6,7,9]])
    step,d20,d60,d120=map(float,h)
    _,y,z=map(float,xyz)
    if t=='close_drawer':
        if p>.130 or gap>.078:return None
        side=clip(-y*.60,.030)
        lift=clip((-.005-z)*3.5,.080)
        if kind=='arrive':
            if gap>.012 or p>.127:return None
            if load>2. or b[1]>.032:return None
            # Keep the original contact reachable without a new burst of speed.
            vx=min(.048,max(.027,float(b[1])+.030)+min(.011,.8*max(0.,gap)))
            return ((vx,.55*side,.25*lift),(1.,.4,.55))
        if z<-.021 and gap<.004 and not retreat:
            if gap<.0015:
                return ((-.071,side,-.012 if z>-.031 else .001),(1.,.25,1.))
            return ((-.041,side,.044),(.93,.22,.85))
        if z<-.019 and gap<.002:
            return ((-.048,.5*side,.001),(1.,.27,1.))
        if z<-.016:
            return ((-.006 if gap<.006 else .019,side,lift),(.80,.31,1.))
        if load>5.5:return ((-.035,.25*side,.30*lift),(1.,.22,.65))
        vx=(.058 if gap>.005 else .040) if slow else (.089 if gap>.008 else .049)
        if load>2.3:vx=min(vx,.034)
        if p>.127:vx=min(vx,.028)
        return ((vx,side,lift),(.96,.24,.62))
    # Use the current estimated contact plane as a target. At the button,
    # control normal motion and tangent drift separately. A stale approach
    # after a successful press can add a second impulse or palm contact.
    yv=clip(-2.0*y,.12);zv=clip(-2.8*z,.105)
    if kind=='advance' and gap>.080:
        return ((.113 if slow else .156,clip(-1.20*y,.084),clip(-1.35*z,.066)),(1.,.33,.47))
    if gap>.085:return None
    if p>.005 and abs(y)<.026 and abs(z)<.019 and load<5. and hand<1.5:return None
    if gap<-.013 or load>5.8 or hand>2.5:
        return ((-.078,.86*yv,.83*zv),(1.,.60,.82))
    if abs(y)>.043 or abs(z)>.030:
        vx=-.040 if gap<.002 else .008
    else:
        vx=(.043 if gap>.005 else .026) if slow else (.076 if gap>.009 else .038)
    return ((vx,yv,zv),(.85,.64,.90))

def feedback(t,kind,age,b,xyz,hand,h,vel,J,mu,dp,q,lim,retreat,slow):
    request=goal(t,kind,age,b,xyz,hand,h,vel,J,retreat,slow)
    if request is None:return mu
    return solve(t,mu,dp,q,J,vel,lim,*request)
