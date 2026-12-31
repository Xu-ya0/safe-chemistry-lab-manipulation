"""One common A2 observer and action library, with no access to layout or outcome.
A2 probes the first visible contact, re-approach or persistent loss of progress.
"""
import torch
from p10.pulses import Pulse,probe,TESTS,unit
from p10.live.actions import aim,clip
from p10.response.timing import query,feedback
from p10.response.bounded import solve
from p1.analysis.common import LO,HI
from p3.actuation import command

EXTRA=('aim','regulate','sustain','return')
LABELS={'regulate':'短程调速','sustain':'持续调速','return':'分段恢复'}
LENGTHS={'arrive':(10,18,26),'lip':(28,72,224),'graze':(24,48,78),'slip':(30,64,84),
         'recover':(46,94,232),'advance':(70,130,212)}
VERSION='a2'
def detect(t,mu,dp,q,J,lim,b,xyz,f,hand,h,vel,passed):
    step,d20,d60,d120=map(float,h)
    _,y,z=map(float,xyz)
    speed,obj,_,_,_,_,gap,load,_,p=map(float,b)
    if passed or step<60:return None
    cur=(mu,dp,q,J,lim,b,xyz,f,hand,h,vel,passed)
    if t=='close_drawer':
        if p>.130:return None
        # Don't spend the only correction on a normal bump. Detect risk
        # at the lip, or after deceleration within the approach corridor.
        e=query(t,'contact',*cur)
        if e is not None:return e
        if .007<p<.065 and .0002<gap<.0046 and obj<.019 and load<.25 and speed>.052:
            return 'arrive',(-1.,0.,0.),.006
        # Delay generic forward recovery while the fingers are underneath.
        # Re-enter at late stagnation if no lip event has occurred.
        if z>-.0215 or step>650 or p>.115:
            return query(t,'recovery',*cur)
        return None
    assert t=='press'
    # Detect persistent low-load loss of reach *before* it is too late for
    # a normal button press plus a full 60-step hold. Never read done/timeout.
    e=query(t,'recovery',*cur)
    if e is not None:return e
    e=query(t,'contact',*cur)
    if e is not None:return e
    if gap<-.006 and (abs(y)>.048 or abs(z)>.024 or hand>.6):
        return 'slip',unit((-1.,clip(-y/.067,1.),clip(-z/.035,1.))),.013
    return None

class Action(Pulse):
    def __init__(self,t,tag,version):
        super().__init__(t,tag)
        assert version==VERSION and tag in ('guide','repeat')+TESTS+EXTRA
        if tag in EXTRA:self.sign=1
        self.maximum=max(v[EXTRA.index(tag)-1] for v in LENGTHS.values()) if tag in EXTRA[1:] else 36 if tag=='aim' else self.length
        self.withdrawn=False
        self.mode='approach'

    def combined(self,mu,dp,q,J,lim,b,xyz,f,hand,h,vel,age):
        _,y,z=map(float,xyz)
        p,gap,load=float(b[9]),float(b[6]),float(b[7])
        if self.passed:return mu
        def pursue(v,w,reg=.06):
            return solve(self.task,mu,dp,q,J,vel,lim,v,w,reg)
        if self.task=='close_drawer':
            if self.kind=='arrive':
                if load>1.1 or gap>.013 or p>.128:return mu
                return pursue((.028+clip(float(b[1]),.016),-.2*y,clip(-1.*z,.022)),(1.,.27,.34))
            if gap>.073 or abs(y)>.087:return mu
            if self.mode=='approach':
                self.mode='release' if z<-.021 and gap<.002 else 'align'
            if self.mode=='release' and (gap>.003 or z>-.019):self.mode='align'
            if self.mode=='align' and z>-.017:self.mode='push'
            if self.mode=='push' and z<-.024 and gap<.001:self.mode='release'
            if self.mode=='release':
                # Unload the lower lip without driving upward into it.
                return pursue((-.063,clip(-y*.50,.026),-.007 if z>-.031 else .000),(1.,.24,1.),.046)
            if self.mode=='align':
                return pursue((.024 if gap>.007 else -.006,clip(-.8*y,.037),clip(5.*(-.005-z),.096)),(.71,.29,1.),.048)
            # Keep pressing until the real threshold is passed. Conserve
            # the tangential motion budget for the approach, not the final mm.
            if load>5.2:return pursue((-.020,0.,.004),(1.,.30,.58))
            if p>=.130:return mu
            vx=.080 if gap>.004 else .039
            if load>2.2:vx=.022
            if p>.123:vx=.047 if gap>.003 else .027
            wz=.54 if z<-.019 else .23
            target=(vx,clip(-.42*y,.021),clip(2.2*(-.006-z),.046))
            return pursue(target,(1.,.16,wz),.034)
        # Pressing. The far controller must release the task back to DP if
        # approach is already fast. Near contact, reduce tangent errors and
        # control penetration before the palm or tips load the fixture.
        if gap>.080 and self.kind!='advance':return mu
        if self.mode=='done':return mu
        if p>.005 and abs(y)<.037 and abs(z)<.030 and gap>-.019 and hand<1. and load<5.5:
            self.mode='done'
            return mu
        if gap>.036:
            target_x=.142 if gap>.105 else .111
            vy=clip(-1.42*y,.10);vz=clip(-1.90*z,.082)
            if float(b[0])>.185 and abs(y)<.022 and abs(z)<.017:return mu
            return pursue((target_x,vy,vz),(1.,.47,.57),.040)
        if gap<-.017 or load>6.2 or hand>2.:
            return pursue((-.069,clip(-1.9*y,.108),clip(-2.6*z,.115)),(1.,.47,.73))
        if abs(y)>.039 or abs(z)>.027:
            return pursue((.032 if gap>.010 else -.008,clip(-2.2*y,.146),clip(-3.4*z,.120)),(.74,.81,.97))
        if p>.005:return mu
        return pursue((.064 if gap>.008 else .036,-1.21*y,-1.95*z),(.92,.60,.74))

    def step(self,mu,dp,q,J,lim,aux,xyz,f,hand,h,vel):
        j=len(self.rows)
        self.passed |= self.task=='close_drawer' and float(aux[9])>.130
        if self.start<0:
            e=detect(self.task,mu,dp,q,J,lim,aux,xyz,f,hand,h,vel,self.passed)
            if e is not None:
                self.kind,self.direction,self.scale=e
                self.start=j
                if self.tag in EXTRA:
                    self.length=36 if self.tag=='aim' else LENGTHS[self.kind][EXTRA.index(self.tag)-1]
        age=j-self.start
        on=self.start>=0 and age<self.length
        a=mu
        if on:
            if self.tag=='return':
                a=self.combined(mu,dp,q,J,lim,aux,xyz,f,hand,h,vel,age)
            elif self.tag in ('regulate','sustain'):
                if self.task=='close_drawer' and float(aux[6])>.003:self.withdrawn=True
                if not self.passed:
                    a=feedback(self.task,self.kind,age,aux,xyz,hand,h,vel,J,mu,dp,q,lim,self.withdrawn,self.tag=='regulate')
            elif self.tag=='aim':
                if not self.passed:a=aim(self.task,mu,dp,q,J,lim,self.kind,xyz,aux,h,vel,age)
            else:a=probe(mu,dp,q,J,lim,self.direction,self.scale,self.sign)
        c0=command(mu,dp,q,LO,HI,lim)
        c1=command(a,dp,q,LO,HI,lim) if on else c0
        self.rows.append([*mu.tolist(),*a.tolist(),*c0.tolist(),*c1.tolist(),
                          *self.direction,self.scale,self.sign*int(on),self.start,
                          *J.flatten().tolist(),float(lim),*h.tolist()])
        return a
