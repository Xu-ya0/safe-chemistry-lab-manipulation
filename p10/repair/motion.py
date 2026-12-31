"""Finite interventions for diagnosing failures on previously recorded starts."""
from p10.a2.actions import Action as Original,detect,clip
from p10.response.timing import feedback
from p10.response.bounded import solve
from p3.actuation import command
from p1.analysis.common import LO,HI
from p5.repair.geometry import forward
from p6.geometry.signals import measures
import torch

DURATION={'slip':126,'graze':126,'advance':300,'lip':224,'recover':232,'arrive':26}
STANDARD=('guide','repeat','sustain','return')
NEW=('longer','hold','orient','align')
LABELS=dict(guide='公共初值',repeat='原动作复跑',sustain='持续调速',longer='仅延时',hold='延时及卸载',
            orient='卸载加转腕',align='转腕加预对准')
LABELS['return']='分段恢复'

def contain(p,gap,load,hand,y,z,v):
    # Maintain pressure with a shallow displacement buffer. Lateral centering
    # continues through the hold. Actual movement is checked after decoding.
    normal=.036+clip(3.8*(.012-p),.044)-clip(.48*v,.023)
    if load>4.:normal=min(normal,.014)
    if hand>.7 or load>6. or gap<-.012:normal=min(normal,-.030)
    if p<.007 and hand<.7 and load<4. and gap>-.009:normal=max(normal,.045)
    return ((normal,clip(-3.4*y,.130),clip(-4.4*z,.135)),(1.,.78,.95),.037)

def align(t,q,vel,xyz,b,dp,hand):
    sig=measures(t,q[None],vel[None],xyz[None],b[9:10],b[1:2],dp[None])
    gap=float(sig['gap_lead'][0])
    y=float(xyz[1]);z=float(xyz[2])
    edge=max(abs(y)-.027,abs(z)-.021)
    vx=.036 if gap<.003 else min(.073,.033+2.8*gap)
    if edge>.002:vx=min(vx,.020+1.85*gap-1.9*edge)
    if float(b[7])>5.2 or hand>.6:vx=-.055
    return ((max(-.062,vx),clip(-3.6*y,.148),clip(-4.7*z,.159)),(1.,.80,.92),.040)

def turn(mu,dp,q,J,vel,lim,xyz,side):
    # The wrist can turn either way. Keep the direction fixed for the bout.
    # Candidate goals use only the current proposal and local kinematics.
    y,z=map(float,xyz[1:])
    forward_speed=.058 if abs(float(q[4]))<.7 else .089
    u=solve('press',mu,dp,q,J,vel,lim,
            (forward_speed,clip(-1.55*y,.085),clip(-1.65*z,.082)),(.69,.60,.77),.038)
    # Bias the fifth joint toward a turn. Preserve joint limits, the DP hand
    # target and the exact shared action-to-command map. Never override q.
    u=u.clone()
    dq=float(dp[4]-q[4])*side
    u[4]=side*3.5
    if dq>.045 and abs(float(q[4]))<1.05:
        u[7]=max(float(u[7]),-.50)
    elif dq<0:
        u[7]=min(float(u[7]),-2.5)
    u[6]=side*1.35
    return u

class Probe(Original):
    def __init__(self,t,tag,version):
        assert version=='diag1'
        self.alt=tag
        assert tag in STANDARD+NEW
        super().__init__(t,tag if tag in STANDARD else 'sustain','a2')
        self.side=0
        self.has_pressed=False
        self.near=False
        self.maximum=max(DURATION.values())

    def step(self,mu,dp,q,J,lim,aux,xyz,f,hand,h,vel):
        if self.alt in STANDARD:return super().step(mu,dp,q,J,lim,aux,xyz,f,hand,h,vel)
        j=len(self.rows)
        t=self.task
        self.passed |= t=='close_drawer' and float(aux[9])>.130
        if self.start<0:
            event=detect(t,mu,dp,q,J,lim,aux,xyz,f,hand,h,vel,self.passed)
            if event:
                self.kind,self.direction,self.scale=event
                self.start=j
                self.length=DURATION[self.kind]
        age=j-self.start
        on=self.start>=0 and age<self.length
        a=mu
        if on and not self.passed:
            load,p,gap=float(aux[7]),float(aux[9]),float(aux[6])
            if t=='close_drawer' and gap>.003:self.withdrawn=True
            self.has_pressed |= (t=='press' and p>.005)
            y,z=map(float,xyz[1:])
            if t=='press' and self.kind=='advance' and not self.side:
                tcp,R,_,_=forward(q)
                obj_y=float(tcp[1])-y
                initial=float(q[4])+.25*float(dp[4]-q[4])
                self.side=(1 if initial>0 else -1) if abs(initial)>.27 else (-1 if obj_y>0 else 1)
            self.near |= gap<.065 or abs(float(q[4]))>1.25 or float(q[7])<.020
            if t=='press' and self.alt!='longer' and self.has_pressed:
                a=solve(t,mu,dp,q,J,vel,lim,*contain(p,gap,load,hand,y,z,float(aux[1])))
            elif (t=='press' and self.kind=='advance' and not self.near
                  and self.alt in ('orient','align') and age<180):
                a=turn(mu,dp,q,J,vel,lim,xyz,self.side)
            elif t=='press' and self.alt=='align' and gap<.035:
                a=solve(t,mu,dp,q,J,vel,lim,*align(t,q,vel,xyz,aux,dp,hand))
            else:
                a=feedback(t,self.kind,age,aux,xyz,hand,h,vel,J,mu,dp,q,lim,self.withdrawn,False)
        c0=command(mu,dp,q,LO,HI,lim)
        c1=command(a,dp,q,LO,HI,lim) if on else c0
        self.rows.append([*mu.tolist(),*a.tolist(),*c0.tolist(),*c1.tolist(),
                          *self.direction,self.scale,self.sign*int(on),self.start,
                          *J.flatten().tolist(),float(lim),*h.tolist()])
        return a
