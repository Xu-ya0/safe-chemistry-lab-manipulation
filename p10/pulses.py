"""P10-A. Finite action probes in P9's residual coordinates, never a safety filter."""
import math
import torch
from p1.analysis.common import LO,HI
from p3.actuation import command
from p9.post.recovery.servo import compensate

TESTS=('plus4','minus4','plus12','minus12')
def unit(a):
    norm=math.sqrt(sum(v*v for v in a))
    return [float(v/norm) for v in a]

def detect(t,step,aux,xyz,fp,hand,h,planned,passed=False):
    """Only present and past observations. Units m, s and N."""
    speed,obj,_,_,_,_,gap,load,_,p=map(float,aux)
    _,y,z=map(float,xyz)
    elapsed,inc20,inc60,inc120=map(float,h)
    if passed or elapsed<60:return None
    if t=='close_drawer':
        if p>.130:return None
        # The handle's lower lip resists the upward motion. First detach.
        if p>.018 and -.014<gap<.004 and z<-.021 and (gap<.001 or fp[2]<-.35):
            return 'edge',unit((-.50,0.,-1.)),.009
        if .068<p<.13 and -.004<gap<.046 and load<4. and obj<.035 and planned[0]<-.005:
            return 'follow',unit((1.,max(-.25,min(.25,-y*6)),max(-.33,min(.48,(-.005-z)*21)))),.012
        return None
    assert t=='press'
    if p<.003 and .111<gap<.225 and elapsed>=550 and inc60<.012 and speed<.05 and load<.25:
        return 'advance',unit((1.,max(-.65,min(.65,-y*9)),max(-.5,min(.5,-z*11)))),.018
    if -.065<gap<.024 and (abs(y)>.028 or abs(z)>.022):
        # Motion towards the button centre. Preserve forward contact unless
        # geometry and measured loads indicate a possible frame collision.
        tx=-.35 if gap<-.008 or hand>1.0 else -.08
        return 'align',unit((tx,-y/.040,-z/.028)),.014
    if hand>.6 or (fp[2]>1. and gap<.010):
        return 'relieve',unit((-.80,-y/.065,max(.40,-z/.025))),.011
    return None

def probe(mu,dp,q,J,limited,direction,scale,sign):
    # Opposite equal-size desired displacements about the unmodified target.
    # The decoded displacements need not be symmetric. Log the realised ones.
    base=command(mu,dp,q,LO,HI,limited)
    target=J@(base[:7]-q[:7])+mu.new_tensor(direction)*(scale*sign)
    speed=mu[7:8]
    alt=compensate(mu[None],dp[None],q[None],J[None],target[None],speed,(1.,1.,1.))[0]
    return torch.cat([alt[:7].clamp(-.999999,.999999).atanh(),speed])

class Pulse:
    def __init__(self,t,tag):
        self.task=t
        self.tag=tag
        self.start=-1
        self.passed=False
        self.kind='none'
        self.direction=[0.]*3
        self.scale=0.
        self.length=int(tag.lstrip('plusmin')) if tag in TESTS else 0
        self.sign=(1 if tag.startswith('plus') else -1) if self.length else 0
        self.rows=[]
    def step(self,mu,dp,q,J,lim,aux,xyz,f,hand,h):
        j=len(self.rows)
        planned=J@(dp[:7]-q[:7])
        self.passed |= self.task=='close_drawer' and float(aux[9])>.130
        if self.start<0:
            evt=detect(self.task,j,aux,xyz,f,hand,h,planned,self.passed)
            if evt is not None:
                self.kind,self.direction,self.scale=evt
                self.start=j
        a=mu
        on=self.start>=0 and j-self.start<self.length
        if on:a=probe(mu,dp,q,J,lim,self.direction,self.scale,self.sign)
        c0=command(mu,dp,q,LO,HI,lim)
        c1=command(a,dp,q,LO,HI,lim) if on else c0
        self.rows.append([*mu.tolist(),*a.tolist(),*c0.tolist(),*c1.tolist(),
                          *self.direction,self.scale,self.sign*int(on),self.start,
                          *J.flatten().tolist(),float(lim),*h.tolist()])
        return a
