"""Simulator-only finite action branches. Live observations match P9, no oracle data."""
from p10.pulses import Pulse,TESTS,unit,probe
from p1.analysis.common import LO,HI
from p3.actuation import command
from p9.post.recovery.servo import compensate
from p9.post.response.servo import coefficients
import torch

def clip(v,c):return max(-c,min(c,v))

def event(t,aux,xyz,f,hand,h,plan,passed):
    speed,obj,_,_,_,_,gap,load,_,p=map(float,aux)
    _,y,z=map(float,xyz)
    step,d20,d60,d120=map(float,h)
    if passed or step<60:return None
    if t=='close_drawer':
        # Follow a low-load withdrawal while there is still clearance.
        if .068<p<.130 and -.004<gap<.046 and load<4 and obj<.035 and plan[0]<-.005:
            return 'follow',unit((1.,clip(-y*6,.25),max(-.33,min(.48,(-.005-z)*21)))),.012
        if .018<p<.130 and -.014<gap<.004 and z<-.021 and (gap<.001 or f[2]<-.35):
            return 'edge',unit((-.50,0.,-1.)),.009
        if .08<p<.130 and -.004<gap<.038 and load<3 and step>=580 and d20<.003 and obj<.025:
            return 'stall',unit((1.,clip(-y*6,.25),clip((-.006-z)*19,.44))),.012
        return None
    # The first phase can change the plan while there is time to approach.
    if p<.003 and .111<gap<.225 and step>=550 and d60<.012 and speed<.05 and load<.25:
        return 'advance',unit((1.,clip(-y*9,.65),clip(-z*11,.5))),.018
    if -.065<gap<.024 and (abs(y)>.028 or abs(z)>.022):
        tx=-.35 if gap<-.008 or hand>1.0 else -.08
        return 'align',unit((tx,-y/.040,-z/.028)),.014
    if hand>.6 or (f[2]>1. and gap<.010):
        return 'relieve',unit((-.80,-y/.065,max(.40,-z/.025))),.011
    return None

def aim(t,mu,dp,q,J,lim,kind,xyz,b,h,vel,age):
    """A second candidate: constrained multi-frame goal in the original action box.
    This is a branch to measure, not an extra layer at deployment.
    """
    _,y,z=map(float,xyz)
    gap,load,p=map(float,b[[6,7,9]])
    planned=J@(dp[:7]-q[:7])
    c0=command(mu,dp,q,LO,HI,lim)
    base=J@(c0[:7]-q[:7])
    v=float(mu[7])
    if t=='close_drawer':
        if p>.130 or gap>.075:return mu
        if z<-.021 and gap<.003:
            # Let the lower edge clear: back out first, lift once space exists.
            if gap<.001:
                goal=(-.008,clip(-y*.12,.004),.0006)
            else:
                goal=(-.003,clip(-y*.16,.005),.010)
            w=(1.,.32,1.)
        else:
            goal=(.009 if load<3 else .002,clip(-.20*y,.006),clip(.45*(-.005-z),.008))
            w=(1.,.35,.65)
        v=min(v,-3.1)
        M=J
        desired=mu.new_tensor(goal)
    else:
        if gap>.095 and kind=='advance':
            if planned[0]<.004:v=min(v,-3.1)
            goal=(.023,clip(-.32*y,.014),clip(-.36*z,.013))
            w=(1.,.44,.64)
        else:
            if gap>.070 or p>.005 and abs(y)<.022 and abs(z)<.019:return mu
            if gap<-.008 or load>5:
                goal=(-.008,clip(-.40*y,.015),clip(-.50*z,.013))
            else:
                goal=(.005 if gap>.006 else .002,clip(-.42*y,.019),clip(-.50*z,.015))
            w=(.70,.80,1.)
            v=min(v,-2.3)
        a=coefficients()['joint'].to(J)
        M=J*a[None,:7]/4.
        desired=mu.new_tensor(goal)-(J@(vel*a[7:14])+a[14:])/4.
    speed=mu.new_tensor([v])
    sol=compensate(mu[None],dp[None],q[None],M[None],desired[None],speed,w)[0]
    out=torch.cat([sol[:7].atanh(),sol[7:]])
    # Accept only improvements to this local objective including the actual decoder.
    # This does not gate safety. It keeps a bounded fit from amplifying a worse target.
    options=torch.stack([mu,out])
    targets=command(options,dp.expand_as(options),q,LO,HI,lim)
    disp=(targets[:,:7]-q[:7])@M.T
    cost=(((disp-desired)*mu.new_tensor(w))**2).sum(1)
    return options[int(cost.argmin())]

class Action(Pulse):
    def __init__(self,t,tag,version):
        super().__init__(t,tag)
        assert version=='a1'
        assert tag in ('guide','repeat','aim')+TESTS
        if tag=='aim':
            self.sign=1
            self.length=36
    def step(self,mu,dp,q,J,lim,aux,xyz,f,hand,h,vel):
        j=len(self.rows)
        planned=J@(dp[:7]-q[:7])
        self.passed |= self.task=='close_drawer' and float(aux[9])>.130
        if self.start<0:
            e=event(self.task,aux,xyz,f,hand,h,planned,self.passed)
            if e is not None:
                self.kind,self.direction,self.scale=e
                self.start=j
        a=mu
        on=0<=self.start and j-self.start<self.length
        if on:
            if self.tag=='aim':
                a=aim(self.task,mu,dp,q,J,lim,self.kind,xyz,aux,h,vel,j-self.start)
            else:a=probe(mu,dp,q,J,lim,self.direction,self.scale,self.sign)
        c0=command(mu,dp,q,LO,HI,lim)
        c1=command(a,dp,q,LO,HI,lim) if on else c0
        self.rows.append([*mu.tolist(),*a.tolist(),*c0.tolist(),*c1.tolist(),
                          *self.direction,self.scale,self.sign*int(on),self.start,
                          *J.flatten().tolist(),float(lim),*h.tolist()])
        return a
