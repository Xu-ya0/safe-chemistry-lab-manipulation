"""Earlier shared fork and staged controls. No access to episode ID or labels."""
import torch
from p10.repair.motion import (Original,Probe as Late,contain,solve,clip,detect,forward,command,
                             LO,HI,measures,LABELS as LATE)
from p10.pulses import unit
from p10.response.timing import feedback

LABELS=dict(LATE,guard='近距减速与卸载',turn='提前转腕及近距调节',bias='只提前转腕',tangent='提前转腕及指尖调速',
            unload='原触发及卸载',brake='初触减速',center='初触减速和下沿调整',follow='按进度恢复')
LABELS['sustain']='原触发持续调速'
LABELS['guide']='公共初值'
LABELS['repeat']='原动作复跑'

def early(t,q,J,b,xyz,f,hand,h,dp,mu,vel,lim,passed):
    step,d20,d60,d120=map(float,h)
    v,obj,_,_,_,_,g,load,_,p=map(float,b)
    # Trigger earlier only from the current and past observations.
    if not passed and step>=100:
        if t=='press':
            if p<.003 and .115<g<.192 and step>=390 and d60<.015 and load<.10 and v<.055 and abs(float(q[4]))<.42:
                _,R,_,_=forward(q)
                if float(R[2,2])<-.85:return 'stall',unit((1.,0.,0.)),.014
            if p<.005 and -.012<g<.075 and float(q[7])<.034:
                return 'approach',unit((-1.,0.,0.)),.008
        elif p<.045 and .00005<g<.012 and load<.3 and v>.038:
            return 'front',unit((-1.,0.,0.)),.005
    return detect(t,mu,dp,q,J,lim,b,xyz,f,hand,h,vel,passed)

def pose_bias(sign,mu,q,dp,xyz,b,vel,J,lim):
    # Give more authority to proposals that initiate the turn in the selected
    # direction. Do not change the original speed range or the jaw.
    a=mu.clone()
    target=float(q[4])*sign
    effort=float(dp[4]-q[4])*sign
    toward=effort>.028
    a[7]=2.55 if toward else -3.75
    a[4]=3.65*sign
    a[6]=1.65*sign if sign>0 else -.63
    # Turn the arm about the current tool, keeping it off the fixture.
    y=float(xyz[1]);z=float(xyz[2]);gap=float(b[6])
    gy=clip(-y*.85,.073);gz=clip(-z*.8,.06)
    gx=clip((gap-.146)*.85,.049)
    u=solve('press',mu,dp,q,J,vel,lim,(gx,gy,gz),(.69,.80,.69),.05)
    # Account for the fifth-joint motion in the tangential adjustment.
    gain=lambda a:1+(.75 if a<0 else .15)*torch.tanh(a)
    x=q[:7]
    delta=gain(u[7])*(dp[:7]-x)+.025*torch.tanh(u[:7])
    g=gain(a[7]);bias=g*(dp[:7]-x)
    adjust=J[:,4]*(bias[4]+.025*a[4].tanh()-delta[4])
    du=J[:,:4].T@torch.linalg.solve(J[:,:4]@J[:,:4].T+.015*torch.eye(3).to(q),adjust)
    desired=delta.clone();desired[:4]-=du
    r=((desired-bias)/.025).clamp(-.994,.994)
    a[:4]=r[:4].atanh();a[5]=r[5].atanh()
    return a

def approach(mu,dp,q,J,lim,b,xyz,hand,h,vel,precise=False):
    y,z=map(float,xyz[1:])
    p=float(b[9]);gap=float(b[6]);load=float(b[7])
    s=measures('press',q[None],vel[None],xyz[None],b[9:10],b[1:2],dp[None])
    lead=float(s['gap_lead'][0])
    # A slow tangent target if there is no remaining room above the rim.
    far=lead>.017
    miss=max(abs(y)-.024,abs(z)-.016,0.)
    allow=clip(.029+2.3*max(lead-.003,0.),.125)
    if miss>.004:allow=min(allow,clip((lead-.65*miss)*3.1,.11))
    if p>.0002 or load>.25:allow=.033
    if load>5.2 or hand>.45 or gap<-.013:allow=-.051
    if precise:
        allow-=clip(.46*(float(s['tip_speed'][0])-allow),.060)
        wz=.74
        if miss>.008 and lead<.008 and p<.001:
            allow=min(allow,-.033)
            wz=.32
    else:wz=.91
    speed=.170 if far else (.085 if lead>.004 else .054)
    lateral=clip(-3.45*y,speed)
    vertical=clip(-4.65*z,speed)
    w=1.0 if far else (2.35 if precise else 1.30)
    return solve('press',mu,dp,q,J,vel,lim,(allow,lateral,vertical),(w,.72,wz),.034)

class Probe:
    def __init__(self,t,tag,version):
        assert version=='diag2' and tag in LABELS
        self.tag=tag
        self.task=t
        self.start=-1
        self.length=0
        self.maximum=680 if t=='press' else 590
        self.sign=int(tag not in ('guide','repeat'))
        self.kind='none';self.direction=[0.]*3;self.scale=0.
        self.rows=[]
        self.side=0;self.turn_begin=-1;self.turn_end=-1
        self.mode='none'
        self.passed=False
        self.pressed=False
        self.close=False
        self.legacy=Late(t,tag if tag in ('guide','repeat','sustain','return') else
                          'hold' if tag in ('unload','bias') else 'sustain','diag1')

    def press(self,j,mu,dp,q,J,lim,b,xyz,f,hand,h,vel,late):
        p,load,gap=map(float,b[[9,7,6]])
        self.pressed |= p>.005
        self.close |= gap<.075 and (float(q[7])<.034 or gap<.044)
        if self.tag in ('turn','bias','tangent') and not self.close:
            if self.turn_begin<0 and self.kind=='stall':
                tcp,R,_,_=forward(q)
                side=float(tcp[1])-float(xyz[1])
                self.side=-1 if side>.008 else 1
                self.turn_begin=j
            if self.turn_begin>=0 and self.turn_end<0:
                if (j-self.turn_begin>=305 or abs(float(q[4]))>1.47 or float(q[7])<.027 or gap<.083 or load>.15):
                    self.turn_end=j
                else:return pose_bias(self.side,mu,q,dp,xyz,b,vel,J,lim)
        if self.tag=='bias':return late
        if self.pressed:
            return solve('press',mu,dp,q,J,vel,lim,*contain(p,gap,load,hand,
                         float(xyz[1]),float(xyz[2]),float(b[1])))
        if self.close:
            return approach(mu,dp,q,J,lim,b,xyz,hand,h,vel,self.tag=='tangent')
        if gap<.10 and float(q[7])<.021:
            return approach(mu,dp,q,J,lim,b,xyz,hand,h,vel,self.tag=='tangent')
        return late

    def drawer(self,j,mu,dp,q,J,lim,b,xyz,f,hand,h,vel,late):
        p,load,gap=map(float,b[[9,7,6]])
        v,obj=map(float,b[:2]);y,z=map(float,xyz[1:])
        if self.passed:return mu
        # If there is enough clearance, keep the original plan.
        if gap>.074 or abs(y)>.081:return mu
        def go(x,u,w,wx=1.,wz=.7):
            return solve('close_drawer',mu,dp,q,J,vel,lim,(x,u,w),(wx,.39,wz),.045)
        if self.tag=='brake':
            if .000<gap<.014 and p<.050 and load<.22 and v-obj>.042:
                return go(clip(.040+max(0.,obj),.08),clip(-.39*y,.022),clip(-1.7*(.006+z),.022))
            return late
        if self.tag=='center' and self.mode=='none' and p<.04 and gap>.013:return mu
        if z<-.021 and gap<.0025 and self.mode!='free':self.mode='release'
        if self.mode=='release':
            if gap>.0038 or z>-.018:self.mode='free'
            else:return go(-.069,clip(-y*.55,.033),-.009 if z>-.032 else .0,1.,.98)
        if z<-.0165:
            if gap<.0018 and z<-.020:return go(-.041,-.45*y,.004,.88,1.)
            self.mode='free'
            return go(.013 if gap>.008 else -.005,clip(-.6*y,.035),clip(5.*(-.006-z),.089),.67,1.)
        self.mode='push'
        if obj>.058 and gap>.009 and p<.10:return mu
        top=clip(2.65*(-.007-z),.042)
        if gap>.012:vx=.083
        else:vx=.043 if p<.122 else .036
        if load>2.4:vx=.027
        if load>5.:vx=-.032
        if self.tag=='follow' and p>.048 and obj>.02 and gap>.002:
            vx=min(.075,obj+.023)
        if self.tag=='follow' and v<0 and gap>.005 and p>.046 and z>-.019:vx=.097
        return go(vx,clip(-.54*y,.023),top,1.,.58 if z<-.013 else .34)

    def step(self,mu,dp,q,J,lim,b,xyz,f,hand,h,vel):
        j=len(self.rows)
        self.passed |= self.task=='close_drawer' and float(b[9])>.130
        args=(mu,dp,q,J,lim,b,xyz,f,hand,h,vel)
        late=self.legacy.step(*args)
        if self.start<0:
            e=early(self.task,q,J,b,xyz,f,hand,h,dp,mu,vel,lim,self.passed)
            if e is not None:
                self.kind,self.direction,self.scale=e;self.start=j
                self.length=self.maximum
        on=self.start>=0 and j-self.start<self.length
        a=mu
        if on and self.sign and not self.passed:
            if self.tag in ('sustain','return','unload'):a=late
            elif self.task=='press':a=self.press(j,*args,late)
            else:a=self.drawer(j,*args,late)
        c0=command(mu,dp,q,LO,HI,lim)
        c1=command(a,dp,q,LO,HI,lim) if on else c0
        self.rows.append([*mu.tolist(),*a.tolist(),*c0.tolist(),*c1.tolist(),
            *self.direction,self.scale,self.sign*int(on),self.start,
            *J.flatten().tolist(),float(lim),*h.tolist()])
        return a
