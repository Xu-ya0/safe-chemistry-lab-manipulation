"""One CPU controller per robot. All lengths in metres, forces in N, arm angles in rad."""
from pathlib import Path
import os,sys,torch,math
from torch import nn
from torch.nn import functional as F
from gymnasium.spaces import Box
ROOT=Path(__file__).resolve().parent
ENC=ROOT/'vendor/encoder_v1'
sys.path[:0]=[str(ROOT),str(ENC),str(ROOT/'vendor/src'),str(ROOT/'vendor/v6_src')]
from predictive.forecast import Forecast,LIMITS
from network import Model,HZ,LIMIT
from critic import DualSynthesisCostCritic,compute_synthesis_critic_loss,qp_step
from fyp_v6.manifold import Contact,verify_candidates,ManifoldServo,smooth_gate,unit
from fast5.manifold_cbf import manifold_cbf_project
def read(p):
    return torch.load(p,map_location='cpu',weights_only=True)
def vector(x,n):
    a=torch.as_tensor(x,dtype=torch.float32).reshape(n)
    if not torch.isfinite(a).all(): raise ValueError('invalid observation')
    return a

class Stream:
    def __init__(self,task):
        self.task=task
        self.cfg=read(ROOT/'diagnostics'/f'profile_{task}.pt')
        self.nets=[]
        for seed in (42,73,109):
            d=read(ENC/'loto/models'/f'without_{task}_{seed}.pt')
            assert task not in d['sources']
            net=Model(d['state']['norm']);net.load_state_dict(d['state'])
            self.nets.append(net.eval().requires_grad_(False))
        self.reset()
    def reset(self):
        self.states=[None]*3
        self.prev=None
    @torch.no_grad()
    def advance(self,x):
        z=[]
        for i,net in enumerate(self.nets):
            e=net.encoder
            parts=net.scale(x,0).split([4,23,11])
            h=F.silu(e.combine(torch.cat([a(b) for a,b in zip(e.towers,parts)]))).view(1,1,-1)
            hist,state=self.states[i] or (torch.zeros(1,2,64),None)
            frames=torch.cat([hist,h],1)
            v=e.temporal(frames.transpose(1,2)).transpose(1,2)
            g,state=e.gru(h+F.silu(v),state)
            self.states[i]=(frames[:,1:],state)
            z.append(e.readout(g+h).flatten())
        mu,sd,w,b=self.cfg['risk']
        feat=((torch.cat(z+[x[:27].asinh()])-mu)/sd).clamp(-8,8)
        m,s,w,b=self.cfg['selected_head']
        risk=((((torch.cat(z+[x[:27].asinh()])[:len(m)]-m)/s).clamp(-8,8))@w+b).sigmoid()
        mode=F.linear(feat,**self.cfg['mode']).softmax(-1)
        return feat,risk,mode
    def step(self,f,progress,xyz,vel,tau):
        progress=float(progress)
        prev=self.prev or (f,progress,xyz,torch.zeros(3))
        hz=HZ[self.task]
        v=(xyz-prev[2])*hz
        x=torch.cat([torch.tensor([f,f-prev[0],10*progress,hz*(progress-prev[1])]),xyz,v,v-prev[3],vel,tau,torch.zeros(11)])
        self.prev=(f,progress,xyz.clone(),v)
        return self.advance(x.float())

class Residual:
    def __init__(self,task,limit=None,energy=.1,delta=.01,budget=.01,anticipate=None):
        self.task=task
        self.limit=float(LIMIT[task] if limit is None else limit)
        assert self.limit>0 and energy>=0 and delta>0
        self.energy,self.delta,self.budget=energy,delta,budget
        if anticipate is None: anticipate=False
        if anticipate and (task not in LIMITS or abs(self.limit-LIMITS[task])>1e-5):
            raise ValueError("forecast needs a matching calibrated profile")
        self.forecast=Forecast(task) if anticipate else None
        self.encoder=Stream(task)
        self.dim=123+1+4+8+8
        self.actor=nn.Linear(self.dim,8)
        nn.init.zeros_(self.actor.weight);nn.init.zeros_(self.actor.bias)
        self.value=nn.Sequential(nn.Linear(self.dim,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
        self.cost=DualSynthesisCostCritic(Box(-float('inf'),float('inf'),(self.dim,)),Box(-1.,1.,(8,)),[64,64],'tanh')
        self.opt=torch.optim.Adam([*self.cost.parameters(),*self.value.parameters()],lr=.001)
        self.std=.18
        self.reset()
    def reset(self):
        self.encoder.reset()
        if self.forecast:self.forecast.reset()
        self.last=0.
        self.servo=None
    @torch.no_grad()
    def step(self,base,*,q,vel,tau,xyz,progress,forces,jac,lower,upper,explore=False):
        q,base,lo,hi=[vector(a,8) for a in (q,base,lower,upper)]
        vel,tau,xyz=vector(vel,7),vector(tau,7),vector(xyz,3)
        f=vector(forces,6).reshape(2,3)
        J=vector(jac,21).reshape(3,7)
        if not (lo<hi).all() or not math.isfinite(progress): raise ValueError('invalid bounds or progress')
        load=f.norm(dim=1).sum().item()
        feat,risk,prob=self.encoder.step(load/self.limit,progress,xyz,vel,tau)
        state=torch.cat([feat,risk,prob,q,(base-q).clamp(-1,1)])
        mode=prob.argmax().view(1)
        heads=self.cost.forward_dual(state[None])
        ctrl=self.cost.controller
        cost=ctrl.synthesize(*heads,mode)
        mu=self.actor(state)
        a=mu+self.std*torch.randn_like(mu) if explore else mu
        scale=a.new_tensor([.012]*7+[.0015])
        # Bound the residual using a per-joint torque-displacement proxy (not electrical energy).
        corr=scale*a.tanh()
        corr[:7]/=1+self.energy*tau.abs()
        target=(base+corr).clamp(lo,hi)
        dq=target[:7]-q[:7]
        dq_max=float(os.getenv('FAST5_SHARED_DQ_MAX',os.getenv('FAST5_DQ_MAX','0')))
        if dq_max>0 and (load>0 or mode.item()>=1):
            dq_norm=dq.norm().item()
            if dq_norm>dq_max:
                dq=dq*(dq_max/dq_norm)
                target[:7]=(q[:7]+dq).clamp(lo[:7],hi[:7])
                dq=target[:7]-q[:7]
        alpha,peak,ttc,alert=1.,0.,0.,False
        if self.forecast:
            alpha,peak,ttc,alert=self.forecast.step(xyz.numpy(),load)
            # Never scale retreat or purely tangential commands. Keep full grip opening.
            if (J@dq)[0]<=0 or not ((q>=lo)&(q<=hi)).all():alpha=1.
            if alpha<1:
                dq=dq*alpha
                target[:7]=q[:7]+dq
        if os.getenv('FAST5_NATIVE_CBF','0')=='1':
            margin=(0.4+2.2*float(ctrl.sigma[mode].item())+0.8*float(torch.tanh(cost.relu()/0.25).item()))*(self.limit/10.0)
            dq_safe,intervened,cbf_dev,h_cbf=manifold_cbf_project(
                dq,f,J,load,self.limit,margin,
                stiffness=float(os.getenv('FAST5_CBF_STIFFNESS','1500.0')),
                gamma=float(os.getenv('FAST5_CBF_GAMMA','0.35')),
            )
            target[:7]=(q[:7]+dq_safe).clamp(lo[:7],hi[:7])
            if not torch.isfinite(target).all():raise ValueError('invalid output')
            return target,dict(predicted_peak=peak,ttc=ttc,alpha=alpha,precontact=alert,state=state,a=a,mu=mu,mode=mode.item(),risk=risk.item(),alarm=risk.item()>self.encoder.cfg['threshold'],load=load,barrier=float(self.limit-margin),verified=intervened,cbf_dev=cbf_dev,cbf_h=h_cbf)
        disp=J@dq
        normal=-f.sum(0)
        if normal.norm()<.05*load: normal=-f[f.norm(dim=1).argmax()]
        normal=unit(normal[None])
        L=load*10/self.limit
        trend=torch.tensor([L-self.last]).clamp(-4,4)
        self.last=L
        load10=torch.tensor([L])
        activation=smooth_gate(load10,2.,4.)
        barrier=10-.32-.24*ctrl.sigma[mode]-.13*(mode>=2)-.16*(cost.relu()/.35).tanh()-.35*risk
        # Disable peg-specific lateral escape outside the insertion chart.
        m=mode if self.task=='forge' else torch.where(mode==2,3,mode)
        c=Contact(normal,load10,trend,m,activation)
        decision=verify_candidates(disp[None],c,barrier)
        force=normal*load10[:,None]*torch.tensor([1.,-1.,-1.])
        if self.servo is None: self.servo=ManifoldServo(force,normal,barrier)
        self.servo.normal,self.servo.barrier=normal,barrier
        mat,_=self.servo.project(force,decision.displacement)
        wanted=(mat@decision.displacement[...,None]).reshape(3)
        if load>0 and not torch.equal(wanted,disp):
            dq=dq+torch.linalg.pinv(J,rtol=1e-4)@(wanted-disp)
            if dq.norm()>2*(target[:7]-q[:7]).norm()+.005: dq.zero_()
            target[:7]=(q[:7]+dq).clamp(lo[:7],hi[:7])
            if (normal@(J@(target[:7]-q[:7])-wanted)).item()>1e-5: target[:7]=q[:7].clamp(lo[:7],hi[:7])
        smooth_start=float(os.getenv('FAST5_SMOOTH_DAMP','0'))
        if smooth_start>0 and load>smooth_start*self.limit:
            ratio=load/self.limit
            damp=max(0.08,1.0-(ratio-smooth_start)/max(1e-6,1.0-smooth_start))
            dq_cur=target[:7]-q[:7]
            if (normal@(J@dq_cur)).item()>=-1e-4:
                target[:7]=(q[:7]+dq_cur*damp).clamp(lo[:7],hi[:7])
        if load>=self.limit and (normal@(J@(target[:7]-q[:7]))).item()>0:
            target[:7]=q[:7].clamp(lo[:7],hi[:7])
        if not torch.isfinite(target).all():raise ValueError('invalid output')
        return target,dict(predicted_peak=peak,ttc=ttc,alpha=alpha,precontact=alert,state=state,a=a,mu=mu,mode=mode.item(),risk=risk.item(),alarm=risk.item()>self.encoder.cfg['threshold'],load=load,barrier=barrier.item()*self.limit/10,verified=bool((target!=(base+corr).clamp(lo,hi)).any()))
    def save(self,path):
        torch.save(dict(task=self.task,limit=self.limit,energy=self.energy,delta=self.delta,budget=self.budget,
          actor=self.actor.state_dict(),value=self.value.state_dict(),cost=self.cost.state_dict(),
          sigma=self.cost.controller.sigma,lam=self.cost.controller.lam,opt=self.opt.state_dict()),path)
    def load(self,path):
        d=read(path)
        if any(getattr(self,k)!=d[k] for k in ('task','limit','energy','delta','budget')): raise ValueError('wrong profile')
        for k in ('actor','value','cost','opt'):getattr(self,k).load_state_dict(d[k])
        self.cost.controller.sigma=d['sigma'];self.cost.controller.lam=d['lam']
        self.reset()
    def update(self,episodes):
        """Full episodes of (step info, reward, post-action instantaneous cost)."""
        items=[];r=[];c=[];short=[];totals=[]
        for ep in episodes:
            if not ep:raise ValueError('empty episode')
            R=C=0.
            costs=[float(a[2]) for a in ep]
            if min(costs)<0:raise ValueError('negative cost')
            totals.append(sum(costs))
            for j in reversed(range(len(ep))):
                info,reward,loss=ep[j]
                R=float(reward)+.99*R;C=float(loss)+C
                items.append(info);r.append(R);c.append(C)
                short.append(sum(costs[j:j+HZ[self.task]//5]))
        X,A,old=[torch.stack([row[k] for row in items]) for k in ('state','a','mu')]
        mode=torch.tensor([i['mode'] for i in items])
        R,C,H=map(torch.tensor,(r,c,short))
        no_signal=not bool(R.abs().any() or C.abs().any())
        if not all(torch.isfinite(v).all() for v in (X,A,old,R,C,H)):raise ValueError('nonfinite batch')
        if not torch.allclose(self.actor(X),old,atol=1e-5):raise ValueError('off-policy rollout')
        ctrl=self.cost.controller
        for i in range(5):
            loss=F.mse_loss(self.value(X).flatten(),R)+compute_synthesis_critic_loss(self.cost,X,C,H,mode)
            self.opt.zero_grad();loss.backward();self.opt.step()
        with torch.no_grad():
            low,high=self.cost.forward_dual(X)
            ctrl.update_hyperparams(low,high,mode,C,H)
            if no_signal: return dict(accepted=False,kl=0.,cost_gap=-self.budget,loss=loss.item(),reason="no reward or cost signal")
            ar=R-self.value(X).flatten()
            ac=C-ctrl.synthesize(low,high,mode)
            ar=(ar-ar.mean())/ar.std(unbiased=False).clamp_min(1e-6)
            ac=ac-ac.mean()
            # Analytic Fisher for fixed-covariance linear Gaussian actor.
            U=torch.cat([X,torch.ones(len(X),1)],1).double()
            D=(A-old).double()/self.std**2
            fisher=U.T@U/(len(U)*self.std**2)+float(os.getenv('FAST5_FISHER_DAMP','0.01'))*torch.eye(U.size(1),dtype=U.dtype)
            g=U.T@(D*ar[:,None])/len(U)
            b=U.T@(D*ac[:,None])/len(episodes)
            x=torch.linalg.solve(fisher,g);p=torch.linalg.solve(fisher,b)
            gap=sum(totals)/len(totals)-self.budget
            step,_,_=qp_step(x,p,(x*g).sum().item(),(g*p).sum().item(),(b*p).sum().item(),gap,self.delta)
            for k in range(12):
                change=step*(.5**k)
                shift=U@change
                kl=shift.square().sum(1).mean()/(2*self.std**2)
                ratio=((D*shift).sum(1)-shift.square().sum(1)/(2*self.std**2)).exp()
                dc=((ratio-1)*ac).sum()/len(episodes)
                gain=((ratio-1)*ar).mean()
                if kl<=self.delta and ((gap>0 and dc<0) or (gap<=0 and dc+gap<=0 and gain>=0)):
                    self.actor.weight.add_(change[:-1].T.float())
                    self.actor.bias.add_(change[-1].float())
                    return dict(accepted=True,kl=kl.item(),cost_gap=gap,loss=loss.item())
            return dict(accepted=False,kl=0.,cost_gap=gap,loss=loss.item())
