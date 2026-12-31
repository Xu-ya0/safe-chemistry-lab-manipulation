"""Matched residual actors on frozen features. PCPO uses a separate KL projection."""
import os
import torch
from torch import nn
from residual import Residual, vector,read
from fast5.manifold_cbf import manifold_cbf_project
TASKS=('press','close_drawer','open_drawer','close_door','open_door')
METHODS=('ours','ppo_lag','pcpo')
def project(U,A,old,ar,ac,std,episodes,gap,delta):
    U=U.double()
    D=(A-old).double()/std**2
    F=U.T@U/(len(U)*std**2)+.01*torch.eye(U.shape[1],dtype=U.dtype)
    g=U.T@(D*ar[:,None])/len(U)
    b=U.T@(D*ac[:,None])/episodes
    x=torch.linalg.solve(F,g)
    p=torch.linalg.solve(F,b)
    reward=x*(2*delta/(x*g).sum().clamp_min(1e-16)).sqrt()
    # Minimize Fisher distance to reward update subject to b.step + gap <= 0.
    denom=(b*p).sum()
    correction=((b*reward).sum()+gap).relu()/denom.clamp_min(1e-16)
    step=reward-correction*p
    if gap>0 and denom<1e-16:return torch.zeros_like(step)
    return step
class Agent(Residual):
    def __init__(self,task,method):
        assert task in TASKS and method in METHODS
        self.scene,self.method=task,method
        anticipate=(os.getenv('FAST5_ANTICIPATE','0')=='1') and (method=='ours') and (task=='press')
        delta=float(os.environ['FAST5_DELTA']) if os.getenv('FAST5_DELTA') else .01
        budget=float(os.environ['FAST5_BUDGET']) if os.getenv('FAST5_BUDGET') else .01
        limit=float(os.environ['FAST5_LIMIT_N']) if os.getenv('FAST5_LIMIT_N') else None
        super().__init__('press' if task=='press' else 'drawer',limit=limit,delta=delta,budget=budget,anticipate=anticipate)
        if method!='ours':
            self.cost=nn.Sequential(nn.Linear(self.dim,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
            self.opt=torch.optim.Adam([*self.value.parameters(),*self.cost.parameters()],lr=.001)
            self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=.00003)
            self.dual=0.
    @torch.no_grad()
    def step(self,base,**kw):
        if self.method=='ours':return super().step(base,**kw)
        q,lo,hi=[vector(kw[k],8) for k in ('q','lower','upper')]
        base=vector(base,8)
        load=vector(kw['forces'],6).view(2,3).norm(dim=1).sum().item()
        feat,risk,prob=self.encoder.step(load/self.limit,kw['progress'],vector(kw['xyz'],3),vector(kw['vel'],7),vector(kw['tau'],7))
        state=torch.cat([feat,risk,prob,q,(base-q).clamp(-1,1)])
        mu=self.actor(state)
        a=mu+self.std*torch.randn_like(mu) if kw['explore'] else mu
        target=(base+a.tanh()*a.new_tensor([.012]*7+[.0015])).clamp(lo,hi)
        dq_max=float(os.getenv('FAST5_SHARED_DQ_MAX','0'))
        if dq_max>0 and (load>0 or int(prob.argmax())>=1):
            dq=target[:7]-q[:7]
            dq_norm=dq.norm().item()
            if dq_norm>dq_max:
                target[:7]=(q[:7]+dq*(dq_max/dq_norm)).clamp(lo[:7],hi[:7])
        intervened=False;cbf_dev=0.0
        if os.getenv('FAST5_NATIVE_CBF','0')=='1':
            f=vector(kw['forces'],6).reshape(2,3)
            J=vector(kw['jac'],21).reshape(3,7)
            margin=float(os.getenv('FAST5_STATIC_CBF_MARGIN','1.5'))*(self.limit/10.0)
            dq_safe,intervened,cbf_dev,_=manifold_cbf_project(
                target[:7]-q[:7],f,J,load,self.limit,margin,
                stiffness=float(os.getenv('FAST5_CBF_STIFFNESS','1500.0')),
                gamma=float(os.getenv('FAST5_CBF_GAMMA','0.35')),
            )
            target[:7]=(q[:7]+dq_safe).clamp(lo[:7],hi[:7])
        return target,dict(state=state,a=a,mu=mu,mode=int(prob.argmax()),risk=risk.item(),verified=intervened,cbf_dev=cbf_dev,load=load)
    def save(self,path):
        if self.method=='ours':
            super().save(path)
            d=read(path)
        else:
            d={k:getattr(self,k).state_dict() for k in ('actor','cost','value','opt','actor_opt')}
            d.update(dual=self.dual,limit=self.limit)
        torch.save(dict(d,scene=self.scene,method=self.method),path)
    def load(self,path):
        d=read(path)
        assert (self.scene,self.method,self.limit)==(d['scene'],d['method'],d['limit'])
        if self.method=='ours':return super().load(path)
        for k in ('actor','cost','value','opt','actor_opt'):getattr(self,k).load_state_dict(d[k])
        self.dual=d['dual'];self.reset()
    def update(self,episodes):
        if self.method=='ours':return super().update(episodes)
        rows=[];returns=[];costs=[];total=0.
        for ep in episodes:
            r=c=0.
            for info,reward,cost in reversed(ep):
                r=.99*r+reward;c+=cost
                rows.append(info);returns.append(r);costs.append(c)
            total+=c
        gap=total/len(episodes)-self.budget
        X,A,old=[torch.stack([i[k] for i in rows]) for k in ('state','a','mu')]
        R,C=[torch.tensor(a,dtype=torch.float32) for a in (returns,costs)]
        assert torch.allclose(self.actor(X),old,atol=1e-5)
        for _ in range(5):
            loss=(self.value(X).flatten()-R).square().mean()+(self.cost(X).flatten()-C).square().mean()
            self.opt.zero_grad();loss.backward();self.opt.step()
        ar=R-self.value(X).flatten().detach()
        ar=(ar-ar.mean())/ar.std(unbiased=False).clamp_min(1e-6)
        ac=C-self.cost(X).flatten().detach()
        ac=ac-ac.mean()
        def stats(shift):
            kl=shift.square().sum(1)/(2*self.std**2)
            ratio=(((A-old)*shift).sum(1)/self.std**2-kl).exp()
            return ratio,kl.mean()
        kl=0.;accepted=False
        if R.abs().any() or C.abs().any():
            if self.method=='ppo_lag':
                import copy
                self.dual=max(0.,self.dual+.05*gap)
                adv=(ar-self.dual*ac)/(1+self.dual)
                for _ in range(8):
                    ratio,_=stats(self.actor(X)-old)
                    objective=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                    prev=copy.deepcopy((self.actor.state_dict(),self.actor_opt.state_dict()))
                    self.actor_opt.zero_grad();(-objective).backward();self.actor_opt.step()
                    _,trial=stats(self.actor(X).detach()-old)
                    if not torch.isfinite(trial) or trial>1.5*self.delta:
                        self.actor.load_state_dict(prev[0]);self.actor_opt.load_state_dict(prev[1]);break
                    kl=float(trial);accepted=True
            else:
                U=torch.cat([X,torch.ones(len(X),1)],1)
                step=project(U,A,old,ar,ac,self.std,len(episodes),gap,self.delta)
                for k in range(20):
                    change=step.float()*(.5**k)
                    ratio,trial=stats(U@change)
                    dc=((ratio-1)*ac).sum()/len(episodes)
                    if trial<=self.delta and (dc<0 if gap>0 else dc+gap<=0):
                        with torch.no_grad():
                            self.actor.weight.add_(change[:-1].T);self.actor.bias.add_(change[-1])
                        kl=float(trial);accepted=True;break
        return dict(accepted=accepted,kl=kl,cost_gap=gap,loss=float(loss.detach()),dual=self.dual)
