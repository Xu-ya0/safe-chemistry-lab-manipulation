"""Matched independent residual training. Execution is identical across algorithms."""
import json
import torch
from torch.nn import functional as F
from suite.algorithms import Agent, project
from residual import vector
from p1.protocol import ARMS, HERE, BUDGET, DELTA, LIMIT
from p1.direction import Barriers
from p1.actuation import command
from p1.qp import solve

def batch(episodes):
    rows=[];returns=[];costs=[];totals=[]
    for ep in episodes:
        r=c=0.
        for info,reward,cost in reversed(ep):
            r=float(reward)+.99*r;c+=cost
            rows.append(info);returns.append(r);costs.append(c)
        totals.append(c)
    assert all(c in (0,1) for c in totals)
    X,A,old=[torch.stack([i[k] for i in rows]) for k in ('state','a','mu')]
    mode=torch.tensor([i['mode'] for i in rows])
    return X,A,old,mode,torch.tensor(returns,dtype=X.dtype),torch.tensor(costs,dtype=X.dtype),sum(totals)/len(totals)

def cost_advantage(C,V):
    # Same shrinkage for all methods. Previous-batch estimates cannot turn a
    # zero-event batch into a spurious policy constraint. No changes to gap.
    if not C.any():return torch.zeros_like(C)
    b=V.clamp(0,1)
    cap=.5*C.std(unbiased=False)
    scale=(cap/b.std(unbiased=False).clamp_min(1e-7)).clamp(max=1)
    a=C-scale*b
    return a-a.mean()

class Policy(Agent):
    def __init__(self,scene,arm):
        self.arm=arm;self.spec=ARMS[arm]
        super().__init__(scene,arm)
        self.limit=LIMIT;self.budget=BUDGET;self.delta=DELTA
        self.generator=torch.Generator()
        self.n_updates=0
        self.profile=json.loads((HERE/'profiles.json').read_text())[scene]
        self.response=json.loads((HERE/'response.json').read_text())[scene]
        assert self.forecast is None
        assert self.response['2']['normal']['enabled']
        # Same 144D observation and zero-initialized actor as P0, with a shared
        # causal approach feature and the projected normal on seven joints.
        self.actor=torch.nn.Linear(self.dim+8,8)
        torch.nn.init.zeros_(self.actor.weight);torch.nn.init.zeros_(self.actor.bias)
        if arm!='ours':self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=3e-5)

    def begin(self,seed):
        self.reset();self.generator.manual_seed(seed+200000)
    def state(self):
        keys=['actor','value','cost','opt']+([] if self.method=='ours' else ['actor_opt'])
        d={k:getattr(self,k).state_dict() for k in keys}
        if self.method=='ours':d.update(sigma=self.cost.controller.sigma,lam=self.cost.controller.lam)
        else:d.update(dual=self.dual)
        return dict(d,scene=self.scene,arm=self.arm,n_updates=self.n_updates)
    def restore(self,d):
        assert (d['scene'],d['arm'])==(self.scene,self.arm)
        for k in ('actor','value','cost','opt','actor_opt'):
            if k in d:getattr(self,k).load_state_dict(d[k])
        if self.method=='ours':
            self.cost.controller.sigma=d['sigma'];self.cost.controller.lam=d['lam']
        else:self.dual=d['dual']
        self.n_updates=d['n_updates'];self.reset()

    @torch.no_grad()
    def step(self,base,*,q,vel,tau,xyz,progress,forces,jac,lower,upper,explore=False):
        q,dp,lo,hi=[vector(v,8) for v in (q,base,lower,upper)]
        vel,tau,xyz=vector(vel,7),vector(tau,7),vector(xyz,3)
        J=vector(jac,21).reshape(3,7)
        f=vector(forces,6).reshape(2,3)
        load=float(f.norm(dim=1).sum())
        z,risk,prob=self.encoder.step(load/LIMIT,progress,xyz,vel,tau)
        mode=int(prob.argmax())
        gap=-float(xyz[0])-self.profile['offset_m'];lateral=float(xyz[1:].norm())
        # Observations only. No gated correction, force projection or action override.
        near=torch.exp(-.5*((gap/.009)**2+(xyz[1:].norm()/.045)**2))
        direction=near*F.normalize(J[0],dim=0)
        state=torch.cat([z,risk,prob,q,(dp-q).clamp(-1,1),near.view(1),direction])
        mu=self.actor(state)
        a=mu+self.std*torch.randn(8,generator=self.generator) if explore else mu
        limited=bool(load>0 or mode!=0)
        out=command(a,dp,q,lo,hi,torch.tensor(limited))
        if not torch.isfinite(out).all():raise ValueError('nonfinite action')
        transition=dict(state=state,a=a,mu=mu,mode=mode,limited=limited,dp=dp,q=q,lo=lo,hi=hi,
                        J=J,load=load,gap=gap,lateral=lateral)
        return out.numpy(),dict(transition=transition,risk=float(risk))

    def fit_values(self,X,mode,R,C):
        # Keep the P0 value trunks. All estimators are frozen until the current
        # batch advantages have been computed, and fit for the NEXT batch only.
        z=X[:,:self.dim]
        ours=self.method=='ours'
        def values():
            if ours:
                a,b=self.cost.forward_dual(z)
                return self.cost.controller.synthesize(a,b,mode)
            return self.cost(z).flatten()
        with torch.no_grad():
            ar=R-self.value(z).flatten() if self.n_updates else R
            ar=(ar-ar.mean())/ar.std(unbiased=False).clamp_min(1e-6)
            ac=cost_advantage(C,values() if self.n_updates else torch.zeros_like(C))
        for _ in range(5):
            loss=F.mse_loss(self.value(z).flatten(),R)
            if ours:
                v1,v2=self.cost.forward_dual(z)
                sigma=self.cost.controller.sigma[mode]
                for v,tau in ((v1,.35+.15*sigma),(v2,.5+.4*sigma)):
                    u=C-v
                    loss=loss+(torch.where(u>=0,tau,1-tau)*u.square()).mean()
            else:loss=loss+F.mse_loss(values(),C)
            if not torch.isfinite(loss):raise ValueError('nonfinite value loss')
            self.opt.zero_grad();loss.backward();self.opt.step()
        if ours:
            with torch.no_grad():
                self.cost.controller.update_hyperparams(*self.cost.forward_dual(z),mode,C,C)
        return ar,ac,float(loss.detach())

    def update(self,episodes):
        X,A,old,mode,R,C,rate=batch(episodes)
        assert torch.allclose(self.actor(X),old,atol=1e-5)
        before=torch.cat([p.detach().flatten() for p in self.actor.parameters()])
        ar,ac,loss=self.fit_values(X,mode,R,C)
        gap=rate-self.budget
        diag=dict(cost_gap=gap,loss=loss,observed_event_rate=rate,ac_std=float(ac.std(unbiased=False)))
        if self.method=='ppo_lag':
            update=self.lagrangian(X,A,old,ar,ac,gap)
        else:
            update=self.trust_step(episodes,X,A,old,ar,ac,gap)
        after=torch.cat([p.detach().flatten() for p in self.actor.parameters()])
        self.n_updates+=1
        return dict(diag,**update,actor_change=float((after-before).norm()),actor_norm=float(after.norm()))

    def lagrangian(self,X,A,old,ar,ac,gap):
        import copy
        self.dual=max(0.,self.dual+.05*gap)
        adv=(ar-self.dual*ac)/(1+self.dual)
        def stats(shift):
            kl=shift.square().sum(1)/(2*self.std**2)
            ratio=(((A-old)*shift).sum(1)/self.std**2-kl).exp()
            return ratio,kl.mean()
        kl=0.;accepted=False
        for _ in range(8):
            ratio,_=stats(self.actor(X)-old)
            objective=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
            prev=copy.deepcopy((self.actor.state_dict(),self.actor_opt.state_dict()))
            self.actor_opt.zero_grad();(-objective).backward();self.actor_opt.step()
            _,trial=stats(self.actor(X).detach()-old)
            if not torch.isfinite(trial) or trial>1.5*self.delta:
                self.actor.load_state_dict(prev[0]);self.actor_opt.load_state_dict(prev[1]);break
            kl=float(trial);accepted=True
        return dict(accepted=accepted,kl=kl,dual=self.dual)

    @torch.no_grad()
    def trust_step(self,eps,X,A,old,ar,ac,gap):
        U=torch.cat([X,torch.ones(len(X),1)],1).double()
        D=(A-old).double()/self.std**2
        n=len(eps);extra={}
        ours=self.method=='ours'
        if ours:
            fisher=U.T@U/(len(U)*self.std**2)+.15*torch.eye(U.size(1),dtype=U.dtype)
            g=U.T@(D*ar[:,None])/len(U);b=U.T@(D*ac[:,None])/n
            local=Barriers(eps,self.response,X.shape[1])
            G,c,w=local.linearize()
            step,extra=solve(fisher,g,b,gap,self.delta,G,c,w)
            ref,_=solve(fisher,g,b,gap,self.delta,[],[],[])
            extra.update(active_risk=local.anchors,events=len(local.windows),skipped=local.skipped,
                         directional_change=float((ref-step).norm()),sigma=self.cost.controller.sigma.tolist())
        else:
            step=project(U,A,old,ar,ac,self.std,n,gap,self.delta)
        for k in range(20):
            change=step*(.5**k);shift=U@change
            kl=shift.square().sum(1).mean()/(2*self.std**2)
            if not (0<kl<=self.delta):continue
            ratio=((D*shift).sum(1)-shift.square().sum(1)/(2*self.std**2)).exp()
            if not torch.isfinite(ratio).all():continue
            dc=((ratio-1)*ac).sum()/n
            gain=((ratio-1)*ar).mean()
            if (gap>0 and dc>=0) or (gap<=0 and dc+gap>0):continue
            if ours:
                # Re-evaluate through nonlinear tanh + shared actuator map.
                local_gain=w@(c.relu()-local.residuals(change).relu())
                if gap<=0 and gain+local_gain<0:continue
                # On cost recovery avoid a large loss of task return. Backtrack
                # geometrically while keeping the global descent condition.
                if gap>0 and gain<-.005:continue
                extra.update(accepted_hinge_gain=float(local_gain),
                             accepted_directional_change=float((ref-step).norm()*.5**k))
            self.actor.weight.add_(change[:-1].T.float())
            self.actor.bias.add_(change[-1].float())
            return dict(accepted=True,kl=float(kl),backtracks=k,dc=float(dc),gain=float(gain),**extra)
        return dict(accepted=False,kl=0.,backtracks=20,**extra)
