"""P2 shared visual-DP residual learner. No post-action verifier.

PPO-Lag (clipped Adam, adaptive dual) and PCPO (reward step, separate
Fisher projection) use the exact P1 implementation. All four learners
share the actor, features, physical command map, rewards and event cost.
"""
import torch
from torch import nn
from gymnasium.spaces import Box
from p1.controller import Policy as Previous
from suite.algorithms import Agent
from critic import DualSynthesisCostCritic
from residual import vector
from p1.actuation import command
from p1.qp import solve
from p2.protocol import ARMS,BUDGET,DELTA,LIMIT,HERE
from p2.features import OFFSETS
from p2.geometry import PairStream
from p2.basis import STATE_DIM,observed,spec
from p2.barrier import Local,restricted

def critic(d):
    return nn.Sequential(nn.Linear(d,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))

class Policy(Previous):
    def __init__(self,scene,arm,enabled=None):
        self.arm=arm;self.spec=ARMS[arm]
        # Reuse only the frozen P1 encoder and initialization path. No P1
        # residual or critic checkpoint is restored from a prior run.
        Agent.__init__(self,scene,'ours' if arm=='dp' else self.spec.method)
        assert self.forecast is None
        self.limit,self.delta,self.budget=LIMIT,DELTA,BUDGET
        self.dim=STATE_DIM
        self.n_updates=0
        self.generator=torch.Generator()
        self.profile={'offset_m':OFFSETS[scene]}
        self.coeff=torch.tensor(spec(scene)['kinematics']['coeff'])
        self.pairs=PairStream(scene)
        self.enabled=enabled
        if arm=='ours' and enabled is None:
            import json
            self.enabled=json.loads((HERE/'calibration'/scene/'directions.json').read_text())['enabled']
        # Full augmented input to value and cost trunks. Same reward critic
        # initialization and independent optimizer state in every arm.
        self.actor=nn.Linear(self.dim,8)
        nn.init.zeros_(self.actor.weight);nn.init.zeros_(self.actor.bias)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+4201)
            self.value=critic(self.dim)
            if self.method=='ours':
                self.cost=DualSynthesisCostCritic(Box(-float('inf'),float('inf'),(self.dim,)),
                        Box(-1.,1.,(8,)),[64,64],'tanh')
            else:
                self.cost=critic(self.dim)
                self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=.00003)
                self.dual=0.
        self.opt=torch.optim.Adam([*self.value.parameters(),*self.cost.parameters()],lr=.001)

    def begin(self,seed):
        super().begin(seed)
        self.pairs.reset()

    @torch.no_grad()
    def step(self,base,*,q,vel,tau,xyz,progress,forces,palm,jac,lower,upper,layout,explore=False):
        q,dp,lo,hi=[vector(v,8) for v in (q,base,lower,upper)]
        vel,tau,xyz=vector(vel,7),vector(tau,7),vector(xyz,3)
        J=vector(jac,21).reshape(3,7)
        f=vector(forces,6).reshape(2,3)
        hand=vector(palm,3)
        load=f.norm(dim=1).sum()
        z,risk,prob=self.encoder.step(float(load)/LIMIT,progress,xyz,vel,tau)
        mode=int(prob.argmax())
        first,P=self.pairs.read_both(xyz,dp,q,J,vel,f,hand,progress,layout)
        local,aux=observed(self.scene,P,xyz,torch.tensor(float(progress)),dp,q,J,vel,load,
                           hand.norm(),self.coeff)
        state=torch.cat([z,risk,prob,q,(dp-q).clamp(-1,1),local])
        mu=self.actor(state)
        a=mu+self.std*torch.randn(8,generator=self.generator) if explore else mu
        limited=bool(load>0 or mode!=0)
        if self.arm=='dp':
            assert not explore and not mu.any()
            out=dp.clone()
            limited=False
        else:out=command(a,dp,q,lo,hi,torch.tensor(limited))
        if not torch.isfinite(out).all():raise ValueError('nonfinite action')
        transition=dict(state=state,a=a,mu=mu,mode=mode,limited=limited,dp=dp,q=q,lo=lo,hi=hi,
                        J=J,load=float(load),xyz=xyz,vel=vel,P=P,aux=aux)
        return out.numpy(),dict(transition=transition,risk=float(risk),context_free=first)

    @torch.no_grad()
    def trust_step(self,eps,X,A,old,ar,ac,gap):
        if self.method=='pcpo':
            # Calls the separate reward maximization + metric projection.
            return super().trust_step(eps,X,A,old,ar,ac,gap)
        assert self.arm in ('ours','ablate')
        U=torch.cat([X,torch.ones(len(X),1)],1).double()
        D=(A-old).double()/self.std**2
        F=U.T@U/(len(U)*self.std**2)+.15*torch.eye(U.size(1),dtype=U.dtype)
        g=U.T@(D*ar[:,None])/len(U)
        b=U.T@(D*ac[:,None])/len(eps)
        ref,refinfo=solve(F,g,b,gap,self.delta,[],[],[])
        local=None
        if self.arm=='ours':
            local=Local(eps,self.scene,self.coeff,self.enabled)
            G,c,w=local.linearize()
            step,extra=restricted(F,g,b,gap,self.delta,G,c,w,local.axes)
            extra.update(active_risk=int((c>0).sum()),counts=local.counts,
                         directional_change=float((step-ref).norm()),events=len(c))
        else:step,extra=ref,refinfo
        extra.update(sigma=self.cost.controller.sigma.tolist())
        # Empirical importance-ratio surrogates, not values in [0,1].
        # The same acceptance tests apply to our optimizer and the ablation.
        def search(candidate,physics):
            for k in range(20):
                change=candidate*(.5**k)
                shift=U@change
                kl=shift.square().sum(1).mean()/(2*self.std**2)
                if not 0<kl<=self.delta:continue
                ratio=((D*shift).sum(1)-shift.square().sum(1)/(2*self.std**2)).exp()
                if not torch.isfinite(ratio).all():continue
                dc=((ratio-1)*ac).sum()/len(eps)
                gain=((ratio-1)*ar).mean()
                if (gap>0 and dc>=0) or (gap<=0 and dc+gap>0):continue
                improvement=0.
                if physics:
                    improvement=float(w@(c.relu()-local.residuals(change).relu()))
                    if improvement < -1.e-6:continue
                if gain<-.005 or (gap<=0 and gain+improvement<0):continue
                info=dict(accepted=True,kl=float(kl),backtracks=k,dc=float(dc),gain=float(gain),
                          hinge_gain=improvement,max_logit_shift=float(shift.norm(dim=-1).max()))
                return change,info
            return torch.zeros_like(candidate),dict(accepted=False,kl=0.,backtracks=20,hinge_gain=0.)
        actual,approval=search(step,local is not None)
        if local is not None:
            control,compare=search(ref,False)
            extra.update(ref_accepted=compare['accepted'],ref_kl=compare['kl'],
                         actual_directional_change=float((actual-control).norm()),
                         **local.diagnose(actual,control))
        if approval['accepted']:
            self.actor.weight.add_(actual[:-1].T.float())
            self.actor.bias.add_(actual[-1].float())
        return dict(approval,**extra)
