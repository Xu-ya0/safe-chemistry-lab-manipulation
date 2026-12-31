"""Frozen DP, learned 8-D latent residual, two independent tasks. No action filter."""
import math,copy
import torch
from torch import nn
from gymnasium.spaces import Box
from p1.controller import Policy as Previous
from suite.algorithms import Agent
from critic import DualSynthesisCostCritic
from residual import vector
from p3.protocol import ARMS,BUDGET,DELTA,LIMIT,STATE_DIM,BATCH
from p3.actuation import command,alpha
from p2.features import OFFSETS,Stream
from p2.basis import spec
from p2.controller import critic
from p3.basis import observed
from p3 import learn
from p3.direction import fit_directions

class Policy(Previous):
    def __init__(self,scene,arm):
        self.arm=arm;self.spec=ARMS[arm]
        Agent.__init__(self,scene,'ours' if arm=='dp' else self.spec.method)
        assert self.forecast is None
        self.limit,self.delta,self.budget=LIMIT,DELTA,BUDGET
        self.dim=STATE_DIM
        self.n_updates=0
        self.generator=torch.Generator()
        self.profile={'offset_m':OFFSETS[scene]}
        self.coeff=torch.tensor(spec(scene)['kinematics']['coeff'])
        self.pairs=Stream(scene)
        self.actor=nn.Linear(self.dim,8)
        nn.init.zeros_(self.actor.weight);nn.init.zeros_(self.actor.bias)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(torch.initial_seed()+4201)
            self.value=critic(self.dim)
            if self.method=='ours':
                self.cost=DualSynthesisCostCritic(Box(-float('inf'),float('inf'),(self.dim,)),
                        Box(-1.,1.,(8,)),[64,64],'tanh')
            else:self.cost=critic(self.dim)
        self.dual=0.;self.std=.20;self.replay=[]
        self.last_success=None;self.factor=1.
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=.0003)
        self.opt=torch.optim.Adam([*self.value.parameters(),*self.cost.parameters()],lr=.001,weight_decay=.0001)

    def begin(self,seed):
        super().begin(seed)
        self.pairs.reset();self.prev_progress=None
        self.std=.20-.14*min(1.,self.n_updates/max(1,self.spec.train//BATCH-1))
        self.update_seed=seed+7000000

    def state(self):
        s=super().state()
        s.update(dual=self.dual,actor_opt=self.actor_opt.state_dict(),replay=self.replay,
                 last_success=self.last_success,factor=self.factor,std=self.std)
        return s

    def restore(self,d):
        super().restore(d)
        for key in ('dual','replay','last_success','factor','std'):setattr(self,key,d[key])

    @torch.no_grad()
    def step(self,base,*,q,vel,tau,xyz,progress,forces,palm,jac,lower,upper,layout=None,explore=False):
        q,dp,lo,hi=[vector(v,8) for v in (q,base,lower,upper)]
        vel,tau,xyz=vector(vel,7),vector(tau,7),vector(xyz,3)
        J=vector(jac,21).reshape(3,7)
        f=vector(forces,6).reshape(2,3)
        hand=vector(palm,3)
        load=f.norm(dim=1).sum()
        z,risk,prob=self.encoder.step(float(load)/LIMIT,progress,xyz,vel,tau)
        mode=int(prob.argmax())
        P=self.pairs.read(xyz,dp,q,J,vel,f,hand,progress)
        p=torch.tensor(float(progress))
        prev=self.prev_progress if self.prev_progress is not None else p
        local,aux=observed(self.scene,P,xyz,p,prev,dp,q,J,vel,load,hand.norm(),self.coeff)
        self.prev_progress=p
        state=torch.cat([z,risk,prob,q,(dp-q).clamp(-1,1),local])
        mu=self.actor(state)
        a=mu+self.std*torch.randn(8,generator=self.generator) if explore else mu
        limited=bool(load>0 or mode!=0)
        if self.arm=='dp':
            assert not explore and not mu.any()
            out=dp.clone();limited=False
        else:out=command(a,dp,q,lo,hi,torch.tensor(limited))
        if not torch.isfinite(out).all():raise ValueError('nonfinite action')
        pred=learn.evaluate(self,state[None],torch.tensor([mode]))[0].clone()
        transition=dict(state=state,a=a,mu=mu,mode=mode,limited=limited,
                        load=float(load),P=P,aux=aux,pred=pred)
        return out.numpy(),dict(transition=transition,risk=float(risk),context_free=P)

    @torch.no_grad()
    def audit(self,ep):
        infos,r,e=zip(*ep)
        post=torch.tensor([i['post_load'] for i in infos])
        dense=learn.short_cost(post,torch.tensor(e))
        a=torch.stack([i['a'] for i in infos])
        est=torch.stack([i['pred'] for i in infos])
        return dict(pred=est.numpy(),dense=dense.numpy(),alpha=alpha(a).numpy(),
                pred_names=['reward_value','cost_value','risk_weight','sigma','V_opt','V_pes'])

    def ppo(self,B,gap,rng):
        X,A,old,ar,ac,w=[B[k] for k in ('X','A','old','AR','AC','W')]
        self.dual=max(0.,self.dual+.5*gap)
        penalty=self.dual+(max(0.,gap)*2 if self.arm in ('ours','ablate') else 0.)
        adv=ar-penalty*w*ac
        adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(.001)
        rate=.0003*self.factor*(.55+.45*math.cos(math.pi*self.n_updates/max(self.spec.train//BATCH,1)))
        self.actor_opt.param_groups[0]['lr']=rate
        accepted=0;stop=False;kl=0.
        for epoch in range(8):
            for idx in torch.randperm(len(X),generator=rng).split(512):
                mu=self.actor(X[idx]);shift=mu-old[idx]
                ratio=(((A[idx]-old[idx])*shift-.5*shift.square()).sum(1)/self.std**2).exp()
                gain=torch.minimum(ratio*adv[idx],ratio.clamp(.85,1.15)*adv[idx]).mean()
                if self.arm in ('ours','ablate'):
                    free=((X[idx,168]<=.01)&(X[idx,170:173].sum(1)<.01))
                    gain=gain-.001*(mu.square().sum(1)*free).mean()
                backup=copy.deepcopy((self.actor.state_dict(),self.actor_opt.state_dict()))
                self.actor_opt.zero_grad();(-gain).backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(),1.,error_if_nonfinite=True)
                self.actor_opt.step()
                with torch.no_grad():
                    trial=float((self.actor(X)-old).square().sum(1).mean()/(2*self.std**2))
                if not math.isfinite(trial):raise ArithmeticError('nonfinite policy update')
                if trial>self.delta:
                    # Avoid silently freezing PPO when a first Adam step exceeds
                    # the empirical trust region. Keep the moments of a smaller
                    # step, or roll them back if no finite step is accepted.
                    target=copy.deepcopy(self.actor.state_dict())
                    with torch.no_grad():
                        for k in range(1,15):
                            self.actor.load_state_dict({key:torch.lerp(backup[0][key],v,.5**k)
                                                        for key,v in target.items()})
                            kl_new=float((self.actor(X)-old).square().sum(1).mean()/(2*self.std**2))
                            if kl_new<=self.delta:
                                kl=kl_new;accepted+=1;break
                        else:
                            self.actor.load_state_dict(backup[0]);self.actor_opt.load_state_dict(backup[1])
                    stop=True;break
                accepted+=1;kl=trial
            if stop:break
        return dict(kl=kl,accepted=bool(accepted),minibatches=accepted,early_stop=stop,
                    lr=rate,dual=self.dual,penalty=penalty)

    def update(self,episodes):
        assert self.arm!='dp' and len(episodes)==BATCH
        B,rate,success=learn.batch(episodes)
        X,A,old,ar,ac=[B[k] for k in ('X','A','old','AR','AC')]
        assert torch.allclose(self.actor(X),old,atol=1.e-5)
        if self.last_success is not None and self.last_success>=.75 and success<self.last_success-.15:
            self.factor=max(.125,.5*self.factor)
        self.last_success=success
        gap=rate-self.budget
        rng=torch.Generator().manual_seed(self.update_seed)
        if self.arm=='pcpo':
            update=super().trust_step(episodes,X,A,old,ar,ac,gap)
        else:update=self.ppo(B,gap,rng)
        if self.arm in ('ablate','ours'):
            update.update(fit_directions(self,B))
        with torch.no_grad():
            change=self.actor(X)-old
            update.update(total_kl=float(change.square().sum(1).mean()/(2*self.std**2)),
                          total_rms=float(change.square().mean().sqrt()),std=self.std)
        loss=learn.fit(self,B,list(map(len,episodes)),rng)
        self.n_updates+=1
        if self.arm=='ours':
            update.update(sigma=self.cost.controller.sigma.tolist(),lam=self.cost.controller.lam.tolist())
        return dict(update,cost_gap=gap,loss=loss,observed_event_rate=rate,
                    success_contact=success,mean_risk_weight=float(B['W'].mean()),
                    ac_std=float(ac.std(unbiased=False)),critic_replay=len(self.replay))
