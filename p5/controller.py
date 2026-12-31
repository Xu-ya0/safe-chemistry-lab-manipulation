"""Our-V1 P5. Guidance and exposure are controlled across methods."""
import copy
import torch
from torch import nn
from p3.controller import Policy as Previous
from p3.actuation import command,alpha
from p3.basis import observed
from p3 import learn
from p4 import risk
from p5 import direction
from p5.features import lift,WIDTH
from p5.protocol import *
from residual import vector

from p5.optimizer import full_ppo

class Policy(Previous):
    ppo=full_ppo
    def __init__(self,scene,arm):
        assert arm in METHODS
        super().__init__(scene,arm)
        assert self.spec.train==ARMS[arm].train==24
        self.actor=nn.Linear(WIDTH,8)
        nn.init.zeros_(self.actor.weight);nn.init.zeros_(self.actor.bias)
        self.cost=risk.init(scene,arm=='ours')
        self.actor_opt=torch.optim.Adam(self.actor.parameters(),lr=.0003)
        self.opt=torch.optim.Adam([dict(params=self.value.parameters(),lr=.001),
            dict(params=self.cost.parameters(),lr=.0003)],weight_decay=.0001)

    @torch.no_grad()
    def step(self,base,*,q,vel,tau,xyz,progress,forces,palm,jac,lower,upper,layout=None,explore=False):
        q,dp,lo,hi=[vector(v,8) for v in (q,base,lower,upper)]
        vel,tau,xyz=vector(vel,7),vector(tau,7),vector(xyz,3)
        J=vector(jac,21).reshape(3,7)
        f=vector(forces,6).reshape(2,3)
        hand=vector(palm,3)
        load=f.norm(dim=1).sum()
        z,load_risk,prob=self.encoder.step(float(load)/LIMIT,progress,xyz,vel,tau)
        mode=int(prob.argmax())
        P=self.pairs.read(xyz,dp,q,J,vel,f,hand,progress)
        p=torch.tensor(float(progress))
        prev=self.prev_progress if self.prev_progress is not None else p
        local,aux=observed(self.scene,P,xyz,p,prev,dp,q,J,vel,load,hand.norm(),self.coeff)
        self.prev_progress=p
        state=torch.cat([z,load_risk,prob,q,(dp-q).clamp(-1,1),local])
        mu=self.actor(lift(self.scene,state,aux,J))
        a=mu+self.std*torch.randn(8,generator=self.generator) if explore else mu
        limited=bool(load>0 or mode!=0)
        out=command(a,dp,q,lo,hi,torch.tensor(limited))
        if not torch.isfinite(out).all():raise ValueError('nonfinite action')
        pred=risk.evaluate(self,state[None],torch.tensor([mode]))[0].clone()
        transition=dict(state=state,a=a,mu=mu,mode=mode,limited=limited,
                        load=float(load),P=P,aux=aux,pred=pred,J=J,dp=dp)
        return out.numpy(),dict(transition=transition,risk=float(load_risk),context_free=P)

    @torch.no_grad()
    def audit(self,ep):
        infos,r,e=zip(*ep)
        post=torch.tensor([i['post_load'] for i in infos])
        dense=learn.short_cost(post,torch.tensor(e))
        a=torch.stack([i['a'] for i in infos])
        est=torch.stack([i['pred'] for i in infos])
        return dict(pred=est.numpy(),dense=dense.numpy(),alpha=alpha(a).numpy(),
                pred_names=['reward_value','cost_value','risk_weight','sigma','peak_low','peak_high'])


    def prepare(self,episodes):
        assert len(episodes)==BATCH
        lens=list(map(len,episodes))
        tr=[x for ep in episodes for x,r,e in ep]
        X=torch.stack([x['state'] for x in tr])
        M=torch.tensor([x['mode'] for x in tr])
        costs,sigma,low,high=risk.predict(self.cost,X,M,self.arm=='ours')
        if not self.n_updates:
            # All rollout means and exploration seeds are identical on the
            # shared prefix. Re-score the frozen observations with each critic.
            pred=torch.stack([X.new_zeros(len(X)),costs,X.new_ones(len(X)),sigma,low,high],1)
            episodes=[[(dict(x,pred=p),r,e) for (x,r,e),p in zip(ep,u,strict=True)]
                     for ep,u in zip(episodes,pred.split(lens),strict=True)]
        B,rate,success=learn.batch(episodes)
        assert torch.allclose(B['heads'],torch.stack([low,high],1),rtol=1.e-5,atol=2.e-6)
        assert torch.allclose(B['risk'],costs,rtol=1.e-5,atol=2.e-6)
        Z=lift(self.scene,X,torch.stack([x['aux'] for x in tr]),torch.stack([x['J'] for x in tr]))
        B.update(Z=Z,Y=risk.labels(B['post'],lens),dp=torch.stack([x['dp'] for x in tr]),
                 limited=torch.tensor([bool(x['limited']) for x in tr]))
        return B,rate,success,lens

    def update(self,episodes):
        B,rate,success,lens=self.prepare(episodes)
        Z,A,old,ar,ac=[B[k] for k in ('Z','A','old','AR','AC')]
        assert torch.allclose(self.actor(Z),old,atol=1.e-5)
        initial=copy.deepcopy(self.actor.state_dict())
        if self.last_success is not None and self.last_success>=.75 and success<self.last_success-.15:
            self.factor=max(.125,.5*self.factor)
        self.last_success=success
        gap=rate-self.budget
        rng=torch.Generator().manual_seed(self.update_seed)
        if self.arm=='pcpo':
            update=self.trust_step(episodes,Z,A,old,ar,ac,gap)
            update.update(used_frames=len(Z),full_passes=1,frame_visits=len(Z),gradient_check=None)
        else:update=self.ppo(dict(B,X=Z),gap,rng)
        assert update['kl']<=DELTA+1.e-6
        assert update['used_frames']==len(Z) and update['full_passes']>0
        update.update(direction.fit(self,B,initial))
        rng=torch.Generator().manual_seed(self.update_seed+313)
        loss=risk.update_critics(self,B,lens,rng)
        self.n_updates+=1
        if self.arm=='ours':
            update.update(sigma=self.cost.controller.sigma.tolist(),lam=self.cost.controller.lam.tolist())
        return dict(update,cost_gap=gap,loss=loss,observed_event_rate=rate,
                    success_contact=success,mean_risk_weight=float(B['W'].mean()),
                    ac_std=float(ac.std(unbiased=False)),critic_replay=len(self.replay))
