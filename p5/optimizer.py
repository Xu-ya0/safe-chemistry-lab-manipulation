"""Full-trajectory PPO. Each Adam step sees every frame before any KL test."""
import copy
import math
import torch
import torch.nn.functional as F


def full_ppo(self,B,gap,rng):
    del rng  # Full passes have no minibatch permutation.
    X,A,old,ar,ac,w=[B[k] for k in ('X','A','old','AR','AC','W')]
    assert len(X)==len(A)==len(old)==len(ar)==len(ac)==len(w)
    self.dual=max(0.,self.dual+.5*gap)
    extra=self.arm in ('ours','ablate')
    penalty=self.dual+(2*max(0.,gap) if extra else 0.)
    adv=ar-penalty*w*ac
    adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(.001)
    rate=.0003*self.factor*(.55+.45*math.cos(math.pi*self.n_updates/2))
    opt=self.actor_opt
    opt.param_groups[0]['lr']=rate
    free=((X[:,168]<=.01)&(X[:,170:173].sum(1)<.01))
    inv=1./self.std**2
    def surrogate(mu):
        shift=mu-old
        logp=(((A-old)*shift-.5*shift.square()).sum(1)*inv)
        ratio=logp.exp()
        out=torch.minimum(ratio*adv,ratio.clamp(.85,1.15)*adv).mean()
        if extra:
            out=out-.001*(mu.square().sum(1)*free).mean()
        return out
    kl=0.
    accepts=trials=passes=0
    restart=False
    grad_err=None
    stop='max_passes'
    for epoch in range(8):
        # The batch is at most 12 x 1000 frames. The full design matrix
        # fits in main memory, avoiding unequal weights for the last chunk.
        mu=self.actor(X)
        gain=surrogate(mu)
        opt.zero_grad(set_to_none=True)
        (-gain).backward()
        passes+=1
        if epoch==0:
            # The score gradient at the old Gaussian has a closed form.
            # Include the free-motion regularizer before comparing.
            assert torch.allclose(mu,old,atol=1e-5,rtol=1e-5)
            with torch.no_grad():
                step=mu-old
                ratio=(((A-old)*step-.5*step.square()).sum(1)*inv).exp()
                assert ((ratio>=.85)&(ratio<=1.15)).all()
                expected=(adv*ratio)[:,None]*(A-mu)*inv
                if extra:expected-=.002*mu*free[:,None]
                reference=-(expected.double().T@F.pad(X.double(),(0,1),value=1.0))/len(X)
                actual=torch.cat([self.actor.weight.grad,self.actor.bias.grad[:,None]],1).double()
                grad_err=float((actual-reference).norm()/reference.norm().clamp_min(1e-8))
                assert grad_err<1e-4,grad_err
                start=float(gain)
        before=copy.deepcopy((self.actor.state_dict(),opt.state_dict()))
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(),1.,error_if_nonfinite=True)
        accepted=False
        # After changing on-policy batches, stale Adam moments can turn the
        # very first step into a descent direction. Retry that same gradient
        # once with fresh moments, with the same KL and surrogate tests.
        for attempt in range(2 if epoch==0 and bool(opt.state) else 1):
            if attempt:
                self.actor.load_state_dict(before[0])
                opt.state.clear()
                restart=True
            opt.step()
            proposed=copy.deepcopy(self.actor.state_dict())
            with torch.no_grad():
                for k in range(16):
                    trials+=1
                    if k:
                        self.actor.load_state_dict({name:torch.lerp(before[0][name],v,2.**(-k))
                                                    for name,v in proposed.items()})
                    new_mu=self.actor(X)
                    trial=float((new_mu-old).square().sum(1).mean()*(inv/2))
                    if not math.isfinite(trial):raise ArithmeticError('KL')
                    if trial>self.delta:continue
                    target=float(surrogate(new_mu))
                    if not math.isfinite(target) or target<float(gain.detach())-1.e-9:
                        continue
                    accepts+=1
                    accepted=True
                    kl=trial
                    final=target
                    break
            if accepted:break
        if not accepted:
            self.actor.load_state_dict(before[0]);opt.load_state_dict(before[1])
            stop='rollback'
            break
        if k:
            stop='backtracked'
            break
    assert accepts>=1 and final>=start-1.e-7
    return dict(kl=kl,accepted=True,full_accepted=accepts,full_passes=passes,frame_visits=len(X)*passes,
                used_frames=len(X),gradient_check=grad_err,early_stop=stop!='max_passes',stop_reason=stop,
                surrogate_start=start,surrogate_end=final,line_trials=trials,
                lr=rate,dual=self.dual,penalty=penalty,moment_restart=restart)
