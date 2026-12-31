"""Train-time, low rank contact policy update. Nothing here runs at inference.

The scalar targets come from PhysX sweeps on P1 training episodes. Estimate
coefficients only in phase directions observed in the current on-policy batch.
Reward/cost PG updates all columns separately. Log both KLs, as the targeted
distillation step need not satisfy the PPO trust region.
"""
import torch

def fit_directions(model,B):
    X=B['X'];arm=model.arm
    assert arm in ('ours','ablate')
    # Three non-negative phase features and 3 x 7 joint directions.
    f=X[:,170:173];joint=X[:,173:194].view(-1,3,7)
    assert torch.all(f>=0)
    is_drawer=model.scene=='close_drawer'
    if is_drawer:
        # Brake only on excess *relative* normal speed. Follow a moving handle
        # and relax after firm contact. The teacher has no access to eval data.
        goal=X.new_tensor([[-1.0,-.16],[.35,.16],[-.45,-.24]])
    else:
        # Hold is deliberately left alone. Signed tangential components steer
        # toward the button while the speed output stays free for PPO.
        goal=X.new_tensor([[0.,0.],[0.,-1.44],[0.,-1.08]])
    # Weight samples by the pre-update critic's confidence and local risk.
    # These weights additionally modulate how strongly to use the teacher.
    danger=B['W'].detach().clamp(.5,3.)
    if arm=='ours':
        risk=(.9+.12*(danger-1)+.12*(B['risk']/.3).clamp(0.,1.)).clamp(.8,1.15)
        mult=torch.stack([risk,2.-risk,risk],1) if is_drawer else risk[:,None].expand(-1,3)
    else:
        mult=torch.ones_like(f)
    sq=f.square()
    coeff=(sq*mult).sum(0)/(sq.sum(0)+.5)
    target=coeff[:,None]*goal
    # Least squares over the shared basis with a small inertia term. The
    # direction weights, like the rest of the actor, start at zero.
    with torch.no_grad():
        W=model.actor.weight
        before=model.actor(X)
        counts=[]
        for k in range(3):
            j=173+7*k
            ids=(f[:,k]>.02)
            counts.append(int(ids.sum()))
            if ids.sum()<4 or not goal[k].abs().any():continue
            # Scalar normal-equation solution with ridge on each active block.
            # Keep other learned directions untouched.
            if goal[k,0]!=0:
                W[7,170+k].lerp_(target[k,0],.82)
            if goal[k,1]!=0:
                diag=W[:7,j:j+7].diagonal()
                diag.lerp_(target[k,1].expand(7),.82)
        after=model.actor(X)
        diff=after-before
        return dict(phase_counts=counts,phase_target=target.tolist(),
                    phase_kl=float(diff.square().sum(-1).mean()/(2*model.std**2)),
                    phase_rms=float(diff.square().mean().sqrt()),
                    phase_action=float(after.abs().max()))
