"""Finite action candidate in P9's box, without changing the decoder.
The model ranks *free-motion* velocity commands, not contact outcomes.
"""
import torch
from functools import lru_cache
from p1.analysis.common import LO,HI
from p3.actuation import alpha,command
from p2.basis import spec
from p9.post.response.servo import coefficients

@lru_cache(maxsize=2)
def prior(task):
    return torch.tensor(spec(task)['kinematics']['coeff'])

def affine(task,J,vel):
    if task=='close_drawer':
        a=prior(task).to(J)
        return J*a[:,:1],(J@vel)*a[:,1]+a[:,2]
    v=coefficients()['joint'].to(J)
    return J*v[:7],J@(vel*v[7:14])+v[14:]

def forecast(task,J,vel,delta):
    M,drift=affine(task,J,vel)
    return delta@M.T+drift

@torch.no_grad()
def solve(task,mu,dp,q,J,vel,limited,goal,weight,reg=.06):
    """Try several admissible speeds, each with a box-constrained regularized solve.
    No attempt is allowed to change the gripper, joint bounds, or 60 mrad limit.
    Score the ACTUAL decoded commands, including the original.
    """
    M,b=affine(task,J,vel)
    desired=mu.new_tensor(goal)
    w=mu.new_tensor(weight)
    v=torch.cat([mu[7:8],mu.new_tensor([-3.5,-1.0,-.55,-.25,0.,1.35])])
    x=q[:7]
    D=dp[:7]-x
    gain=alpha(v[:,None].expand(-1,8))
    bias=gain[:,None]*D
    lo=((LO[:7].to(q)-x-bias)/.025).clamp(-.999,.999)
    hi=((HI[:7].to(q)-x-bias)/.025).clamp(-.999,.999)
    A=(.025*M)*w[:,None]
    rhs=(desired-b-bias@M.T)*w
    r0=mu[:7].tanh()
    nominal=command(mu,dp,q,LO.to(q),HI.to(q),limited)
    orig=nominal[:7]-x
    # The cost regularizes induced joint motion with a small additional
    # penalty for choices that produce unnecessary changes in tanh space.
    lam=reg*.025
    l2=lam**2+(.00045)**2
    H=A.T@A+l2*torch.eye(7,device=q.device,dtype=q.dtype)
    g=rhs@A+lam**2*(orig-bias)/.025+(.00045)**2*r0
    slope=torch.linalg.matrix_norm(H,ord='fro').clamp_min(1e-8)
    cur=r0.expand(len(v),-1).clamp(lo,hi)
    cand=[cur]
    raw=torch.linalg.solve(H,g.T).T
    cand.append(raw.clamp(lo,hi))
    # Projected active-set iterations, retaining all finite attempts after
    # the true decoder. The direction can reverse after a joint saturates.
    y=cur
    for j in range(24):
        nxt=(y-(y@H-g)/slope).clamp(lo,hi)
        y=nxt+(j/(j+3.))*(nxt-cur)
        cur=nxt
        if j in (1,5,11,23):cand.append(cur)
    raw=torch.stack(cand).clamp(-.999,.999)
    acts=torch.cat([raw.atanh(),v[None,:,None].expand(len(cand),-1,-1)],2).reshape(-1,8)
    acts=torch.cat([mu[None],acts],0)
    u=command(acts,dp.expand_as(acts),q,LO.to(q),HI.to(q),limited)
    dq=u[:,:7]-x
    predicted=dq@M.T+b
    cost=(((predicted-desired)*w)**2).sum(1)
    cost+=reg**2*((dq-orig)**2).sum(1)+(.00045)**2*((acts[:,:7].tanh()-r0)**2).sum(1)
    assert torch.isfinite(cost).all()
    return acts[int(cost.argmin())]

def objective(task,a,dp,q,J,vel,lim,goal,w,mu,reg=.06):
    """Diagnostic objective of the actual control, unrelated to electrical energy."""
    signals=torch.stack([a,mu])
    dq=command(signals,dp.expand_as(signals),q,LO.to(q),HI.to(q),lim)[:,:7]-q[:7]
    y=forecast(task,J,vel,dq)
    d=(y-mu.new_tensor(goal))*mu.new_tensor(w)
    return d.square().sum(1)+reg**2*(dq-dq[-1]).square().sum(1)+.00045**2*(signals[:,:7].tanh()-mu[:7].tanh()).square().sum(1)
