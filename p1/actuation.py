"""One identical DP + residual action map for all three algorithms.
Only actuator limits and the pre-existing P0 common step radius. No safety filter.
"""
import torch

def command(mu, dp, q, lo, hi, limited):
    scale = mu.new_tensor([.012]*7+[.0015])
    target = torch.clamp(dp+scale*torch.tanh(mu),lo,hi)
    delta = target[...,:7]-q[...,:7]
    fac = (.06 / delta.norm(dim=-1).clamp_min(.06))
    fac = torch.where(limited,fac,torch.ones_like(fac))
    arm = torch.clamp(q[...,:7]+delta*fac.unsqueeze(-1),lo[...,:7],hi[...,:7])
    return torch.cat((arm,target[...,7:8]),dim=-1)
