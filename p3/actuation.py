"""Common learned speed and arm outputs. There is no post-policy verifier."""
import torch
def alpha(a):
    z=a[...,7]
    return 1.+torch.where(z<0,.75,.15)*z.tanh()

def command(a,dp,q,lo,hi,limited):
    u=q[...,:7]+alpha(a)[...,None]*(dp[...,:7]-q[...,:7])+.025*a[...,:7].tanh()
    delta=u.clamp(lo[...,:7],hi[...,:7])-q[...,:7]
    fac=.06/delta.norm(dim=-1).clamp_min(.06)
    out=q[...,:7]+delta*torch.where(limited,fac,1.)[...,None]
    return torch.cat([out.clamp(lo[...,:7],hi[...,:7]),dp[...,7:8]],-1)
