"""Causal context in SI units. Never look at the episode's termination time."""
from collections import deque
import torch

LAGS=(20,60,120)
def position(t,b):
    return b[...,9] if t=='close_drawer' else -b[...,6]

class History:
    def __init__(self,t):
        self.scene=t
        self.past=deque(maxlen=max(LAGS))
        self.step=0
    def observe(self,b):
        x=float(position(self.scene,b))
        values=[self.step]+[x-self.past[-min(k,len(self.past))] if self.past else 0. for k in LAGS]
        self.step+=1
        self.past.append(x)
        return b.new_tensor(values)

def batch(t,b,lens):
    assert b.ndim==2 and b.size(1)==10 and len(b)==sum(lens)
    seq=[]
    for p in position(t,b).split(lens):
        j=torch.arange(len(p),device=b.device)
        seq.append(torch.stack([j.to(b)]+[p-p[(j-k).clamp_min(0)] for k in LAGS],1))
    return torch.cat(seq)
