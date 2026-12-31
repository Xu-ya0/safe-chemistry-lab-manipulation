"""Independent reconstruction of training inputs from saved traces only."""
import numpy as np
import torch
from p9.protocol import *
from p1.report import lines

from p8.servo.batch import reconstruct

def initial(rep,t,a):
    from p9.controller import Policy
    torch.manual_seed(seed_at(rep,24,0))
    p=Policy(t,a)
    p.begin(seed_at(rep,24,BATCH-1,t))
    return p
def bootstrap(rep,t,a):
    p=initial(rep,t,a)
    d=folder(rep,t,'prefix')
    rows=lines(d/'episodes.jsonl')
    eps=reconstruct(d,rows)
    u=p.update(eps)
    return rows,p,u
