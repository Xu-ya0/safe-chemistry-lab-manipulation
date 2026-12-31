"""Pre-sampling initialization and optional train-only validated common feature."""
from functools import lru_cache
import torch
from p5.features import lift as base,WIDTH as ORIGINAL
from p7.protocol import HERE,SCENES
from p1.report import read

@lru_cache(maxsize=2)
def selection(t):
    assert t in SCENES
    return read(HERE/'guide/selection.json')['selected'][t]

def width(t):
    return ORIGINAL+(8 if selection(t) else 0)

def lift(t,X,aux,J):
    f=base(t,X,aux,J)
    entry=selection(t)
    if entry is None:return f
    if entry['kind']=='boundary':
        from p6.boundary.directions import terms
        u=terms(t,X,aux,J)[entry['branch']]
    else:
        assert t=='press' and entry['kind']=='posture'
        from p5.repair.posture import changes
        u=changes(X,aux,J)[entry['branch']]
    return torch.cat([f,u],-1)

def start(scene):
    weights=torch.load(HERE/'guide'/(scene+'.pt'),map_location='cpu',weights_only=True)
    assert weights['weight'].shape==(8,ORIGINAL) and weights['weight'].abs().max()>0.
    if selection(scene):
        weights['weight']=torch.cat([weights['weight'],torch.eye(8)],1)
    assert weights['weight'].shape==(8,width(scene))
    return weights
