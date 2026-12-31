"""Small shifts inside the existing P5 Actor coordinates, with no new sensors."""
from pathlib import Path
import torch
from p5.protocol import U,SCENES,DT,LIMIT,atomic,dump,digest
from p5.features import N_AXIS,N_MOD,STATE_DIM,WIDTH
from p5.direction import embedded
HERE=Path(__file__).resolve().parent
SHEET=HERE/'actions'
NAMES=('guide','push','brake','align','together')
ALL=('recorded','repeat','guide','guide_repeat',*NAMES[1:])

def options(t):
    # Coefficients are in policy units, not endpoint millimetres.
    # These shifts are parameter changes, available to the learner without
    # any post-policy action transformation. All use the original actuator map.
    assert t in SCENES
    p=torch.zeros(N_AXIS,N_MOD,2)
    b=torch.zeros_like(p)
    a=torch.zeros_like(p)
    def col(j=0.,v=0.):
        return torch.tensor([float(j),float(v)])
    if t=='close_drawer':
        # P5 axes: brake, follow, catch, unload, z, y, suppress retreat.
        p[1,0]=col(.23,.09)
        p[2,0]=col(.49,0.)
        p[6,0]=col(.42,-.52)
        b[0,0]=col(-.20,-.30)
        b[1,0]=col(-.17,-.10)
        b[2,0]=col(-.27,0.)
        b[3,0]=col(-.20,-.23)
        a[4,0]=col(-.76)
        a[5,0]=col(-.42)
        both=a+.8*p
    else:
        # P5 axes: fast, y, z, slow in free space, miss, align first, unload.
        p[0,0]=col(.10,.12)
        p[3,0]=col(.14)
        p[4,0]=col(.13,.06)
        p[5,0]=col(.07,.09)
        b[0,0]=col(-.17,-.32)
        b[4,0]=col(-.15,-.08)
        b[5,0]=col(-.13,-.23)
        a[1,0]=col(-.80,0.)
        a[2,0]=col(-.80,0.)
        both=a+.8*b
    return torch.stack([torch.zeros_like(p),p,b,a,both])

@torch.no_grad()
def shared(t):
    """First P5 physics-only actor on shared training prefix, no PG or forecast."""
    from types import SimpleNamespace
    from p5.batch import reconstruct, initial
    from p5.protocol import folder
    from p5.direction import fit
    from p1.report import lines
    import copy
    d=folder(0,t,'prefix')
    rows=lines(d/'episodes.jsonl')
    assert all(r['phase']=='train' for r in rows)
    m=initial(0,t,'ppo_lag')
    B,*_=m.prepare(reconstruct(d,rows))
    start=copy.deepcopy(m.actor.state_dict())
    assert not start['weight'].any() and not start['bias'].any()
    info=fit(m,B,start)
    assert not info['risk_active'] and m.actor.weight.shape==(8,WIDTH)
    w=m.actor.weight
    variants={}
    for key,coeff in zip(NAMES,options(t),strict=True):
        v=w.clone()
        v[:,STATE_DIM:]+=embedded(coeff)
        variants[key]=dict(weight=v,bias=m.actor.bias.detach().clone())
    variants['guide_repeat']=variants['guide']
    return variants
