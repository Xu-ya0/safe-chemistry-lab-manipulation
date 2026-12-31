"""Audit historical simulation branches. Require replication of the full nominal wave."""
import sys
from p9.probes.windows import *
from p9.probes.directions import terms,EXTRA
from p1.report import table,write
from p1.analysis.common import LO,HI
from p3.actuation import command
from p3.check_episode import duration
from p8.servo.features import lift
from p2.basis import spec

BRANCHES=tuple(s for s in OPTIONS if s not in ('repeat','ref_repeat'))

from p8.edge.readout import measure as drawer
from p8.face.readout import measure as button
from p2.features import OFFSETS
def measure(t,r,k,x,y):
    row=(drawer if t=='close_drawer' else button)(t,r,k,x,y)
    # The continued button movement is positive progress. Keep this sign
    # convention identical to the live p3.basis.observed function.
    gap=-x[1:,2]-OFFSETS[t]+(x[1:,1] if t=='press' else 0.)
    assert np.allclose(gap[:-1],x[1:-1,17],rtol=1.e-4,atol=1.e-6)
    row.update(min_gap_mm=float(1000.*gap.min()),inside=bool(np.any(gap<.111)),
               first_mm=float(x[0,1]*1000.),final_mm=float(x[-1,1]*1000.))
    if t=='close_drawer':
        ix=np.flatnonzero(x[:,1]>.130)
        row['arrive']=int(ix[0]) if len(ix) else None
    return row

def load(t,r,models):
    _,rows=source(t,r)
    j=r['start'];s=r['stop'];i=r['episode']
    assert 12<=j<s<=rows[i]['steps'] and rows[i]['phase']=='train'
    name=f"{r['arm']}_{r['seed']}"
    d=SHEET/t;f=d/(name+'.npz');a=read(d/(name+'.json'))
    assert a['strict'] and digest(f)==a['branch_digest'] and all(a[k]==v for k,v in r.items())
    with np.load(f,allow_pickle=False) as z:
        assert tuple(z['keys'])==OPTIONS and set(z['order'])==set(OPTIONS)
        P=z['poses'];x=z['traces'];c=z['commands'];init=z['states']
        assert np.array_equal(P[:,0],init) and np.max(abs(init-init[0]))<1.e-4
        for m,v in enumerate([0,2]):
            assert np.max(abs(x[v]-x[v+1]))<=1.e-5 and np.max(abs(P[v]-P[v+1]))<=1.e-5
        for ix,label in ((0,'tip'),(5,'palm')):
            assert np.max(abs(x[0,:,ix]-z[label]))<=.1
    with np.load(U/r['path'],allow_pickle=False) as z:
        X=torch.from_numpy(z['states'][j]);vec=z['trace'][j];v=torch.from_numpy(vec).float()
        J=v[108:].view(3,7);aux=torch.from_numpy(z['local'][j])
        assert state_hash(X.numpy())==r['state_sha']
        assert np.array_equal(c[0],vec[8:16]) and np.array_equal(c[0],c[1])
        assert np.max(abs(P[0,:-1,:8]-z['trace'][j:s,84:92]))<.0001
        m=models['incident' if r['stratum']=='incident' else 'standard']
        mu=m['weight']@lift(t,X,aux,J)+m['bias']
        if r['stratum']=='incident':
            rng=torch.Generator().manual_seed(r['seed']+200000)
            for _ in range(j+1):noise=torch.randn(8,generator=rng)
            mu+=.06*noise
        variation=terms(t,X,aux,J)
        for idx,k in enumerate(OPTIONS[2:],2):
            latent=mu+variation[k] if k in EXTRA else mu
            exp=command(latent,v[:8],v[84:92],LO,HI,v[80].bool())
            assert np.max(abs(c[idx]-exp.numpy()))<2.e-5,(name,k)
    return [measure(t,r,k,x[idx],P[idx]) for idx,k in enumerate(OPTIONS) if k in BRANCHES],a
