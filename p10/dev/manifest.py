"""Read-only import of the 211 original P9 train-only windows."""
from pathlib import Path
import numpy as np,shutil
from p9.post.recovery.manifest import (U,DT,LIMIT,SCENES,read,dump,digest,atomic,source,state_hash,
                                     prefix,baseline,SHEET as OLD,frozen as previous)
from p10.pulses import Pulse,TESTS as EXTRA
OPTIONS=('recorded','repeat','reference','ref_repeat')+EXTRA
HERE=Path(__file__).resolve().parent
SHEET=HERE/'windows'

def original_match(t,r,path):
    f=OLD/t/path.name
    assert digest(f)==read(f.with_suffix('.json'))['branch_digest']
    with np.load(f) as z,np.load(path) as w:
        assert tuple(w['keys'])==OPTIONS and set(w['order'])==set(OPTIONS)
        for k in ('traces','poses','commands','states'):
            assert np.abs(z[k][:4]-w[k][:4]).max()<=1.e-5,(t,r['seed'],k)
        tr=w['traces']; pos=w['poses']; ctrl=w['control']
        assert len(set(w['kinds']))==1 and ctrl.shape==(6,tr.shape[1]-1,64)
        assert np.isfinite(ctrl).all()
        starts=ctrl[:,-1,37].astype(int)
        assert np.all(starts==starts[0])
        i=starts[0] if starts[0]>=0 else tr.shape[1]-1
        assert np.array_equal(tr[2:,:i],np.broadcast_to(tr[2,:i],tr[2:,:i].shape))
        assert np.array_equal(pos[2:,:i+1],np.broadcast_to(pos[2,:i+1],pos[2:,:i+1].shape))
        assert np.allclose(ctrl[:,:,24:31]-ctrl[0,:,24:31],tr[2:,:-1,21:28]-tr[2,:-1,21:28],atol=2.e-7,rtol=0)
        if starts[0]>=0:assert np.array_equal(ctrl[:,i,:8],np.broadcast_to(ctrl[0,i,:8],(6,8)))

def frozen(make=False):
    manifest=dict(previous=previous(),learning=False,visual_replanning=False,variants=list(OPTIONS),tasks={})
    files=[HERE/f for f in ('probe.py','manifest.py','run.sh','plan.md','../pulses.py')]
    for t in SCENES:
        d=SHEET/t
        if make:d.mkdir(exist_ok=True,parents=True)
        for x in (Path(t)/'windows.json',Path('actors.pt')):
            if make and not (SHEET/x).exists():shutil.copyfile(OLD/x,SHEET/x)
            assert digest(SHEET/x)==digest(OLD/x)
            files.append(SHEET/x)
        n=len(read(d/'windows.json'))
        assert n==(65 if t=='close_drawer' else 146)
        manifest['tasks'][t]=n
    manifest['files']={str(f.resolve().relative_to(U)):digest(f) for f in files}
    path=HERE/'frozen.json'
    if make and not path.exists():dump(path,manifest)
    assert read(path)==manifest
    return digest(path)
if __name__=='__main__':print(frozen(True))
