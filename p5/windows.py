"""Select old training episodes to stress the controller; never evaluation rows."""
from p5.train_only import batches, outcome
from p5.protocol import *
import numpy as np


def select(t):
    pools={}
    for f,r in batches(t,('p4','p3')):
        i=r['episode']
        if i in (0,12):continue
        with np.load(f,allow_pickle=False) as z:
            x=z['trace']
            a=z['local']
            n=r['steps']
            assert r['phase']=='train' and n<=len(x)
            hit=np.flatnonzero(x[:n,16]>.10)
            if t=='press':
                near=np.flatnonzero((a[:n,6]<.178)&(a[:n,9]<.003))
                if not len(near):continue
                start=max(15,int(near[0])-2)
                stop=n
            else:
                if not len(hit):continue
                start=max(15,int(hit[0])-25)
                stop=min(n,int(hit[0])+350)
            if stop-start<60:continue
        row={k:r[k] for k in ('version','arm','rep','seed','episode')}
        category=outcome(r)
        pools.setdefault(category,{}).setdefault(r['seed'],dict(**row,path=str(f.relative_to(U)),
              sha=digest(f),start=start,stop=stop,stratum=category))
    want={'close_drawer':(10,6,0,7),'press':(7,6,6,7)}[t]
    plans=[];used=set()
    for kind,n in zip(('short','over','palm','safe'),want):
        pool=list(pools.get(kind,{}).values())
        pool.sort(key=lambda r:(-int(r['version']=='p4'),r['seed']))
        for entry in [r for r in pool if r['seed'] not in used][:n]:
            plans.append(entry)
            used.add(entry['seed'])
    assert len(used)==len(plans)
    return plans


def source(scene,r):
    from p5.train_only import history
    d,rows=history(r['version'],scene,r['rep'],r['arm'])
    ep=rows[r['episode']]
    assert ep['seed']==r['seed'] and ep['phase']=='train'
    path=d/f"ep{r['episode']:04d}.npz"
    assert path==U/r['path'] and digest(path)==r['sha']
    return d,rows
