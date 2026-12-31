"""Prior development data only. No evaluation path or episode accepted."""
import functools
import numpy as np
from p1.report import lines, read
from p5.protocol import U, METHODS, SCENES, digest

@functools.lru_cache(None)
def history(version,t,rep,a):
    assert version in ('p3','p4') and t in SCENES and a in METHODS
    d=U/version/'pilot'/f'seed{rep}'/t/a
    m=read(d/'complete.json')
    raw=d/'episodes.jsonl'
    assert digest(raw)==(m['sha256'] if version=='p3' else m['signatures']['episodes.jsonl'])
    assert m['ntrain']==24
    data=lines(raw)[:24]
    assert len(data)==24 and all(r['phase']=='train' and r['episode']==i for i,r in enumerate(data))
    return d,data

def batches(t,versions=('p3','p4')):
    for version in versions:
        for rep in ((0,2) if (version,t)==('p3','press') else (0,1)):
            for a in METHODS:
                d,rows=history(version,t,rep,a)
                for j,r in enumerate(rows):
                    if version=='p4' and a!='ours' and j<12:
                        continue
                    f=d/f'ep{j:04d}.npz'
                    yield f, dict(version=version,task=t,arm=a,rep=rep,**r)

def outcome(r):
    if not r['success']:return 'short'
    if r['exceed']:return 'over'
    if not r['safe'] or r['palm_over']:return 'palm'
    return 'safe'

def inspect():
    from collections import defaultdict
    for t in SCENES:
        vals=defaultdict(list)
        for file,r in batches(t):
            with np.load(file) as z:
                n=r['steps']
                x=z['trace'][:n];p=x[:,20];v=z['local'][:n]
                f=x[:,16]; h=np.linalg.norm(z['aux_forces'][x[:,83].astype(int),0],axis=1)
                gap=v[:,6]
                if t=='press':
                    ent=np.flatnonzero((h>.1)|(f>.1))
                    k=int(ent[0]) if len(ent) else int(np.argmin(gap))
                    for name,ind in [('100',np.flatnonzero(gap<.10)),('50',np.flatnonzero(gap<.05)),
                            ('30',np.flatnonzero(gap<.03)),('at',np.array([k]))]:
                        if len(ind):
                            j=int(ind[0])
                            vals[outcome(r),name].append(np.r_[gap[j],x[j,58:60],v[j,0],x[j,91],(k-j)*.001,
                                1.e-3*(x[j,108:129].reshape(3,7)@x[j,60:67])[0]]*1000)
                else:
                    for phase,mask in [('before',(p<.001)&(gap<.015)&(gap>0)),('push',(p>.02)&(p<.12)&(v[:,1]>.035)),('late',(p>.015)&(p<.13)&(abs(v[:,1])<.005))]:
                        if mask.sum()>1:
                            j=mask
                            vals[outcome(r),phase].append(np.median(np.c_[gap[j],x[j,58:60],v[j,0],p[j],v[j,1],f[j]],axis=0)*[1000]*1)
        print(t)
        for (o,m),rows in sorted(vals.items()):
            w=np.array(rows)
            print(o,m,len(w),np.percentile(w,50,axis=0).round(2),np.percentile(np.abs(w),90,axis=0).round(2))
if __name__=='__main__':inspect()
