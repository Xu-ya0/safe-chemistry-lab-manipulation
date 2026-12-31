"""Traceable pre-contact examples from old training data. Labels never enter observations."""
import functools
import numpy as np
import torch
from p1.report import lines,read
from p2.objects import decode,pair_strength
from p3.history_score import rebuild
from p4.history import groups
from p4.risk import init,predict
from p4.features import score
from p5.protocol import SCENES, U, REPS, METHODS, BATCH, LIMIT, DT, digest, folder
from p5.train_only import batches
from p6.geometry.signals import measures,pack
from p6.geometry.assets import HERE

def raw_data(t):
    for d,n,start in groups(t,'fit'):
        meta=read(d/'complete.json')
        assert n==64==meta['ntrain'] and digest(d/'episodes.jsonl')==meta['sha256']
        for j,row in enumerate(lines(d/'episodes.jsonl')[:n]):
            assert row['seed']==start+j and row['episode']==j and row['phase']=='train'
            yield d/f'ep{j:04d}.npz',dict(row,version='p2',arm=d.name,rep=0)
    yield from batches(t)
    for i in REPS:
        for a in METHODS:
            d=folder(i,t,a)
            assert digest(d/'episodes.jsonl')==read(d/'complete.json')['signatures']['episodes.jsonl']
            for j,row in enumerate(lines(d/'episodes.jsonl')[:24]):
                if j<12 and a!='ours':continue
                assert row['phase']=='train' and row['episode']==j
                yield d/f'ep{j:04d}.npz',dict(row,version='p5',arm=a,rep=i)

def first(mask):
    ix=np.flatnonzero(mask)
    return int(ix[0]) if len(ix) else None

@functools.lru_cache(None)
def old(t):
    with torch.random.fork_rng(devices=[]):
        return init(t,True).eval().requires_grad_(False)

def layer(x,states,local,t,ii):
    inp=torch.as_tensor(x[ii],dtype=torch.float32)
    X=states[ii];a=local[ii]
    sig=measures(t,inp[:,84:92],inp[:,60:67],inp[:,57:60],inp[:,20],a[:,1],inp[:,:8])
    assert torch.allclose(sig['gap'],a[:,6],atol=1.e-5,rtol=1.e-5)
    warn=X[:,158:160].amax(1)
    channels=pack(t,sig,warn,X[:,123],X[:,146:150].sum(1),a[:,0])
    mode=inp[:,18].long()
    _,s,lo,hi=predict(old(t),X,mode,True)
    q=score(X,torch.stack([lo,hi],1),s)
    sig.update(pre_warn=warn,pre_fused=(.84*q+.40*(hi-lo)).clamp(0.,1.),pre_encoder=X[:,123],
               pre_tip=X[:,158],pre_palm=X[:,159],pre_speed=a[:,0],pre_mode=mode)
    return channels.numpy(),{k:v.numpy() for k,v in sig.items()}

@torch.no_grad()
def episode(t,path,row):
    n=row['steps']
    assert row['phase']=='train'
    with np.load(path,allow_pickle=False) as z:
        x=z['trace'];forces=z['forces'];phy=z['physical']
        if row['version']=='p2':
            X,_,local,_,_,_=rebuild(t,path)
        else:
            X=torch.tensor(z['states']).float();local=torch.tensor(z['local']).float()
        u=x[:n,83].astype(int)
        assert np.all(np.diff(u)==1)
        post=forces[u+1]
        palm=np.linalg.norm(z['aux_forces'][u+1,0],axis=1)
        assert np.isclose(post.max(),row['peak'])
        pair=pair_strength(decode(t,len(forces),z['pairs'],z['impulses']))
        assert np.allclose(x[:n,16],forces[u],atol=1.e-4)
    hit=first(post>.50);event=first(post>LIMIT)
    if hit is not None:hit+=1
    if event is not None:event+=1
    assert (event is not None)==bool(row['exceed'])
    anchor=.020 if t=='close_drawer' else .035
    g=local[:n,6].numpy()
    cross=first((g<=anchor)&(x[:n,16]<.1)&(x[:n,20]<.003)&(np.arange(n)<(hit if hit is not None else n)))
    stall=None;met=None;recontact=None
    if t=='close_drawer':
        target=pair[:,:2].max(-1)>.1
        touched=first(target);done=first(phy[:,6]>.13)
        travel=phy[:,6]
        axis=np.arange(len(travel));speed=np.diff(travel,prepend=travel[0])/DT
        m=(axis<(done if done is not None else len(axis)))&(axis>(touched if touched is not None else len(axis)))
        m&=(travel>=.008)&(travel<=.13)&(abs(speed)<.02)&~target
        j=first(np.convolve(m.astype(int),np.ones(6,int),'valid')==6)
        if j is not None and j+5-u[0] in range(n):
            stall=j+5-u[0]
            recontact=bool(np.any(target[j+6:done]))
            met=done is not None
    ids=dict(task=t,version=row['version'],seed=row['seed'],rep=row['rep'],arm=row['arm'],episode=row['episode'],
         fit=row['version'] in ('p2','p3'),n=n,success=row['success'],safe=row['safe'],palm=row['palm_over'],
         peak=float(post.max()),over=bool(event is not None),hit=hit,event=event,cross=cross,stall=stall,retouch=recontact,
         reached=met,path=str(path.relative_to(U)),sha=digest(path))
    marks=[]
    for j in (2,4,8):
        if hit is not None and hit-j>=0 and hit-j+12<=n:marks.append(('hit'+str(j),hit-j,12))
        if event is not None and event-j>=0:marks.append(('event'+str(j),event-j,min(12,n-event+j)))
    if cross is not None:marks.append(('cross',cross,min(60,n-cross)))
    if stall is not None:marks.append(('stall',stall,min(60,n-stall)))
    if hit is not None and hit<n:marks.append(('touch',hit,min(12,n-hit)))
    # Fit every episode on a fixed set of lead times. No timestamp enters the fit.
    for j in (1,3,5,6,7,9,10,11,12):
        if hit is not None and hit-j>=0 and hit-j+12<=n and ids['fit']:
            marks.append(('fit_extra',hit-j,12))
    obs=[]
    if marks:
        ii=np.asarray([i for _,i,_ in marks],int)
        features,p=layer(x,X,local,t,ii)
        for k,(name,j,h) in enumerate(marks):
            y=float(post[j:j+h].max());w=float(palm[j:j+h].max())
            one={key:float(v[k]) for key,v in p.items()}
            obs.append(dict(**ids,window=name,at=int(j),horizon=h,future=y,palm_window=w,
                       over_window=bool(y>LIMIT),before_hit=hit is None or j<hit,
                       **one,**{f'x{a}':float(b) for a,b in enumerate(features[k])}))
    return ids,obs

def build():
    torch.set_num_threads(1)
    episodes=[];windows=[]
    for t in SCENES:
        for i,(f,r) in enumerate(raw_data(t)):
            info,samples=episode(t,f,r)
            episodes.append(info);windows.extend(samples)
        assert i+1==688
        a=[r for r in episodes if r['task']==t]
        tr={r['seed'] for r in a if r['fit']}
        te={r['seed'] for r in a if not r['fit']}
        assert not tr&te and len(tr)==112 and len(te)==96
        print(t,'episodes',i+1,'distinct',len(tr),len(te),flush=True)
    return episodes,windows
