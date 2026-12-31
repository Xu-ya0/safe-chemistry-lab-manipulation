"""Audit a completed pilot arm; store the hash of each validated input."""
import numpy as np
import torch
from p3.protocol import *
from p1.report import lines,read
from p3.check_episode import audit,opening_match
from p3.controller import Policy
from p3.learn import evaluate

@torch.no_grad()
def inspect(path,r,t,a,p):
    v=audit(path,r,t,a,True)
    x,y,n=v['trace'],v['forces'],r['steps']
    X=torch.from_numpy(v['states']);M=torch.from_numpy(x[:,18].astype(int))
    assert torch.allclose(p.actor(X),torch.tensor(x[:,92:100]).float(),rtol=1.e-5,atol=1.e-5)
    assert torch.allclose(evaluate(p,X[:n],M[:n]),torch.from_numpy(v['pred']),atol=1.e-5,rtol=1.e-5)
    if r['phase']=='train':
        p.begin(r['seed'])
        A=x[:,100:108];mu=x[:,92:100]
        noise=torch.stack([torch.randn(8,generator=p.generator) for _ in range(len(x))]).numpy()
        assert np.allclose(A,mu+p.std*noise,atol=1e-6)
    idx=x[:n,83].astype(int);post=y[idx+1]
    hits=np.flatnonzero(post>.5);j=int(hits[0])+1 if len(hits) else None
    pred=v['pred']
    def mean(arr):return float(arr.mean()) if len(arr) else None
    onset=None;pre=None;after=None;rank=None;label=None
    if j is not None:
        if j>=10:pre=mean(v['alpha'][j-10:j])
        if j+60<=n:after=mean(v['alpha'][j+10:j+60])
        i=j-2
        if i>=0 and i+H<=n and abs(x[i,24])<=.030 and np.linalg.norm(x[i,58:60])<=.075 and np.linalg.norm(x[i,36:43])>=1.e-5:
            onset=i;rank=float(pred[i,1]);label=int(r['exceed'])
    return dict(r,sha=digest(path),initial=v['initial'].tolist(),longest=int(v['longest']),
                first_contact=j,pre_alpha=pre,follow_alpha=after,onset=onset,
                risk_score=rank,rank_label=label,risk_weight=float(pred[:,2].mean()),
                speed_weight=float(np.mean(v['alpha'])),mean_abs_logit=float(abs(x[:,92:100]).mean()),
                mean_arm_delta=float(np.linalg.norm(x[:,8:15]-x[:,:7],axis=1).mean()),
                clean_target_safe=bool(r['target_safe'] and not r['non_target']),
                measured_safe=bool(r['safe'] and r['tip_target'] and not r['palm_over'] and r['pair_ok']))

def verified(rep,t,a,force=False):
    d=folder(rep,t,a);meta=read(d/'complete.json')
    if not meta:return None
    assert meta['identity']==[t,a,rep,digest(ROOT/'manifest.json')]
    assert meta['sha256']==digest(d/'episodes.jsonl')
    raw=lines(d/'episodes.jsonl');n=ARMS[a].train
    assert len(raw)==n+EVAL and len(lines(d/'updates.jsonl'))==n//BATCH
    data=ROOT/'evaluation/audit';data.mkdir(parents=True,exist_ok=True)
    file=data/f'{t}_{a}_{rep}.json'
    key=[digest(p) for p in [d/'complete.json',HERE/'analysis.py',HERE/'check_episode.py',d/'updates.jsonl']]
    paths=[d/f'ep{i:04d}.npz' for i in range(len(raw))]
    ckpts=[d/f'backup/update_{i:02d}.pt' for i in range(1,1+n//BATCH)]
    key.extend(digest(p) for p in ckpts)
    key.extend(digest(p) for p in paths)
    if file.exists() and not force:
        old=read(file)
        if old['key']==key:return old['rows']
    rows=[];torch.manual_seed(seed_at(rep,1,0))
    model=Policy(t,a)
    for i,(r,path) in enumerate(zip(raw,paths)):
        if i and i<=n and i%BATCH==0:
            ck=torch.load(ckpts[i//BATCH-1],map_location='cpu',weights_only=True)
            assert ck['rows']==raw[:i] and ck['identity']==(t,a,rep,meta['identity'][-1])
            model.restore(ck['policy'])
        assert r['episode']==i and r['seed']==seed_at(rep,n,i)
        assert r['phase']==('train' if i<n else 'eval')
        assert r['opening']['cache']==digest(ROOT/'opening'/t/f"{r['seed']}.npz")
        z=inspect(path,r,t,a,model)
        rows.append(dict(z,task=t,arm=a,rep=rep))
    dump(file,dict(key=key,rows=rows))
    return rows

def verify_paired(groups):
    starts={}
    for (rep,t,a),rows in groups.items():
        for r in rows:
            k=(t,r['seed'])
            if k in starts:
                ref=starts[k]
                opening_match([ref,r])
                assert np.allclose(ref['initial'],r['initial'],atol=1.e-6,rtol=0.),k
            else:starts[k]=r
