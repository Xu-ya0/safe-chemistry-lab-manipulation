"""Raw-trajectory and exact update audit for an independent P9 arm."""
import torch,numpy as np
from p9.protocol import *
from p9.batch import reconstruct,initial
from p9.features import sequence
from p5.features import score,normal_fit
from p8.risk import evaluate
from p8.check_episode import audit,opening_match
from p3.incident import check_episode
from p1.report import read,lines

@torch.no_grad()
def inspect(path,r,t,a,p):
    v=audit(path,r,t,a,True)
    x,y,n=v['trace'],v['forces'],r['steps']
    X=torch.from_numpy(v['states']);M=torch.from_numpy(x[:,18].astype(int))
    # Compare the recovered actual speed with a direct projection of the
    # independent velocity log. Saturated DP offsets use the model estimate.
    b,rho,offset=normal_fit(t)
    j=torch.tensor(x[:,108:115],dtype=torch.float32)
    proj=(j*X[:,136:143]).sum(1)
    speed=(torch.tensor(v['local'][:,0])-b*proj-offset)/rho
    direct=(j*torch.tensor(x[:,60:67],dtype=torch.float32)).sum(1)
    use=X[:,136:143].abs().amax(1)<1.
    assert use.any() and torch.allclose(speed[use],direct[use],atol=1.e-5,rtol=1.e-5)
    Z=sequence(t,X,torch.from_numpy(v['local']),torch.from_numpy(x[:,108:129]).float().reshape(-1,3,7),[len(X)])
    assert torch.allclose(p.actor(Z),torch.tensor(x[:,92:100]).float(),rtol=1.e-5,atol=1.e-5)
    assert torch.allclose(evaluate(p,X[:n],M[:n],torch.tensor(x[:n,108:129]).float().reshape(-1,3,7)),torch.from_numpy(v['pred']),atol=1.e-5,rtol=1.e-5)
    if r['phase']=='train':
        p.begin(r['seed'])
        A=x[:,100:108];mu=x[:,92:100]
        noise=torch.stack([torch.randn(8,generator=p.generator) for _ in range(len(x))]).numpy()
        assert np.allclose(A,mu+p.std*noise,atol=1e-6)
    idx=x[:n,83].astype(int);post=y[idx+1]
    hits=np.flatnonzero(post>.5);j=int(hits[0])+1 if len(hits) else None
    pred=v['pred']
    if p.n_updates:
        assert list(v['pred_names'])[-2:]==['peak_low','peak_high']
        filtered=score(X[:n],torch.from_numpy(pred[:,4:6]),torch.from_numpy(pred[:,3]))
    else:filtered=None
    def mean(arr):return float(arr.mean()) if len(arr) else None
    onset=None;pre=None;after=None;rank=None;label=None
    if j is not None:
        if j>=10:pre=mean(v['alpha'][j-10:j])
        if j+60<=n:after=mean(v['alpha'][j+10:j+60])
        i=j-2
        if i>=0 and i+12<=n and abs(x[i,24])<=.030 and np.linalg.norm(x[i,58:60])<=.075 and np.linalg.norm(x[i,36:43])>=1.e-5:
            onset=i;rank=float(filtered[i]) if filtered is not None else None;label=int(post[i:i+12].max()>LIMIT)
    return dict(r,sha=digest(path),initial=v['initial'].tolist(),longest=int(v['longest']),
                first_contact=j,pre_alpha=pre,follow_alpha=after,onset=onset,
                risk_score=rank,rank_label=label,risk_weight=float(pred[:,2].mean()),
                speed_weight=float(np.mean(v['alpha'])),mean_abs_logit=float(abs(x[:,92:100]).mean()),
                mean_arm_delta=float(np.linalg.norm(x[:,8:15]-x[:,:7],axis=1).mean()),
                clean_target_safe=bool(r['target_safe'] and not r['non_target']),
                measured_safe=bool(r['safe'] and r['tip_target'] and not r['palm_over'] and r['pair_ok']))


def load_ck(path):return torch.load(path,weights_only=True,map_location='cpu')
def audit_arm(rep,t,a,tag,full=True):
    d=folder(rep,t,a);orig=folder(rep,t,'prefix')
    ck=load_ck(d/'resume.pt')
    assert ck['identity']==(t,a,rep,tag)
    rows=ck['rows'];updates=ck['updates']
    assert lines(d/'episodes.jsonl')==rows and lines(d/'updates.jsonl')==updates
    assert len(rows)==(48 if full else 12) and len(updates)==(2 if full else 1) and not ck['pending']
    assert lines(orig/'episodes.jsonl')==rows[:BATCH]
    assert read(d/'prefix.json')['checkpoint']==digest(orig/'resume.pt')
    model=initial(rep,t,a)
    checks=[];changes=[];data=[]
    for j in range(len(rows)+1):
        if j in (BATCH,2*BATCH):
            step=j//BATCH
            b=d/f'backup/update_{step:02d}.pt'
            snap=load_ck(b)
            assert snap['identity']==ck['identity'] and snap['rows']==rows[:j] and snap['updates']==updates[:step]
            model.begin(rows[j-1]['seed'])
            replayed=model.update(reconstruct(d,rows[j-BATCH:j]))
            u=updates[step-1]
            assert abs(replayed['total_kl']-u['total_kl'])<1.e-5
            assert u['used_frames']==sum(r['steps'] for r in rows[j-BATCH:j])
            assert u['full_passes']>=1 and u['frame_visits']==u['used_frames']*u['full_passes']
            if a!='pcpo':
                assert u['gradient_check']<1e-4 and u['accepted'] and u['full_accepted']>=1
            for key in ('axis_counts','full_accepted','within_mrad','mid_mrad','low_mrad','within_angle_deg','vs_physics_mrad','delay_off_mrad','force_mid_mrad','delay_mid_mrad','objective_delta','penalty','final_dc','steering_fraction'):
                if u.get(key) is None:continue
                if key in u:assert np.allclose(replayed[key],u[key],atol=1.e-5,rtol=1.e-5),(key,replayed[key],u[key])
            assert u['total_kl']<=u['cap']+1.e-5 and u['kl']<=DELTA+1.e-6
            assert u['risk_active']==(a in ('ours','ablate'))
            assert u['critic_replay']==j and u['final_check']
            if a=='ablate':assert u['mid_mrad']==u['low_mrad']==0.
            err={}
            for key in ('actor','value','cost'):
                layer=getattr(model,key)
                error=max(float((snap['policy'][key][n]-v).abs().max()) for n,v in layer.state_dict().items())
                assert error<3.e-5,(rep,t,a,j,key,error)
                err[key+'_error']=error
            if a=='ours':
                assert torch.allclose(model.cost.controller.sigma,snap['policy']['sigma'],atol=1.e-5)
            changes.append(dict(task=t,rep=rep,arm=a,update=step,sha=digest(b),**err,**u))
            model.restore(snap['policy'])
        if j==len(rows):break
        r=rows[j];path=d/f'ep{j:04d}.npz'
        assert r['episode']==j and r['seed']==seed_at(rep,24,j,t)
        assert r['phase']==('train' if j<24 else 'eval')
        if j<BATCH:assert digest(path)==digest(orig/path.name)
        assert r['opening']['cache']==digest(ROOT/'opening'/t/f"{r['seed']}.npz")
        q=inspect(path,r,t,a,model)
        chk=check_episode(d,r,a)
        assert not chk['step_over_state_inside']
        checks.append(dict(chk,task=t,rep=rep,arm=a))
        data.append(dict(q,task=t,rep=rep,arm=a))
    for key in ('actor','value','cost'):
        for n,v in getattr(model,key).state_dict().items():
            assert torch.equal(v,ck['policy'][key][n])
            if full:assert torch.equal(v,residual(d)[key][n])
    return dict(rows=data,updates=changes,checks=checks)

from functools import lru_cache
@lru_cache(maxsize=1)
def residual(d):return load_ck(d/'residual.pt')
def signatures(d):
    return {p.name:digest(p) for p in [d/'prefix.json',d/'episodes.jsonl',d/'updates.jsonl',
        d/'backup/update_01.pt',d/'backup/update_02.pt',d/'residual.pt',d/'resume.pt']}
def validate(rep,t,a,tag):
    d=folder(rep,t,a)
    work=audit_arm(rep,t,a,tag)
    dump(d/'verified.json',work)
    dump(d/'complete.json',dict(identity=[t,a,rep,tag],ntrain=24,neval=EVAL,
        signatures=signatures(d),audit=digest(d/'verified.json'),updates=2,
        flagged=sum(1 for x in work['checks'] if x['target_step_over'] or x['state_violation_frames'])))
    return work

def verified(rep,t,a,tag,slow=False):
    d=folder(rep,t,a);m=read(d/'complete.json')
    assert m['identity']==[t,a,rep,tag] and m['signatures']==signatures(d)
    assert m['audit']==digest(d/'verified.json')
    work=read(d/'verified.json')
    assert len(work['rows'])==48 and len(work['updates'])==2
    for j,r in enumerate(work['rows']):
        assert r['sha']==digest(d/f'ep{j:04d}.npz')
        assert r['opening']['cache']==digest(ROOT/'opening'/t/f"{r['seed']}.npz")
    if slow:
        fresh=audit_arm(rep,t,a,tag)
        assert fresh['rows']==work['rows'] and fresh['checks']==work['checks']
        assert fresh['updates']==work['updates']
    return work
