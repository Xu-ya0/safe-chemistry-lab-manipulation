"""Collect strictly on-policy, zero-mean identical first batches once per task and replicate."""
from p5.protocol import *
import time,fcntl,subprocess as sp
from p3.schedule import track,stop_group,info
from p4.schedule import freeze as previous

def freeze():
    ROOT.mkdir(exist_ok=True)
    p=ROOT/'collection.json'
    files='__init__.py protocol.py opening.py bridge.py launch.py worker.sh collect.py'.split()
    meta=dict(source=previous()[1],files={q:digest(HERE/q) for q in files},train=seed_at(0,24,0),
              evaluation=seed_at(0,24,24),stride=100000,partition='development',shared=BATCH)
    if not p.exists():dump(p,meta)
    assert json.loads(p.read_text())==meta
    return digest(p)

def run(rep,t,a,tag):
    import torch
    d=folder(rep,t,a);d.mkdir(exist_ok=True,parents=True)
    total=BATCH if a=='prefix' else ARMS[a].train+EVAL
    path=d/'resume.pt'
    n=0
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['identity']==(t,a,rep,tag)
        n=len(ck['rows'])
    if n==total:return
    assert (a=='prefix' and n<total) or (a!='prefix' and BATCH<=n<total)
    env=dict(os.environ,P5_TEST='',OUT=str(d),NUM=str(total),TAG=tag,SCENE=t,ARM=a,REP=str(rep),
             START_AT=str(n),RUN_SEED=str(seed_at(rep,24,0)),WEIGHTS=str(weights(t)))
    log=d/('attempt-'+str(time.time_ns())+'.log')
    info('start',rep,t,a,n,log.name)
    with log.open('xb') as f:
        proc=sp.Popen(['/bin/bash',str(HERE/'worker.sh')],cwd=U,env=env,stdout=f,stderr=sp.STDOUT,start_new_session=True)
        dump(ROOT/'current.json',dict(rep=rep,task=t,arm=a,pid=proc.pid,log=str(log),started=time.time(),start=n))
        try:rc=track(proc,d)
        finally:stop_group(proc)
    if not path.exists():raise RuntimeError((rep,t,a,rc,log))
    ck=torch.load(path,map_location='cpu',weights_only=True)
    info(rc,rep,t,a,len(ck['rows']))
    if len(ck['rows'])!=total:raise RuntimeError((rc,log,len(ck['rows'])))
    assert ck['identity']==(t,a,rep,tag),(rc,log)
    assert rc=='exit:0',(rc,log)

def validate(rep,t,tag):
    import torch,numpy as np
    from p3.incident import check_episode
    d=folder(rep,t,'prefix')
    ck=torch.load(d/'resume.pt',map_location='cpu',weights_only=True)
    assert ck['identity']==(t,'prefix',rep,tag)
    assert len(ck['rows'])==len(ck['pending'])==BATCH and not ck['updates']
    assert ck['policy']['n_updates']==0
    checks=[]
    for i,(r,ep) in enumerate(zip(ck['rows'],ck['pending'])):
        assert r['episode']==i and r['seed']==seed_at(rep,24,i) and r['phase']=='train'
        assert not r['pre'] and not r['post'] and r['steps']==len(ep)
        assert r['opening']['cache']==digest(ROOT/'opening'/t/f"{r['seed']}.npz")
        assert r['limit']==LIMIT
        check=check_episode(d,r,'ablate');checks.append(check)
        assert check['step_over_state_inside']==0
        with np.load(d/f'ep{i:04d}.npz') as z:
            assert not z['trace'][:,92:100].any()
            assert np.array_equal(z['states'][:len(ep)],torch.stack([k[0]['state'] for k in ep]).numpy())
            assert np.isfinite(z['states']).all() and z['forces'].max()==r['peak']
            assert np.all(z['pred']==np.array([0.,0.,1.,0.,0.,0.]))
    dump(d/'complete.json',dict(checks=checks,identity=ck['identity'],checkpoint=digest(d/'resume.pt')))
    info('shared training data validated',rep,t,len(checks))

if __name__=='__main__':
    tag=freeze()
    with open(U/'extra/gpu.lock','a') as gpu:
        fcntl.flock(gpu,fcntl.LOCK_EX)
        for rep in REPS:
            for t in (SCENES if not rep else SCENES[::-1]):
                assert tag==freeze()
                run(rep,t,'prefix',tag)
                validate(rep,t,tag)
    info('prefixes done')
