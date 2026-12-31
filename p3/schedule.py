from p3.protocol import *
import time,fcntl,subprocess as sp,signal,traceback
from p3.inventory import freeze

def jobs():
    # Full comparisons in both tasks, then replicate with independent seeds.
    order=['ours','pcpo','ppo_lag','ablate','dp']
    assert set(order)==set(ARMS)
    result=[]
    for rep in REPS:
        for j,t in enumerate(SCENES if rep%2==0 else SCENES[::-1]):
            # Counterbalance execution order within the two main tasks.
            idx=(rep+j)%3
            seq=order[idx:3]+order[:idx]+order[3:]
            result.extend((rep,t,a) for a in seq)
    # Hold back the second independent replicate if a task is clearly worse
    # after a complete initial comparison. All completed rows remain on disk.
    return result
def progress(d):
    p=d/'progress.json'
    return json.loads(p.read_text())['completed'] if p.exists() else 0
def stop_group(proc):
    if proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=20)
        except sp.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait(timeout=20)
    # Never signal any process outside this worker's newly created group.
def info(*args):
    print(time.strftime('%F %T'),*args,flush=True)
def track(proc,d,timeout=480,poll=10):
    n=progress(d);deadline=time.monotonic()+timeout
    while proc.poll() is None:
        try:proc.wait(timeout=poll)
        except sp.TimeoutExpired:pass
        k=progress(d)
        if k>n:n=k;deadline=time.monotonic()+timeout
        if proc.poll() is None and time.monotonic()>=deadline:
            info('stall',d,n,'stopping worker group',proc.pid)
            stop_group(proc)
            return 'stall'
    return 'exit:'+str(proc.returncode)
def valid(d,rep,t,a,tag):
    import torch,numpy as np
    train=ARMS[a].train;total=train+EVAL
    if not (d/'resume.pt').exists():return False
    ck=torch.load(d/'resume.pt',weights_only=True,map_location='cpu')
    assert ck['identity']==(t,a,rep,tag)
    rows=ck['rows']
    if len(rows)!=total:return False
    assert len(ck['updates'])==ck['policy']['n_updates']==train//BATCH
    assert not ck['pending']
    for i,r in enumerate(rows):
        assert (i,seed_at(rep,train,i),'train' if i<train else 'eval')==(r['episode'],r['seed'],r['phase'])
        assert r['limit']==LIMIT and r['steps']>0
        with np.load(d/f'ep{i:04d}.npz') as z:
            y=z['forces'];x=z['trace']
            assert len(x)>0 and np.isfinite(x).all() and np.isfinite(y).all() and abs(y.max()-r['peak'])<1e-5
            assert abs(np.maximum(y-LIMIT,0).sum()*DT-r['impulse'])<1e-5
            assert not r['pre'] and not r['post'] and r['guard_penalty']==0
            assert r['cost']==float(y.max()>LIMIT) and not x[:,19].any()
            assert np.isfinite(z['aux_forces']).all() and z['aux_forces'].shape==(len(y),2,3)
            assert (x[:,43:50]==x[:,50:57]).all() and (x[:,31]==0).all()
            if i>=train:assert np.array_equal(x[:,92:100],x[:,100:108])
            assert z['states'].shape==(len(x),194) and np.isfinite(z['states']).all()
            assert z['probabilities'].shape==(len(x),16)
            assert z['physical'].shape==(len(y),27)
            assert np.isfinite(z['physical']).all() and np.isfinite(z['probabilities']).all()
            assert r['opening']['plan']
            assert z['pred'].shape==(r['steps'],6) and np.isfinite(z['pred']).all()
            assert z['dense'].shape==(r['steps'],) and np.isfinite(z['dense']).all()
            assert z['costs'].sum()==r['cost']
            assert np.allclose(z['alpha'],1+np.tanh(x[:r['steps'],107])*np.where(x[:r['steps'],107]<0,.75,.15),atol=1e-6)
            assert r['safe']==(r['success'] and 0<r['peak']<=LIMIT)
            assert r['exceed']==(r['peak']>LIMIT)
            if a!='dp':
                assert np.max(np.abs(x[:,15]-x[:,7]))<1e-6
                assert (np.linalg.norm(x[x[:,80]==1,43:50],axis=1)<=.06001).all()
            assert r['opening']['cache']==digest(ROOT/'opening'/t/f"{r['seed']}.npz")
            if a=='dp':
                assert not x[:,92:108].any() and abs(x[:,:8]-x[:,8:16]).max()<1e-6
    jsonl(d/'episodes.jsonl',rows);jsonl(d/'updates.jsonl',ck['updates'])
    if train and not (d/'residual.pt').exists():atomic(d/'residual.pt',lambda f:torch.save(ck['policy'],f))
    dump(d/'progress.json',dict(completed=total,updates=train//BATCH,total=total))
    dump(d/'complete.json',dict(identity=ck['identity'],ntrain=train,neval=EVAL,updates=train//BATCH,
         accepted=sum(u['accepted'] for u in ck['updates']),time=time.ctime(),sha256=digest(d/'episodes.jsonl')))
    return True
def run(k,tag):
    rep,t,a=k;d=folder(*k);d.mkdir(exist_ok=True,parents=True)
    if (d/'complete.json').exists():return True
    if (d/'resume.pt').exists() and valid(d,*k,tag):return True
    n=progress(d)
    if (d/'resume.pt').exists():
        import torch
        n=len(torch.load(d/'resume.pt',map_location='cpu',weights_only=True)['rows'])
    env=dict(os.environ,P3_TEST='',OUT=str(d),NUM=str(ARMS[a].train+EVAL),TAG=tag,SCENE=t,ARM=a,REP=str(rep),
             START_AT=str(n),RUN_SEED=str(3274000+100000*rep),WEIGHTS=str(weights(t)))
    log=d/('attempt-'+str(time.time_ns())+'.log')
    info('start',k,'at',n,log.name)
    with log.open('xb') as f:
        proc=sp.Popen(['/bin/bash',str(HERE/'worker.sh')],cwd=U,env=env,stdout=f,stderr=sp.STDOUT,start_new_session=True)
        dump(ROOT/'current.json',dict(rep=rep,task=t,arm=a,pid=proc.pid,log=str(log),started=time.time(),start=n))
        try:rc=track(proc,d)
        finally:stop_group(proc)
    info(rc,k,progress(d))
    if valid(d,*k,tag):return True
    return False
def stop_for_futility(task):
    import json
    def safe(arm):
        r=[json.loads(s) for s in (folder(0,task,arm)/'episodes.jsonl').read_text().splitlines()]
        r=[v for v in r if v['phase']=='eval']
        assert len(r)==EVAL
        return sum(v['safe'] for v in r)
    return safe('ours')+3<=max(safe('ppo_lag'),safe('pcpo'))

def main():
    ROOT.mkdir(exist_ok=True)
    lock=open(ROOT/'lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    glock=open(U/'extra/gpu.lock','a');fcntl.flock(glock,fcntl.LOCK_EX)
    tag=freeze();info('verified',tag)
    pending=[k for k in jobs() if not (folder(*k)/'complete.json').exists()]
    tries={}
    while pending:
        if (ROOT/'PAUSE').exists():
            info('paused between jobs')
            return
        if freeze()!=tag:raise RuntimeError('configuration changed')
        k=pending.pop(0)
        if k[0]>0 and stop_for_futility(k[1]):
            info("futility check",k[1],"stopped before replicate",k[0])
            dump(ROOT/("stopped_"+k[1]+".json"),dict(task=k[1],rep=k[0],reason='pilot deficit'))
            continue
        try:ok=run(k,tag)
        except Exception:
            traceback.print_exc();ok=False
        if not ok:
            tries[k]=tries.get(k,0)+1
            dump(ROOT/'fault.json',dict(job=k,attempts=tries[k],time=time.time()))
            if tries[k]>=3:raise RuntimeError(f'Repeated worker failure at {k}')
            if tries[k]%2:pending.insert(0,k)
            else:pending.append(k)
            time.sleep(15 if len(pending)>1 else 90)
        else:
            info('complete',k,'remaining',len(pending))
            dump(ROOT/'checkpoint.json',dict(last=k,remaining=len(pending),time=time.time()))
            if (HERE/'report.py').exists():
                try:sp.run([str(PYTHON),'-m','p3.report'],cwd=U,timeout=120,check=True)
                except Exception:traceback.print_exc()
    assert all((folder(*k)/'complete.json').exists() or (k[0]>0 and stop_for_futility(k[1])) for k in jobs())
    sp.run([str(PYTHON),'-m','p3.report'],cwd=U,timeout=240,check=True)
    dump(ROOT/'complete.json',dict(finished=time.ctime(),jobs=sum((folder(*k)/"complete.json").exists() for k in jobs()),tag=tag))
    info('all complete')
if __name__=='__main__':main()
