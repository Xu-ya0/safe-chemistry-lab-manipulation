"""Extra paired replication after a recorded kinematic failure.

Only the permitted replicate number is extended. The original validator,
learner, launch script and scoring logic are used unchanged.
"""
import os,sys,time,fcntl,subprocess as sp
from p3 import protocol
from p3.protocol import ROOT,HERE,U,PYTHON,ARMS,SCENES,dump,digest,folder
def allow_extra():
    protocol.REPS=(0,1,2)
    assert folder(2,'press','ours')==ROOT/'seed2/press/ours'
def included(scene):
    return (0,2) if scene=='press' else (0,1)

from p3.schedule import info,jobs,progress,stop_group,track,valid
from p3.protocol import weights,EVAL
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
        proc=sp.Popen(['/bin/bash',str(HERE/('extend_worker.sh' if rep==2 else 'worker.sh'))],cwd=U,env=env,stdout=f,stderr=sp.STDOUT,start_new_session=True)
        dump(ROOT/'current.json',dict(rep=rep,task=t,arm=a,pid=proc.pid,log=str(log),started=time.time(),start=n))
        try:rc=track(proc,d)
        finally:stop_group(proc)
    info(rc,k,progress(d))
    if valid(d,*k,tag):return True
    return False
def main():
    from p3.inventory import freeze
    with open(ROOT/'lock','a') as lock,open(U/'extra/gpu.lock','a') as gpu:
        fcntl.flock(lock,fcntl.LOCK_EX);fcntl.flock(gpu,fcntl.LOCK_EX)
        original=digest(ROOT/'manifest.json')
        assert freeze()==original
        assert (ROOT/'PAUSE').read_text().strip()=='transfer_to_p3_extension'
        assert not (ROOT/'seed1/press/ours/complete.json').exists()
        assert (ROOT/'seed1/press/ours/ep0008.npz').is_file()
        assert digest(ROOT/'seed1/press/ours/ep0008.npz')=='6ce5de8174a1565d02faaeb6fa1789d8cc73b0bd289485acd40fa4698df495d4'
        allow_extra()
        pending=[k for k in jobs() if k!=(1,'press','ours') and not (folder(*k)/'complete.json').exists()]
        pending.extend((2,'press',a) for a in ('ppo_lag','ours','pcpo','ablate','dp'))
        exceptional=ROOT/'extension.json'
        meta=dict(original=original,code=digest(HERE/'extend.py'),worker=digest(HERE/'extend_worker.sh'),
                plan=digest(HERE/'extension.md'),excluded=['press',1],added=['press',2],
                seeds=[protocol.seed_at(2,24,i) for i in range(48)])
        if exceptional.exists():assert protocol.json.loads(exceptional.read_text())==meta
        else:dump(exceptional,meta)
        info('extension verified',original,meta['plan'])
        for k in pending:
            if (ROOT/'PAUSE_EXTENSION').exists():return
            if (folder(*k)/'complete.json').exists():continue
            assert freeze()==original and digest(HERE/'extend_worker.sh')==meta['worker']
            if not run(k,original):
                time.sleep(8)
                if not run(k,original):raise RuntimeError(f'stopped {k}')
            info('extension completed',k)
            sp.run([str(PYTHON),'-m','p3.report'],cwd=U,timeout=180,check=True)
        assert all((folder(i,t,a)/'complete.json').exists() for t in SCENES for i in included(t) for a in ARMS)
        sp.run([str(PYTHON),'-m','p3.report','--verify'],cwd=U,timeout=300,check=True)
        dump(ROOT/'complete_extension.json',dict(time=time.ctime(),tag=original,main_jobs=20,excluded_jobs=5))
        info('extension finished')
if __name__=='__main__':main()
