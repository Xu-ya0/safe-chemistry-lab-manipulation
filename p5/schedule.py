"""Finite P5 queue. Does not dispatch anything beyond the fixed two-replicate pilot."""
from p5.protocol import *
from p5.collect import freeze as collection,run
from p5.batch import bootstrap
from p5.analysis import validate,verified,audit_arm
from p3.schedule import info
from p3.analysis import verify_paired
from p1.report import read,lines
import torch,fcntl,shutil,time,traceback
def jobs():
    for i,t,order in (
        (0,SCENES[0],('ours','ablate','pcpo','ppo_lag')),
        (0,SCENES[1],('pcpo','ours','ppo_lag','ablate')),
        (1,SCENES[1],('ablate','ppo_lag','ours','pcpo')),
        (1,SCENES[0],('ppo_lag','pcpo','ablate','ours'))):
        assert set(order)==set(METHODS)
        for a in order:yield i,t,a

def config():
    tag=collection()
    src='features.py direction.py controller.py optimizer.py batch.py schedule.py analysis.py protocol.md'.split()
    files=[HERE/f for f in src]+sorted((U/'p4/weights').glob('*.pt'))
    assert len(files)==len(src)+6
    files.extend([U/k for k in ('p4/risk.py','p4/features.py','p4/history.py','p3/learn.py',
                 'p3/actuation.py','p3/basis.py','p3/direction.py','p3/controller.py',
                 'p3/incident.py','p3/check_episode.py','p1/controller.py','p2/basis.py',
                 'p2/features.py','p2/objects.py','suite/algorithms.py','residual.py',
                 'p3/report.py','p5/report.py','p5/contact.py','p5/coverage.py')])
    for t in SCENES:
        files.append(U/'p4/history'/f'fit_{t}.json')
        files.extend(U/'p2/calibration'/t/k for k in ('model.json','contact.pt'))
        for i in REPS:
            p=folder(i,t,'prefix')
            m=read(p/'complete.json')
            assert m['identity']==[t,'prefix',i,tag] and m['checkpoint']==digest(p/'resume.pt')
            assert len(m['checks'])==BATCH
            files.append(p/'complete.json')
    return dict(version='Our-V1 P5.1',tag=tag,jobs=list(map(list,jobs())),tasks=list(SCENES),
            methods=list(METHODS),reps=list(REPS),batch=BATCH,ntrain=24,neval=EVAL,
            seed_train=seed_at(0,24,0),seed_eval=seed_at(0,24,24),stride=100000,
            limit=LIMIT,cost_budget=BUDGET,pg_delta=DELTA,guard='none',
            inputs={str(p.relative_to(U)):digest(p) for p in files})

def freeze():
    c=config()
    path=ROOT/'manifest.json'
    if not path.exists():dump(path,c)
    assert read(path)==c,'P5 inputs differ from manifest'
    return c['tag'],digest(path)

def prepare(rep,t,a,tag,hash_id):
    orig=folder(rep,t,'prefix');d=folder(rep,t,a)
    d.mkdir(exist_ok=True,parents=True)
    source=read(orig/'complete.json')
    if (d/'resume.pt').exists():
        b=read(d/'prefix.json')
        assert b['manifest']==hash_id and b['checkpoint']==source['checkpoint']
        return
    rows,model,u=bootstrap(rep,t,a)
    assert len(rows)==BATCH and model.n_updates==1 and model.std==.20
    if a=='ours':assert u['permuted_mrad']>1.e-5 and u['mid_mrad']>1.e-5
    shas=[]
    for j,r in enumerate(rows):
        assert r['phase']=='train' and r['seed']==seed_at(rep,24,j)
        name=f'ep{j:04d}.npz'
        path=orig/name
        if not (d/name).exists():shutil.copyfile(path,d/name)
        assert digest(path)==digest(d/name)==source['checks'][j]['sha']
        shas.append(digest(path))
    ck=dict(identity=(t,a,rep,tag),rows=rows,updates=[u],pending=[],policy=model.state())
    dump(d/'prefix.json',dict(checkpoint=source['checkpoint'],manifest=hash_id,episodes=shas,n=BATCH))
    (d/'backup').mkdir(exist_ok=True)
    atomic(d/'backup/update_01.pt',lambda f:torch.save(ck,f))
    jsonl(d/'episodes.jsonl',rows);jsonl(d/'updates.jsonl',[u])
    dump(d/'progress.json',dict(completed=BATCH,updates=1,total=48))
    atomic(d/'resume.pt',lambda f:torch.save(ck,f))
    audit_arm(rep,t,a,tag,full=False)
    info('prepared',rep,t,a,'KL',round(u['total_kl'],4))

def main():
    torch.set_num_threads(2)
    lock=open(ROOT/'queue.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tag,h=freeze();info('frozen',h)
    assert len(list(jobs()))==16
    gpu=open(U/'extra/gpu.lock','a')
    fcntl.flock(gpu,fcntl.LOCK_EX)
    groups={}
    for i,t,a in jobs():
        d=folder(i,t,a)
        if (ROOT/'PAUSE').exists():return
        assert freeze()==(tag,h)
        prepare(i,t,a,tag,h)
        if (d/'complete.json').exists():work=verified(i,t,a,tag)
        else:
            for attempt in (1,2):
                try:
                    run(i,t,a,tag)
                    break
                except (AssertionError,RuntimeError) as error:
                    traceback.print_exc()
                    dump(d/f'fault-{time.time_ns()}.json',dict(reason=str(error),attempt=attempt))
                    if attempt==2:raise
                    info('retry from last committed transition',i,t,a)
            work=validate(i,t,a,tag)
        groups[i,t,a]=work['rows']
        verify_paired({k:v for k,v in groups.items() if k[:2]==(i,t)})
        ev=work['rows'][24:]
        flags=read(d/'complete.json')['flagged']
        info('verified',i,t,a,'safe',sum(r['safe'] for r in ev),'success',sum(r['success'] for r in ev),
             'exceed',sum(r['exceed'] for r in ev),'flagged',flags,'remaining',16-len(groups))
    assert freeze()==(tag,h)
    dump(ROOT/'done.json',dict(manifest=h,groups=len(groups),long_training=False,
            results={f'{i}/{t}/{a}':digest(folder(i,t,a)/'complete.json') for i,t,a in jobs()}))
    info('pilot finished, no long training queued')
if __name__=='__main__':main()
