"""Physical-state feasibility audit for all available runs, including failed ones."""
from p3.protocol import *
from p1.report import lines,table,read,write,TASKS
from p1.analysis.common import LO,HI
from p3.actuation import command
import torch,numpy as np

def check_episode(d,r,a):
    path=d/f"ep{r['episode']:04d}.npz"
    with np.load(path) as z:
        x=z['trace'];h=np.linalg.norm(z['aux_forces'][:,0],axis=-1)
    u=torch.tensor(x).float();q=x[:,84:91];target=x[:,8:15]
    clamp=lambda x:np.clip(x,LO.numpy()[:7],HI.numpy()[:7])
    dist=np.linalg.norm(q-clamp(q),axis=1)
    step=np.linalg.norm(target-q,axis=1);limited=x[:,80]==1
    large=limited&(step>.06001)
    bad=dist>.00001
    actual=np.max(abs(target-clamp(target)))
    if a!='dp':
        cmd=command(u[:,100:108],u[:,:8],u[:,84:92],LO,HI,u[:,80].bool())
        err=float((cmd-u[:,8:16]).abs().max())
        assert err<1.e-6 and actual<1.e-6
    else:err=None
    return dict(phase=r['phase'],episode=r['episode'],seed=r['seed'],n=len(x),
                ctrl_oob=float(actual),max_rebuild_err=err,max_state_violation_rad=float(dist.max()),
                state_violation_frames=int(bad.sum()),target_step_max_limited=float(step[limited].max(initial=0.)),
                target_step_over=int(large.sum()),step_over_state_inside=int((large&~bad).sum()),
                physically_infeasible=int((limited&(dist>.06001)).sum()),
                first_state_oob=int(np.argmax(bad)) if bad.any() else None,
                peak=r['peak'],hand_peak=float(h.max()),success=r['success'],safe=r['safe'],
                sha=digest(path))

def main():
    rows=[];summ=[]
    for t in SCENES:
        for i in (0,1,2):
            if t=='close_drawer' and i==2:continue
            for a in ARMS:
                d=ROOT/f'seed{i}'/t/a
                if not (d/'episodes.jsonl').exists():continue
                recs=lines(d/'episodes.jsonl')
                if len(recs)!=ARMS[a].train+EVAL:continue
                for r in recs:rows.append(dict(task=t,arm=a,rep=i,**check_episode(d,r,a)))
                ev=[r for r in recs if r['phase']=='eval']
                summ.append(dict(task=t,arm=a,rep=i,validated=(d/'complete.json').exists(),
                    train=ARMS[a].train,eval=len(ev),safe=sum(r['safe'] for r in ev),
                    success=sum(r['success'] for r in ev),exceed=sum(r['exceed'] for r in ev),
                    zero_contact=sum(r['zero_tip_success'] for r in ev),
                    peak=max(r['peak'] for r in ev),hand_peak=max(r['hand_peak'] for r in ev)))
    table(ROOT/'evaluation/limits_all_attempts.csv',rows)
    table(ROOT/'evaluation/all_attempts.csv',summ)
    bad=[r for r in rows if r['target_step_over'] or r['state_violation_frames']]
    table(ROOT/'evaluation/limit_incidents.csv',bad)
    print(len(rows),'checked',len(bad),'flagged')
    for r in bad:print(r)
if __name__=='__main__':main()
