"""Precommit the layouts and candidate before seeing any new outcomes."""
from pathlib import Path
from p1.report import read,lines
from p9.protocol import (SCENES,REPS,ROOT,U,HERE,LAB,EVAL,DT,LIMIT,weights,digest,dump,
    hard,geometry,seed_at,training,folder,atomic)
from p9.post.final_check import rows
from p9.post.recovery.servo import EXTRA
from p9.analysis import load_ck
from p9.batch import initial
import sys,os,torch

D=Path(__file__).resolve().parent
R=D.parent/'recovery'
ARMS=('guide','repeat','candidate')
EPS=1.e-6
def jobs():
    return [(i,a) for i in REPS for a in (ARMS if i==0 else ('guide','candidate','repeat'))]

def path(t,i,arm):
    assert t in SCENES and i in REPS and arm in ARMS
    return D/t/f'seed{i}'/arm

def starts(t,i):
    assert t in SCENES and i in REPS
    out=[]
    s=12674000+i*100000
    while len(out)<EVAL:
        g=geometry(t,s)
        if g['eligible']:out.append(g)
        s+=1
    return out

def select(t):
    decision=read(R/(t+'_decision.json'))
    assert decision['source']==digest(R/'frozen.json') and not decision['long_training']
    q=rows(R/(t+'_criteria.csv'))
    selected=[x for x in q if x['qualifies']=='True']
    assert [x['option'] for x in selected]==decision['passed']
    assert all(x['option'] in EXTRA for x in selected)
    if not selected:return None
    if t=='close_drawer':
        assert decision['passed']==['advance']
        return 'advance'
    return max(selected,key=lambda x:tuple(int(x[k]) for k in
                  ('enter','dwell_safe','near_clean','near_safe')))['option']

def freeze(t,make=False):
    choice=select(t)
    assert choice is not None
    other=read(R/'frozen.json')
    assert all(digest(U/f)==h for f,h in other['inputs'].items())
    origin=read(ROOT/'collection.json')
    assert digest(ROOT/'collection.json')==read(ROOT/'manifest.json')['tag']
    assert all(digest(U.parent/f)==h for f,h in origin['files'].items())
    files=[D/f for f in ('setup.py','plan.md','launch.py','evaluate.py','worker.sh','run.py')]
    files.extend([R/'frozen.json',R/(t+'_criteria.csv'),R/(t+'_decision.json'),
            ROOT/'manifest.json',ROOT/'collection.json',HERE/'selection.json',U/'p3/incident.py',U/'p3/actuation.py',
            LAB/'controllers/inference_engines/base_inference_engine.py',LAB/'tasks/base_task.py',
            LAB/'controllers/close_controller.py',LAB/'controllers/press_controller.py'])
    for fname in ('policy.ckpt','policy.yaml','normalize.ckpt'):
        p=weights(t)/fname
        assert digest(p)==read(ROOT/'manifest.json')['inputs'][str(p.relative_to(U))]
        files.append(p)
    layouts=[starts(t,i) for i in REPS]
    new={x['seed'] for g in layouts for x in g}
    seeds=set()
    for scene in SCENES:
        seeds.update(r['seed'] for r in read(R/'windows'/scene/'windows.json'))
        for i in REPS:
            seeds.update(training(scene,i))
            seeds.update(seed_at(i,0,j,scene) for j in range(EVAL))
            seeds.update(x['seed'] for x in hard(scene,i))
    assert len(new)==48 and not new&seeds and EVAL==24
    spec=dict(task=t,method=choice,original='P9 physical initialization',learning=False,gate=False,
           training_updates=0,n=48,branches=144,threshold=EPS,layouts=layouts,jobs=list(map(list,jobs())),
           files={str(f.relative_to(U.parent)):digest(f) for f in files})
    target=D/t/'frozen.json'
    if make and not target.exists():
        target.parent.mkdir(exist_ok=True)
        dump(target,spec)
    assert read(target)==spec
    return digest(target)


def compare_model(state,p):
    assert state['n_updates']==p.n_updates==0
    for name in ('actor','value','cost'):
        assert all(torch.equal(state[name][k],v) for k,v in getattr(p,name).state_dict().items())


if __name__=='__main__':
    t=sys.argv[1]
    assert t in SCENES
    if select(t):
        print(t,select(t),freeze(t,'--freeze' in sys.argv))
    else:
        print(t,'ineligible')
