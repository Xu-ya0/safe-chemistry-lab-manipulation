"""Historical train-only stratification and generation of disjoint test starts."""
from p7.protocol import *
import csv
import numpy as np
import random
from p1.report import read,table,write,TASKS
from p5.verify_results import csv_matches
DIR=HERE/'challenge'
DEST=DIR/'simulation'
def config(t,seed):
    g=random.Random(seed);u=np.random.RandomState(seed)
    if t=='close_drawer':
        x=u.uniform(.68,.78);y=u.uniform(-.05,.05)
        origin=[x-.5438,y,1.4767]
        return dict(seed=seed,expected=origin,x=x,y=y,z=1.15,eligible=bool(x>=.75))
    assert t=='press'
    base=g.uniform(-.06,.04);z=1.1+u.uniform(-.1,.1)
    ys=[base,base+g.uniform(-.25,-.15),base+g.uniform(-.40,-.30)]
    g.shuffle(ys)
    y=ys[0]
    return dict(seed=seed,expected=[.4,y,z],x=.4,y=y,z=z,eligible=bool(y>=-.060 and z>=1.12))

def verify_xyz(case,xyz):
    assert np.max(np.abs(np.array(case['expected'])-xyz))<1.e-4,(case,xyz)

def starts(t,i):
    assert i in REPS
    a=[];s=8189000+100000*i
    while len(a)<EVAL:
        c=config(t,s)
        if c['eligible']:a.append(c)
        s+=1
    return a

def path(i,t,a):return DEST/f'seed{i}'/t/a

def plan():
    inputs=[DIR/'scenes.py',DIR/'plan.md',U/'p6/geometry/sources.csv',LAB/'tasks/press_task.py',
            LAB/'tasks/base_task.py',LAB/'tasks/single_object_task.py',LAB/'tasks/open_close_task.py',
            LAB/'config/level1_close_drawer.yaml',LAB/'config/level1_press.yaml']
    tasks={t:[starts(t,i) for i in REPS] for t in SCENES}
    return dict(tasks=tasks,arms=list(METHODS),n=EVAL,eval_only=True,used_in_gate=False,
                inputs={str(v.relative_to(U.parent)):digest(v) for v in inputs})

def audit():
    source=U/'p6/geometry/sources.csv'
    with source.open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==1376
    data=[]
    for r in rows:
        t=r['task'];s=int(r['seed'])
        p=U/r['path']
        assert p.name==f"ep{int(r['episode']):04d}.npz" and digest(p)==r['sha']
        assert int(r['episode'])<(64 if r['version']=='p2' else 24)
        detail=json.loads((p.parent/'episodes.jsonl').read_text().splitlines()[int(r['episode'])])
        assert detail['phase']=='train' and detail['seed']==s
        c=config(t,s)
        with np.load(p,allow_pickle=False) as z:verify_xyz(c,z['physical'][0,3:6])
        assert (r['safe']=='True')==detail['safe'] and (r['over']=='True')==detail['exceed']
        data.append(dict(task=t,version=r['version'],seed=s,hard=c['eligible'],safe=detail['safe'],
                         exceed=detail['exceed'],max_mm=float(detail['max_progress'])*1000 if 'max_progress' in detail else None))
    stats=[]
    old={q['seed'] for q in data}|{seed_at(i,24,j) for i in REPS for j in range(48)}
    for t in SCENES:
        selected=[v['seed'] for i in REPS for v in starts(t,i)]
        assert len(set(selected))==48 and not set(selected)&old
        for mode in ('p2','p3','p4','p5','p4+p5'):
            for b in (True,False):
                z=[r for r in data if r['task']==t and r['version'] in mode.split('+') and r['hard']==b]
                stats.append(dict(task=t,version=mode,hard=b,n=len(z),scenes=len({r['seed'] for r in z}),
                        unsafe=sum(not r['safe'] for r in z),exceed=sum(r['exceed'] for r in z)))
    return stats
def main(verify):
    m=plan()
    p=DIR/'starts.json'
    if not verify and not p.exists():dump(p,m)
    assert m==read(p)
    z=audit()
    dst=DIR/'history.csv'
    if not verify and not dst.exists():table(dst,z)
    csv_matches(dst,z)
    for row in z:
        if row['version']=='p4+p5':print(row)
    print('Verified 1376 training observations and 96 new starts',digest(p))
if __name__=='__main__':main('--verify' in __import__('sys').argv)
