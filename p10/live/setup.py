"""Immutable prospective layout lists for simulation experiments, not tests or RL."""
from pathlib import Path
from p1.report import read,lines
from p9.protocol import (SCENES,REPS,ROOT,U,HERE,LAB,EVAL,DT,LIMIT,weights,digest,dump,
    hard,geometry,seed_at,training,atomic,verify_xyz)
from p9.post.crossover.setup import compare_model,starts as previous
from p9.analysis import load_ck
from p9.batch import initial
from p10.pulses import TESTS
import sys,os,torch,random

CODE=Path(__file__).resolve().parent
TOP=CODE.parent
BASIC=('guide','repeat')+TESTS
TAG='P10A-paired'
def directory(study):
    assert study.isalnum() and study.startswith(('pilot','panel','test','extend','confirm'))
    return TOP/study

def subset(t,layer,g):
    x,y,z=[g[k] for k in ('x','y','z')]
    if layer=='ordinary':return True
    if t=='close_drawer':
        return {'lip':x>=.755 and .022<=y<=.048,'late':x>=.767 and -.032<=y<.018,
                'corner':x>=.769 and .023<=y<=.046,'right':x>=.769 and -.05<=y<-.032}[layer]
    return {'top':y>=-.060 and z>=1.165,'low':y>=-.060 and z<1.055,
            'side':y<-.06 and z>=1.17,'dwell':y>=-.060 and 1.08<=z<1.165,
            'rim':-.026<=y<=.023 and 1.155<=z<=1.184}[layer]

def starts(t,base,quotas):
    out=[]
    i=base
    slots=[k for j in range(max(quotas.values())) for k,v in quotas.items() if j<v]
    for k in slots:
        while i<base+80000:
            g=geometry(t,i)
            i+=1
            if subset(t,k,g):
                out.append(dict(**g,layer=k))
                break
    assert len(out)==len(slots)
    return out

def path(d,t,i,a):
    assert i in REPS and t in SCENES and a.replace('_','').isalnum()
    return d/t/f'seed{i}'/a

def fixed(p,obj,make):
    if make and not p.exists():dump(p,obj)
    assert read(p)==obj,p
    return digest(p)

def check_codes(manifest):
    for file,h in manifest['source'].items():
        assert digest(U.parent/file)==h,file

def build(d,make=False):
    spec=read(d/'design.json')
    assert spec['stage']=='P10-A' and spec['training']==0
    assert read(ROOT/'manifest.json')['tag']==digest(ROOT/'collection.json')
    x=read(ROOT/'collection.json')
    assert all(digest(U.parent/file)==h for file,h in x['files'].items())
    files=[d/'design.json',d/'plan.md',TOP/'pulses.py',ROOT/'manifest.json',ROOT/'collection.json',
           HERE/'selection.json',TOP/'dev/frozen.json',U/'p3/actuation.py',U/'p3/incident.py',
           U/'p9/post/recovery/servo.py',U/'p9/post/response/fit.json',U/'p9/post/crossover/recheck.py',
           U/'p8/check_episode.py',U/'p9/post/crossover/setup.py',
           LAB/'controllers/inference_engines/base_inference_engine.py',LAB/'tasks/base_task.py',
           LAB/'controllers/close_controller.py',LAB/'controllers/press_controller.py',
           LAB/'controllers/base_controller.py',LAB/'tasks/press_task.py',LAB/'tasks/open_close_task.py',
           LAB/'utils/camera_utils.py',LAB/'controllers/inference_engines/local_model_inference_engine.py',CODE/'preflight.py']
    files += [CODE/p for p in ('setup.py','launch.py','worker.sh','run.py','actions.py')]
    files += [U/p for p in spec.get('inputs',[])]
    layouts={}
    seen=set()
    for t in SCENES:
        for k in ('policy.ckpt','policy.yaml','normalize.ckpt'):
            f=weights(t)/k
            assert digest(f)==read(ROOT/'manifest.json')['inputs'][str(f.relative_to(U))]
            files.append(f)
        for r in REPS:
            seen.update(training(t,r))
            seen.update(seed_at(r,0,j,t) for j in range(EVAL))
            for g in hard(t,r)+previous(t,r):seen.add(g['seed'])
        seen.update(x['seed'] for x in read(TOP/'dev/windows'/t/'windows.json'))
    others=set()
    for f in TOP.glob('*/frozen.json'):
        if f.parent in (d,TOP/'dev'):continue
        m=read(f)
        if m.get('tag')!=TAG:continue
        for tasks in m['layouts'].values():
            for group in tasks:
                others.update(c['seed'] for c in group)
    jobs=[]
    used=set()
    for t,settings in spec['tasks'].items():
        assert t in SCENES
        layouts[t]=[]
        for i,group in enumerate(settings):
            assert i in REPS and group['base']>=14000000
            cases=starts(t,group['base'],group['quotas'])
            for item in cases:
                s=item['seed']
                assert s not in seen|others|used,s
                used.add(s)
            layouts[t].append(cases)
    for i in REPS:
        tasks=list(layouts)
        if i:tasks.reverse()
        for t in tasks:
            if len(layouts[t])<=i:continue
            arms=spec['arms']
            assert arms[0]=='guide' and 'repeat' in arms and all(k in arms for k in TESTS)
            if i:arms=arms[:1]+list(reversed(arms[1:]))
            for a in arms:
                jobs.append(dict(task=t,rep=i,arm=a,n=len(layouts[t][i])))
    frozen=dict(tag=TAG,version=d.name,learning=False,gate=False,scope='train-only',jobs=jobs,
          source={str(f.resolve().relative_to(U.parent)):digest(f) for f in files},design=spec,layouts=layouts)
    fixed(d/'frozen.json',frozen,make)
    return frozen

def load(d):
    meta=read(d/'frozen.json')
    assert meta['tag']==TAG and not meta['learning'] and not meta['gate']
    assert meta['version']==d.name
    return meta

if __name__=='__main__':
    d=directory(sys.argv[1])
    f=build(d,'--freeze' in sys.argv)
    print(d.name,len(f['jobs']),'jobs',sum(a['n'] for a in f['jobs']),'episodes',digest(d/'frozen.json'))
