"""Generate fixed, train-only geometries and select a fixed comparison before launch."""
from p10.live.setup import (TOP, U, ROOT, SCENES, REPS, EVAL, TAG,
    read, load, check_codes, hard, previous, geometry, seed_at, training, digest, fixed, path)
from pathlib import Path
from p10.a3.actions import MODES, BASE, VERSION
from p10.live import report
from p10.dev.check import csvtext
from p10.follow.setup import select
from functools import lru_cache
from fractions import Fraction
import sys, csv
D=Path(__file__).resolve().parent
LINK={'confirmInterface':'interface','confirmPanel':'panel'}
TASKS=('close_drawer','press')
N={'close_drawer':dict(ordinary=2,deep=6,lip=4,end=5,fast=1),
    'press':dict(ordinary=2,tip=12,rim=7,side=7,near=4)}
START={'close_drawer':(17000000,18000000),'press':(19000000,20000000)}
def directory(name):
    assert name in (*LINK,*LINK.values())
    return D/'results'/name

def subset(t,k,e):
    x,y,z=(e[u] for u in 'xyz')
    if k=='ordinary':return True
    if t=='close_drawer':
        return {'deep':.7715<=x<.7733 and .036<=y<.045,
                'lip':.7733<=x<.7765 and .036<=y<.045,
                'end':.775<=x<.779 and -.0045<=y<.008,
                'fast':.680<=x<.710 and -.050<=y<-.035}[k]
    return {'tip':.033<=y<.040 and 1.166<=z<1.175,
            'rim':.033<=y<.040 and 1.155<=z<1.166,
            'side':-.225<=y<-.188 and 1.192<=z<1.2,
            'near':-.049<=y<-.021 and 1.19<=z<1.2}[k]

@lru_cache(maxsize=2)
def generate(test):
    assert set(TASKS)==set(SCENES)
    groups={t:[] for t in TASKS}
    avoid=set()
    for t in TASKS:
        for i in REPS:
            avoid.update(training(t,i))
            avoid.update(seed_at(i,0,j,t) for j in range(EVAL))
            avoid.update(e['seed'] for e in hard(t,i)+previous(t,i))
        avoid.update(e['seed'] for e in read(TOP/'dev/windows'/t/'windows.json'))
    for f in TOP.glob('*/frozen.json'):
        m=read(f)
        if m.get('tag')!=TAG:continue
        avoid.update(e['seed'] for gs in m['layouts'].values() for group in gs for e in group)
    for t in TASKS:
        for i in ((0,) if test else REPS):
            cases=[]
            base=(16200000+100000*TASKS.index(t)) if test else START[t][i]
            order=['ordinary','deep' if t==TASKS[0] else 'tip'] if test else [
                k for j in range(max(N[t].values())) for k,v in N[t].items() if j<v]
            s=base
            for k in order:
                while True:
                    assert s<base+900000
                    e=geometry(t,s)
                    s+=1
                    if subset(t,k,e):break
                assert e['seed'] not in avoid
                avoid.add(e['seed'])
                cases.append(dict(**e,layer=k))
            groups[t].append(cases)
    return groups

def scores(t,tables):
    ranking=[]
    for j,(a,name) in enumerate(MODES[t].items()):
        rows=[];worst=None
        for label,tab in tables:
            seeds=[s for (s,b),r in tab.items() if b=='guide' and r['task']==t]
            g=[tab[s,'guide'] for s in seeds]
            r=[tab[s,'repeat'] for s in seeds]
            f=[tab[s,name] for s in seeds]
            assert len(set(seeds))==len(seeds)>0 and all(x['valid'] for x in g+r+f)
            gain=sum(y['eligible']-x['eligible'] for x,y in zip(g,f))
            delta=Fraction(gain,len(seeds))
            if worst is None or delta<worst:worst=delta
            rows.append(dict(source=label,n=len(seeds),eligible=sum(x['eligible'] for x in f),gain=gain,
              new=sum(bool(c[k] and not b[k] and not h[k]) for k in ('exceed','palm_over') for b,h,c in zip(g,r,f)),
              damage=sum(b['eligible'] and h['eligible'] and not c['eligible'] for b,h,c in zip(g,r,f)),
              exceed=sum(x['exceed'] for x in f)))
        tot=lambda k:sum(x[k] for x in rows)
        key=(bool(tot('new')),tot('damage'),-worst,-tot('eligible'),tot('exceed'),j)
        ranking.append((key,dict(arm=a,probe=name,results=rows)))
    return [q for k,q in sorted(ranking)]

def sources(paths):
    return {str(f.resolve().relative_to(U.parent)):digest(f) for f in paths}

def check_records(d):
    v=read(d/'verified.json')
    assert not v['training'] and not v['formal']
    for k,h in v['records'].items():assert digest(d/k)==h,k
    return v

def design(test):
    m=load(TOP/'extend2');check_codes(m)
    assert read(ROOT/'manifest.json')['tag']==digest(ROOT/'collection.json')
    assert not read(TOP/'decisionFinal/decision.json')['P10_B_physical_threshold']
    for k,h in read(ROOT/'collection.json')['files'].items():assert digest(U.parent/k)==h
    inputs=[D/f for f in ('__init__.py','actions.py','worker.sh','launch.py','replay.py','preflight.py',
         'queries.csv','controller.py','setup.py','run.py','plan.md','verify.py','independent.py','execute.sh')]
    inputs.extend(TOP/'repair'/x for x in ('motion.py','stages.py','analyze.py','setup.py','early_plan.md'))
    inputs.extend(TOP/'follow'/x for x in ('setup.py','verify.py','launch.py'))
    inputs.extend([TOP/'independent.py',TOP/'report_plan.md',TOP/'decisionFinal/decision.json',
                   TOP/'extend2/frozen.json',U/'P10_ROUTE.md',U/'p7/challenge/scenes.py',
                   U/'p6/geometry/signals.py',U/'p5/repair/geometry.py'])
    ranking={}
    if test:
        main={t:'early' for t in TASKS}
    else:
        from p10.repair.analyze import checked
        tables=[]
        for name in ('diag05','diag06'):
            g=TOP/'repair/results'/name
            cfg,tab=checked(name)
            assert cfg['code']=='stages' and cfg['version']=='diag2'
            tables.append((name,tab))
            inputs.extend(g/f for f in ('frozen.json','verified.json','episodes.csv','reconstructed.csv','summary.csv'))
        for t in TASKS:ranking[t]=scores(t,tables)
        main={t:ranking[t][0]['arm'] for t in TASKS}
        for name in ('interface','confirmInterface'):
            interface=directory(name)
            assert check_records(interface)['scope']=='software'
            inputs.append(interface/'verified.json')
        inputs.append(directory('confirmInterface')/'review.json')
    src={**m['source'],**sources(inputs)}
    arms=list(BASE)+list(MODES['press'])
    decisions={t:list(BASE[:2])+[main[t]]+[a for a in MODES[t] if a!=main[t]]+list(BASE[2:]) for t in TASKS}
    assert all(sorted(arr)==sorted(arms) for arr in decisions.values())
    spec=dict(stage='P10-A',version=VERSION,training=0,test=test,arms=arms,
               fixed=main,priority=decisions,diagnosis=ranking)
    return spec,src

def build(d,make=False):
    assert __debug__ and d==directory(d.name)
    if d.name in LINK:return prepare(d,make=make)
    test=d.name=='interface'
    layouts=generate(test)
    spec,src=design(test)
    jobs=[]
    for i in range(len(layouts[TASKS[0]])):
        for t in TASKS[::-1] if i else TASKS:
            arms=spec['arms']
            if i:arms=arms[:1]+list(reversed(arms[1:]))
            for a in arms:jobs.append(dict(task=t,rep=i,arm=a,n=len(layouts[t][i])))
    assert sum(g['n'] for g in jobs)==(52 if test else 1300)
    m=dict(tag=TAG,version=d.name,learning=False,gate=False,scope='train-only',jobs=jobs,source=src,
        design=spec,layouts=layouts)
    if make:d.mkdir(parents=True,exist_ok=True)
    fixed(d/'frozen.json',m,make)
    return m

def grouped(m,data):
    out=[[] for _ in range(4)]
    for t,gs in m['layouts'].items():
        spec=dict(m['design'],arms=m['design']['priority'][t])
        single=dict(m,design=spec,layouts={t:gs})
        values=report.summarise([r for r in data if r['task']==t],single)
        for acc,items in zip(out,values,strict=True):acc.extend(items)
    return out

def prepare(d,make=False):
    parent=directory(LINK[d.name])
    m=load(parent);check_codes(m);v=check_records(parent)
    assert v['scope']==('software' if m['design']['test'] else 'all-paired')
    data=report.parse(parent)
    rows=grouped(m,data)[2]
    assert csvtext(rows)==(parent/'cases.csv').read_text()
    layouts=select(m,data,rows)
    jobs=[]
    for t,groups in layouts.items():
        for i,group in enumerate(groups):
            if group:
                for a in (['guide','chosen'] if not i else ['chosen','guide']):
                    jobs.append(dict(task=t,rep=i,arm=a,n=len(group)))
    files=[parent/x for x in ('verified.json','frozen.json','cases.csv','episodes.csv')]
    spec=dict(m['design'],arms=['guide','chosen'])
    obj=dict(tag='matched-confirmation',learning=False,gate=False,parent=parent.name,
        version=d.name,source={**m['source'],**sources(files)},design=spec,jobs=jobs,layouts=layouts)
    if make:d.mkdir(parents=True,exist_ok=True)
    fixed(d/'frozen.json',obj,make)
    return obj

if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    if sys.argv[1]=='layout':
        for test in [True,False]:
            for t,gs in generate(test).items():
                print(t,[(g[0]['seed'],g[-1]['seed'],len(g)) for g in gs])
    else:
        d=directory(sys.argv[1]);m=build(d,'--freeze' in sys.argv)
        print(d.name,m['design']['fixed'],sum(j['n'] for j in m['jobs']),digest(d/'frozen.json'))
