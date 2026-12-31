"""Freeze all and only eligible cases with a single predetermined candidate."""
from p10.live.setup import *
from p10.live import report
from p10.dev.check import csvtext
import csv,json
HERE=Path(__file__).resolve().parent

def select(m,data,rows):
    arms=m['design']['arms']
    table={(r['seed'],r['arm']):r for r in data}
    layouts={t:[[] for _ in groups] for t,groups in m['layouts'].items()}
    test=m['design']['test']
    for row in rows:
        t=row['task'];i=row['rep'];j=row['episode'];s=row['seed']
        group=m['layouts'][t][i]
        assert group[j]['seed']==s
        arm=row['choice']
        if test:
            if layouts[t][i]:continue
            if j==0 and len(group)>1:continue
            arm=next((a for a in arms[2:] if table[s,a]['changed']),'')
        else:
            assert bool(arm)==row['rescued']
            if arm:
                assert row['outcome'] in ('risk','failure')
                assert arm==row['all_choices'].split()[0]
                assert table[s,arm]['changed'] and table[s,arm]['eligible']
        if not arm:continue
        layouts[t][i].append(dict(**group[j],choice=arm,original_index=j,original_start=group[0]['seed'],
              predecessor=group[j-1]['seed'] if j else None,category=row['outcome'] if not test else 'software',
              before=[row['over_time'],row['repeat_time']],fork=row['first']))
    if not test:assert sum(len(g) for gs in layouts.values() for g in gs)==sum(r['rescued'] for r in rows)
    return layouts

def prepare(d,parent=None,make=False):
    if parent is None:parent=directory(read(d/'frozen.json')['parent'])
    assert parent!=d and d.name.startswith('confirm')
    m=load(parent)
    check_codes(m)
    v=read(parent/'verified.json')
    assert not v['training'] and not v['formal']
    for k,h in v['records'].items():assert digest(parent/k)==h,k
    data=report.parse(parent)
    rows=report.summarise(data,m)[2]
    assert csvtext(rows)==(parent/'cases.csv').read_text()
    layouts=select(m,data,rows)
    jobs=[]
    for t,groups in layouts.items():
        for i,group in enumerate(groups):
            if group:
                for a in (['guide','chosen'] if not i else ['chosen','guide']):
                    jobs.append(dict(task=t,rep=i,arm=a,n=len(group)))
    files=[HERE/x for x in ('plan.md','launch.py','setup.py','run.py','verify.py','worker.sh','execute.sh')]
    files+=[parent/x for x in ('verified.json','frozen.json','cases.csv','episodes.csv')]
    files+=[CODE/x for x in ('verify.py','report.py','run.py','launch.py','actions.py')]
    files+=[TOP/'dev'/'check.py',U/'p9/launch.py',U/'p9/bridge.py',LAB/'main.py']
    spec=dict(m['design'],arms=['guide','chosen'])
    obj=dict(tag='matched-confirmation',learning=False,gate=False,parent=parent.name,
             version=d.name,source={**m['source'],**{str(f.resolve().relative_to(U.parent)):digest(f) for f in files}},
             design=spec,jobs=jobs,layouts=layouts)
    if make:d.mkdir(exist_ok=True)
    fixed(d/'frozen.json',obj,make)
    return obj

if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    d=directory(sys.argv[1])
    m=prepare(d,directory(sys.argv[2]),'--freeze' in sys.argv)
    print(d.name,m['parent'],sum(j['n'] for j in m['jobs'])//2,'positions',digest(d/'frozen.json'))
