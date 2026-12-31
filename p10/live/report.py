"""Summarise all layouts without treating multiple branches as independent samples."""
from p10.live.setup import *
from p10.dev.check import publish,csvtext
from collections import Counter
from statistics import median
import csv,math,json
NAMES={'guide':'公共初值','repeat':'初值复跑','plus4':'正向 4 帧','minus4':'反向 4 帧',
       'plus12':'正向 12 帧','minus12':'反向 12 帧','aim':'跟进 ≤36 帧'}
LABELS={'close_drawer':'关抽屉','press':'按按钮'}
BOOLEANS='success exceed safe palm_over target tip_target fixture distractor non_target pair_ok eligible valid reached changed before_over'.split()
SYMBOLS='task layer arm kind sha control_sha'.split()
INTEGER='rep episode seed steps plans first first_change contact first_over held at_limit weight_updates common_plans live_plans'.split()
def parse(d):
    def cast(k,v):
        if v=='':return None
        if k in BOOLEANS:
            assert v in ('True','False')
            return v=='True'
        if k in SYMBOLS:return v
        if k in INTEGER:return int(v)
        x=float(v);assert math.isfinite(x)
        return x
    with (d/'episodes.csv').open() as f:
        return [{k:cast(k,v) for k,v in r.items()} for r in csv.DictReader(f)]
def exact(w,l):
    return min(1.,2*sum(math.comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))
def pair(xs,ys,stat):
    assert [r['seed'] for r in xs]==[r['seed'] for r in ys]
    diff=[int(r[stat])-int(y[stat]) for r,y in zip(xs,ys)]
    return diff.count(1),diff.count(-1)
def summarise(data,meta):
    totals=[];paired=[];cases=[];potential=[]
    for t in meta['layouts']:
        positions=[item for group in meta['layouts'][t] for item in group]
        n=len(positions)
        arms=meta['design']['arms']
        tab={(r['seed'],r['arm']):r for r in data if r['task']==t}
        assert len(tab)==sum(r['task']==t for r in data)==len(arms)*n
        for z in positions:
            arms_here=[tab[z['seed'],arm] for arm in arms]
            ref,repeat,*alt=arms_here
            assert ref['layer']==z['layer'] and ref['first']==repeat['first']
            danger=ref['valid'] and repeat['valid'] and ref['exceed'] and repeat['exceed']
            failed=ref['valid'] and repeat['valid'] and not (ref['exceed'] or repeat['exceed'] or ref['success'] or repeat['success'])
            def works(r):
                if not (r['eligible'] and r['changed']):return False
                if danger:return r['first_change']<=min(ref['first_over'],repeat['first_over'])
                return failed
            winners=[r['arm'] for r in alt if works(r)]
            stable=ref['eligible'] and repeat['eligible']
            kind='risk' if danger else 'failure' if failed else 'clean' if stable else 'ambiguous'
            cases.append(dict(task=t,seed=z['seed'],layer=z['layer'],rep=ref['rep'],episode=ref['episode'],
                kind=ref['kind'],first=ref['first'],outcome=kind,ref_safe=ref['safe'],repeat_safe=repeat['safe'],
                ref_F=ref['peak'],repeat_F=repeat['peak'],ref_held=ref['held'],repeat_held=repeat['held'],
                over_time=ref['first_over'],repeat_time=repeat['first_over'],
                early=bool(danger and 0<=ref['first']<=min(ref['first_over'],repeat['first_over'])),
                any_safe=any(r['safe'] for r in [ref]+alt),any_eligible=any(r['eligible'] for r in [ref]+alt),
                new_risk=' '.join(r['arm'] for r in alt if r['exceed'] and not ref['exceed'] and not repeat['exceed']),
                damage=' '.join(r['arm'] for r in alt if stable and not r['eligible']),
                rescued=bool(winners),choice=winners[0] if winners else '',all_choices=' '.join(winners)))
        blocks=['all']+['rep'+str(i) for i in range(len(meta['layouts'][t]))]
        blocks+=['layout_'+k for k in sorted({p['layer'] for p in positions})]
        blocks+=['trigger_'+k for k in sorted({r['kind'] for r in tab.values()})]
        for block in blocks:
            def keep(p):
                ref=tab[p['seed'],'guide']
                return block in ['all','rep'+str(ref['rep']),'layout_'+p['layer'],'trigger_'+ref['kind']]
            seq=[p['seed'] for p in positions if keep(p)]
            if not seq:continue
            for a in arms:
                g=[tab[s,a] for s in seq]
                def avg(k):return sum(r[k] for r in g)/len(g)
                def mid(k):
                    v=[r[k] for r in g if r['changed'] and r[k]!=None]
                    return median(v) if v else None
                c={k:sum(int(r[k]) for r in g) for k in ('changed','success','exceed','safe','palm_over','eligible','target','tip_target','non_target','fixture','distractor','valid','reached')}
                totals.append(dict(task=t,block=block,arm=a,n=len(g),**c,peak_mean_N=avg('peak'),
                    peak_max_N=max(r['peak'] for r in g),max_hand_N=max(r['hand_peak'] for r in g),
                    work_J=avg('work'),estimated_J=avg('energy'),steps=avg('steps'),
                    project_mm=mid('project_mm'),extra12_mm=mid('extra12_mm'),
                    above_limit=sum(r['at_limit']>0 for r in g)))
                for control in ('guide','repeat'):
                    if a==control:continue
                    ref=[tab[k,control] for k in seq]
                    p=dict(task=t,block=block,arm=a,control=control,n=len(seq))
                    for field in ('success','exceed','safe','palm_over','eligible'):
                        w,l=pair(g,ref,field)
                        p[field+'_new']=w;p[field+'_lost']=l
                        p[field+'_p2']=exact(w,l)
                    paired.append(p)
        q=[r for r in cases if r['task']==t]
        count=Counter(r['outcome'] for r in q)
        potential.append(dict(task=t,n=len(q),triggered=sum(r['first']>=0 for r in q),
            flips=sum(r['ref_safe']!=r['repeat_safe'] for r in q),
            risk=count['risk'],early=sum(r['early'] for r in q),failure=count['failure'],
            clean=count['clean'],ambiguous=count['ambiguous'],
            risk_rescue=sum(r['rescued'] and r['outcome']=='risk' for r in q),
            task_rescue=sum(r['rescued'] and r['outcome']=='failure' for r in q),
            damage=sum(bool(r['damage']) for r in q),new_risk=sum(bool(r['new_risk']) for r in q),
            oracle_safe=sum(r['any_safe'] for r in q),oracle_eligible=sum(r['any_eligible'] for r in q)))
    return totals,paired,cases,potential

def main(d,check=False):
    meta=load(d)
    data=parse(d)
    assert len(data)==sum(j['n'] for j in meta['jobs'])
    assert all(not r['weight_updates'] for r in data)
    totals,paired,cases,potential=summarise(data,meta)
    for name,x in [('totals',totals),('paired',paired),('cases',cases),('potential',potential)]:
        publish(d/(name+'.csv'),csvtext(x),check)
    doc=['# P10-A · '+('接口测试，排除于证据' if meta['design']['test'] else '独立训练布局的同状态分支试验'),'',
          '这里比较动作的物理效果。所有分支执行 P9 冻结视觉 DP 与未训练的公共残差初值。只有触发当帧起的动作可不同，此后的视觉规划使用各自的相机。初值复跑用于估计重规划带来的波动。全程无训练更新。分层位置的分数不能代表普通位置上的算法表现。','',
          '[锁定方案](plan.md) · [布局与摘要](frozen.json) · [逐回合](episodes.csv) · [分层统计](totals.csv) · [全部配对](paired.csv) · [逐位置救回与损失](cases.csv)','',
          '安全成功要求完成原任务，且整个回合的指尖合力峰值大于 0 且不超过 10 N。补充列「复核合规」还要求指尖接触目标、接触记录及关节状态通过检查，按钮掌部未超筛查线。非目标触碰另列。能耗为未标定的每回合估算电耗，功为正机械功，单位 J，均含失败。','']
    for p in potential:
        t=p['task']
        print(t,p,flush=True)
        doc += ['## '+LABELS[t],'',f"共 {p['n']} 个位置。触发 {p['triggered']} 个，初值与复跑的安全成功判定有 {p['flips']} 个不同。分母按独立布局计。",'',
                 '|动作|实际改动|完成|超限|安全成功|安全新增 / 丢失¹|掌部超线|复核合规|非目标触碰|电耗 / 功|',
                 '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in totals:
            if r['block']!='all' or r['task']!=t:continue
            a=r['arm']
            q=next((s for s in paired if s['task']==t and s['arm']==a and s['control']=='guide' and s['block']=='all'),None)
            diff=f"{q['safe_new']} / {q['safe_lost']}" if q else '—'
            doc.append(f"|{NAMES[a]}|{r['changed']}|{r['success']}|{r['exceed']}|{r['safe']}|{diff}|{r['palm_over'] if t=='press' else '—'}|{r['eligible']}|{r['non_target']}|{r['estimated_J']:.2f} / {r['work_J']:.2f}|")
        doc+=['','¹ 相对公共初值的安全成功变化。以初值复跑为对照的配对结果也保留在表格文件中。','',
              f"两次初值都超限的布局有 {p['risk']} 个，其中 {p['early']} 个在第一次超限观测前触发。至少一支实际干预后复核合规的有 {p['risk_rescue']} 个。另有 {p['failure']} 个布局两次初值都未超限且未完成，其中 {p['task_rescue']} 个有合规恢复分支。后续独立复现前均只算候选。",'',
              f"两次初值都复核合规的 {p['clean']} 个布局中，有 {p['damage']} 个至少被一个动作破坏。两次初值均未指尖超限而某一动作新增超限的有 {p['new_risk']} 个。若事后逐位置选择最优动作，含公共初值、不含复跑，安全成功上界为 {p['oracle_safe']}/{p['n']}。该上界用到了未来信息和渲染波动，不能部署。",'']
    doc+=['## 数据边界','',
          '全部回合在 LabUtopia 原有时限内完成或终止。动作改动以实际运行且七关节差向量范数超过 10⁻⁶ rad 为准。独立分析重算初值、动作、分叉前状态、控制限制、连续 60 帧保持、指尖与掌部载荷、接触对象、功和电耗。一次布局上的多个分支不增加样本数。复跑只在触发后独立渲染。P10-A 的结论不能用于启动大轮数训练。','']
    publish(d/'README.md','\n'.join(doc),check)
    out=dict(version=d.name,formal=False,training=False,n=len(data),scope='software' if meta['design']['test'] else 'development',
             records={f:digest(d/f) for f in ('episodes.csv','totals.csv','paired.csv','cases.csv','potential.csv','frozen.json','README.md')})
    fixed(d/'verified.json',out,not check)

if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    main(directory(sys.argv[1]),'--verify' in sys.argv)
