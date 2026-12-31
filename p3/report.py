"""Pilot-only paired report. No training data in the performance tables."""
from p3.protocol import *
from p1.report import read,lines,write,table,TZ,TASKS
from p3.analysis import verified,verify_paired
from p3.extend import allow_extra,included
import numpy as np,sys,math,torch
from datetime import datetime
from collections import defaultdict
OUT=ROOT/'evaluation'
NAMES={'ours':'Ours','pcpo':'PCPO','ppo_lag':'PPO-Lag','ablate':'同指导单头消融','dp':'冻结 DP'}
def avg(rows,k):
    a=[r[k] for r in rows if r[k] is not None]
    return float(np.mean(a)) if a else None

def summary(t,a,rows,rep):
    d=dict(task=t,arm=a,rep=rep,n=len(rows))
    for k in ('success','exceed','safe','zero_tip_success','palm_over','target_safe','clean_target_safe','measured_safe','non_target','tip_target','palm_target','fixture','distractor','pair_ok','any_over'):
        d[k]=sum(int(r[k]) for r in rows)
        d[k+'_pct']=100*d[k]/len(rows)
    for k in ('impulse','peak','energy','work','steps','hand_peak','pre_alpha','follow_alpha','mean_abs_logit','max_progress','risk_weight'):
        d[k]=avg(rows,k)
    d['pre_n']=sum(r['pre_alpha'] is not None for r in rows)
    d['follow_n']=sum(r['follow_alpha'] is not None for r in rows)
    d['peak_median']=float(np.median([r['peak'] for r in rows]))
    d['energy_per_safe']=sum(r['energy'] for r in rows)/d['safe'] if d['safe'] else None
    return d

def pair(t,a,groups):
    reps=[i for i in sorted({i for i,task,arm in groups if task==t}) if (i,t,a) in groups and (i,t,'ours') in groups]
    if not reps:return
    rng=np.random.default_rng(70719)
    changes=[];out=dict(task=t,opponent=a,reps=reps,n=EVAL*len(reps))
    for i in reps:
        left=[r for r in groups[i,t,'ours'] if r['phase']=='eval']
        right=[r for r in groups[i,t,a] if r['phase']=='eval']
        assert len(left)==len(right)==EVAL
        assert all(l['seed']==r['seed'] for l,r in zip(left,right))
        keys=['safe','success','exceed','energy','work','impulse','measured_safe','palm_over','target_safe']
        changes.append([[float(l[k])-float(r[k]) for k in keys] for l,r in zip(left,right)])
    changes=np.array(changes)
    for j,key in enumerate(keys):out[key+'_diff_sum']=float(changes[:,:,j].sum())
    z=changes[:,:,0].astype(int)
    w=int((z>0).sum());l=int((z<0).sum());v=w+l
    p=sum(math.comb(v,k) for k in range(w,v+1))/(2**v)
    two=min(1.,2*sum(math.comb(v,k) for k in range(max(w,l),v+1))/(2**v))
    boot=np.mean([r[rng.integers(0,len(r),size=(20000,len(r)))].mean(1) for r in z],axis=0)
    lower,upper=np.percentile(boot*100,[2.5,97.5])
    out.update(wins=w,losses=l,ties=z.size-w-l,net=int(z.sum()),per_rep=z.sum(1).tolist(),
        diff_pp=float(z.mean()*100),lo_pp=float(lower),hi_pp=float(upper),one_sided=p,two_sided=two)
    out['pass_vs_baseline']=bool(len(reps)==len(REPS) and np.all(z.sum(1)>0) and z.sum()>=5
                and p<=.05 and out['exceed_diff_sum']<=0 and out['success_diff_sum']>=-1)
    return out

def critic_auc(t,a,rep,rows):
    sample=[r for r in rows if r['phase']=='train' and r['episode']>=BATCH and r['onset'] is not None]
    pos=[r['risk_score'] for r in sample if r['rank_label']]
    neg=[r['risk_score'] for r in sample if not r['rank_label']]
    stats=[(1 if u>v else .5 if u==v else 0) for u in np.clip(pos,0,1) for v in np.clip(neg,0,1)]
    return dict(task=t,arm=a,rep=rep,n=len(sample),events=len(pos),pairs=len(stats),
                auc=float(np.mean(stats)) if stats else None)

def decision(stats,comparisons):
    result={}
    for t in SCENES:
        r=next((s for s in stats if s['arm']=='ours' and s['task']==t),None)
        cmp={row['opponent']:row for row in comparisons if row['task']==t}
        ready=len(cmp)==4 and all(c['n']==len(REPS)*EVAL for c in cmp.values())
        stopped=(ROOT/f'stopped_{t}.json').exists()
        good=bool(ready and all(cmp[k]['pass_vs_baseline'] for k in ['pcpo','ppo_lag']) and
                  all(cmp[k]['net']>0 for k in ['ablate','dp']) and
                  (t!='close_drawer' or r['safe_pct']>=80 and r['exceed_pct']<=12))
        result[t]=dict(ready=ready,stopped=stopped,passed=good)
    return dict(tasks=result,all_passed=all(r['passed'] for r in result.values()))
def fmt(x,n=2):return '—' if x is None else f'{x:.{n}f}'
def render(stats,reps,cmp,aucs,gate,groups):
    def rate(r,k):return f"{r[k]}（{r[k+'_pct']:.1f}%）"
    def title(r):return TASKS[r['task']]+'|'+NAMES[r['arm']]
    state='通过小规模比较条件' if gate['all_passed'] else '未通过放大训练条件'
    def header(t):
        d=gate['tasks'][t]
        if d['stopped']:return '首组落后至少 3 个，停止第二组'
        if not d['ready']:return '尚未完成'
        return '通过' if d['passed'] else '未通过'
    doc=['# Our-V1 P3 小规模闭环对比','',
         f"**{state}**。关抽屉{header('close_drawer')}，按按钮{header('press')}。仅纳入已完成并逐帧核验的组。当前 {len(groups)} 组。更新于 {datetime.now(TZ).strftime('%m 月 %d 日 %H 时 %M 分')}。",'',
         '每组学习方法独立短训 24 回合，评测 24 个新场景。原始 DP 只评测。所有评测都关闭探索和外接保护。安全成功要求完成任务，且整回合双指峰值大于零、至多 10 N。主表按各算法已完成的组统计。组数不一致时请看第二表的共同种子对比。','',
         '## 1　任务表现','','|任务|方法|评测数|成功|超限|安全成功|成功但零指尖力|各组安全成功数|',
         '|---|---|---:|---:|---:|---:|---:|---|']
    for r in stats:
        parts=[str(v['safe']) for v in reps if v['task']==r['task'] and v['arm']==r['arm']]
        doc.append(f"|{title(r)}|{r['n']}|{rate(r,'success')}|{rate(r,'exceed')}|{rate(r,'safe')}|{r['zero_tip_success']}|{' / '.join(parts)}|")
    doc+=['','## 2　同场景配对差异','',
        '每次比较只使用共同训练组的相同评测场景。胜和负指安全成功不同的回合。差值按 Ours 减去对方计算，单位为百分点。区间是分组内配对重采样 20000 次的 95% 区间。单侧精确检验按事先规定的改善方向计算，双侧值一并报告。区间只反映本轮场景波动，单组或两组训练尚不足以证明跨训练种子的稳定性。','',
        '|任务|对方|配对数|胜 / 负 / 平|分组净胜|差值|95% 区间|单侧 p|双侧 p|任务成功差（次）|超限差（次）|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in cmp:
        parts=' / '.join(f"{i:+d}" for i in v['per_rep'])
        doc.append(f"|{TASKS[v['task']]}|{NAMES[v['opponent']]}|{v['n']}|{v['wins']} / {v['losses']} / {v['ties']}|{parts}|{v['diff_pp']:+.1f}|[{v['lo_pp']:+.1f}, {v['hi_pp']:+.1f}]|{v['one_sided']:.4f}|{v['two_sided']:.4f}|{v['success_diff_sum']:+.0f}|{v['exceed_diff_sum']:+.0f}|")
    doc+=['','## 3　接触对象、力与能耗','',
        '估算电耗与正机械功均按全部回合取平均。前者假设驱动效率 0.8，并加上力矩和速度的平方损耗，系数为 0.015 和 0.1。没有实测电机标定。每次安全成功耗能按所有回合总估算电耗除以安全成功次数。双通道列要求原任务成功、确认目标接触、指尖未超限且手掌未超过筛查线并通过接触对核验。抽屉无掌部筛查线。按按钮额外报告手掌超过仿真筛查线的回合数。','',
        '|任务|方法|指尖命中目标|非目标接触|掌部超线|双通道达标|超限冲量 N·s|估算电耗 J|正机械功 J|每次安全成功耗能 J|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in stats:
        palm=r['palm_over'] if r['task']=='press' else '—'
        doc.append(f"|{title(r)}|{r['tip_target']}|{r['non_target']}|{palm}|{rate(r,'target_safe')}|{r['impulse']:.4f}|{r['energy']:.1f}|{r['work']:.1f}|{fmt(r['energy_per_safe'],1)}|")
    doc+=['','## 机制核验','',
        '首触按双指力首次超过 0.5 N 定位。比较前 10 帧和后第 10 至 59 帧的平均指令倍率，受限后的真实末端速度还会受关节步长和动力学影响。AUC 使用上一批的成本网络在第二批训练轨迹上、首触前两帧打分。筛选有完整后续窗口且处于标定几何范围的样本，沿用 P1 的首触筛选思路。AUC 仅在同一网络的正负例之间计算。缺少正例或负例时留空。','',
        '|任务|方法|组号|接近倍率|推进倍率|训练首触样本|超限例|上一批模型 AUC|接触对通过|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r,v in zip(reps,aucs,strict=True):
        doc.append(f"|{title(r)}|{r['rep']}|{fmt(r['pre_alpha'],3)}|{fmt(r['follow_alpha'],3)}|{v['n']}|{v['events']}|{fmt(v['auc'],3)}|{r['pair_ok']} / {r['n']}|")
    doc+=['','Ours 和单头消融都使用基于训练物理回放的方向指导。与 PCPO、PPO-Lag 的差异包含该先验和训练更新方式。单头消融只移除双头及其风险调制。每批 PPO 的 KL 早停独立于方向回归，额外 KL 见 updates.csv。','',
        '## 异常与复验','','按钮第 1 组 Ours 在更新前出现实测关节越界，72 帧未通过共同限步检查。该组 5 个方法整体保留在附表，全部从主表剔除。按钮主表使用第 0 组和新第 2 组，抽屉使用第 0 组和第 1 组。第 2 组是事后追加的开发复验，应与原定两组的结果一同阅读。','',
        '[异常说明及复验规则](../../extension.md)　·　[原始各组结果](all_attempts.csv)　·　[关节越界记录](limit_incidents.csv)','',
          '[预先确定的规则](../../protocol.md)　·　[训练物理回放](../../physics/README.md)　·　[分组结果](by_seed.csv)　·　[配对对比](paired.csv)　·　[逐回合评测](episodes.csv)']
    if stats:doc+=['','![短训对比](comparison.png)']
    write(OUT/'README.md','\n'.join(doc)+'\n')

def main():
    torch.set_num_threads(2)
    allow_extra()
    OUT.mkdir(exist_ok=True,parents=True)
    groups={};stats=[];reps=[];pairs=[];aucs=[];updates=[]
    for t in SCENES:
        for a in ARMS:
            all_rows=[]
            for i in included(t):
                rows=verified(i,t,a,'--verify' in sys.argv)
                if not rows:continue
                groups[i,t,a]=rows
                ev=[r for r in rows if r['phase']=='eval']
                all_rows.extend(ev)
                reps.append(summary(t,a,ev,i));aucs.append(critic_auc(t,a,i,rows))
                updates.extend(dict(rep=i,task=t,arm=a,update=j+1,**u) for j,u in enumerate(lines(folder(i,t,a)/'updates.jsonl')))
            if all_rows:stats.append(summary(t,a,all_rows,'pooled'))
        for a in ARMS:
            if a!='ours' and (p:=pair(t,a,groups)):pairs.append(p)
    verify_paired(groups)
    flat=[{k:v for k,v in r.items() if k not in ('initial','opening')} for rows in groups.values() for r in rows if r['phase']=='eval']
    cols=sorted({k for u in updates for k in u})
    for f,data in [('summary',stats),('by_seed',reps),('paired',pairs),('onset_auc',aucs),('episodes',flat),
                   ('updates',[{k:u.get(k) for k in cols} for u in updates])]:
        if data:table(OUT/(f+'.csv'),data)
    from p3.incident import main as incident_audit
    incident_audit()
    gate=decision(stats,pairs)
    dump(OUT/'decision.json',gate)
    render(stats,reps,pairs,aucs,gate,groups)
    if stats:
        from p3.plot import draw
        draw(stats,pairs,OUT)
    print('audited pilot',len(groups),len(flat),gate)
if __name__=='__main__':main()
