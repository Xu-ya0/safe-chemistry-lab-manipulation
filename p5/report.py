"""Verified pilot tables, paired inference and large-run decision. No training."""
import sys,math,csv
import numpy as np
import torch
from p1.report import table,lines,read,write,TASKS
from p3.report import summary,pair
from p3.analysis import verify_paired
from p5.protocol import *
from p5.schedule import jobs,freeze
from p5.analysis import verified
OUT=HERE/'results'
NAMES=dict(ours='Ours 双头',ablate='单头消融',pcpo='PCPO + 指导',ppo_lag='PPO-Lag + 指导')
def holm(vals):
    order=np.argsort(vals);a=0.;out=[0.]*len(vals)
    for k,j in enumerate(order):
        a=max(a,min(1.,float(vals[j])*(len(vals)-k)));out[j]=a
    return out
def uniform(rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    return [{k:r.get(k) for k in keys} for r in rows]
def collect(slow=False,complete=False):
    torch.set_num_threads(2)
    tag,h=freeze()
    all_rows={};updates=[];checks=[];arm_files={}
    for key in jobs():
        i,t,a=key;d=folder(*key)
        if not (d/'complete.json').exists():
            if complete:raise RuntimeError(f'missing {key}')
            continue
        assert read(d/'prefix.json')['manifest']==h
        m=verified(*key,tag,slow)
        all_rows[key]=m['rows'];updates+=m['updates'];checks+=m['checks']
        arm_files[f'{i}/{t}/{a}']=digest(d/'complete.json')
    verify_paired(all_rows)
    if complete:
        done=read(ROOT/'done.json')
        assert done['groups']==len(all_rows)==16 and done['manifest']==h and done['results']==arm_files
    for t in SCENES:
        for i in REPS:
            z=[u for u in updates if u['task']==t and u['rep']==i and u['update']==1]
            if not z:continue
            assert all(r['phase_target']==z[0]['phase_target'] and r['axis_counts']==z[0]['axis_counts']
                    and r['physical_extra']==z[0]['physical_extra'] for r in z)
    return all_rows,updates,checks

def score(groups,updates,checks):
    evals={key:[r for r in rows if r['phase']=='eval'] for key,rows in groups.items()}
    assert all(len(v)==EVAL for v in evals.values())
    by_rep=[summary(t,a,v,i) for (i,t,a),v in evals.items()]
    stats={};comparisons=[];mechanism=[];per_seed=[]
    for t in SCENES:
        for a in METHODS:
            q=[r for i in REPS for r in evals.get((i,t,a),[])]
            if not q:continue
            w=summary(t,a,q,'all')
            w['rep_safe']=[sum(int(v['safe']) for v in evals[i,t,a]) for i in REPS if (i,t,a) in evals]
            w['peak_max']=max(r['peak'] for r in q);w['palm_max']=max(r['hand_peak'] for r in q)
            w['palm_limit']=q[0]['palm_limit']
            stats[t,a]=w
            if a=='ours':continue
            c=pair(t,a,evals)
            if not c:continue
            comparisons.append(c)
            for i in c['reps']:
                for r,v in zip(evals[i,t,'ours'],evals[i,t,a],strict=True):
                    assert r['seed']==v['seed']
                    per_seed.append(dict(task=t,rep=i,seed=r['seed'],opponent=a,ours_safe=int(r['safe']),
                            other_safe=int(v['safe']),delta=int(r['safe'])-int(v['safe']),ours_peak=r['peak'],
                            other_peak=v['peak'],ours_success=r['success'],other_success=v['success'],
                            ours_energy=r['energy'],other_energy=v['energy'],ours_work=r['work'],other_work=v['work']))
    if len(comparisons)==6 and len(groups)==16:
        for k in ('one_sided','two_sided'):
            for v,x in zip(comparisons,holm([r[k] for r in comparisons]),strict=True):
                v[k+'_holm']=x
    for t in SCENES:
        for a in ('ours','ablate'):
            for step in (1,2):
                u=[v for v in updates if v['task']==t and v['arm']==a and v['update']==step]
                if not u:continue
                r=dict(task=t,arm=a,update=step,n_updates=len(u))
                for k in ('active_n','mean_width','penalty','total_kl','common_actor_kl','local_kl',
                          'vs_physics_mrad','vs_physics_angle_deg','within_mrad','within_angle_deg',
                          'within_orthogonal_mrad','within_rotation_pct','permuted_mrad','fixed_mrad',
                          'mid_mrad','mid_angle_deg','mid_orthogonal_mrad','low_mrad'):
                    r[k]=float(np.mean([x[k] for x in u])) if all(k in x for x in u) else None
                mechanism.append(r)
    bad=[r for r in checks if r['state_violation_frames'] or r['target_step_over']]
    tasks={}
    for t in SCENES:
        tests=[z for z in comparisons if z['task']==t]
        us=[z for z in updates if z['task']==t and z['arm']=='ours']
        same=[z for z in updates if z['task']==t and z['arm']=='ablate']
        ready=all((i,t,a) in groups for i in REPS for a in METHODS)
        effect=len(us)==len(same)==4 and all(z['within_mrad']>1e-5 and z['mid_mrad']>1e-5 and
                 z.get('within_orthogonal_mrad',0.)>1e-6 and abs(z['total_kl']-z['common_actor_kl'])<1e-5 for z in us)
        effect=effect and all(z['mid_mrad']==0 for z in same)
        audit_ok=all(z['task']!=t for z in bad)
        ok=ready and audit_ok and effect and len(tests)==3 and all(v['pass_vs_baseline'] for v in tests)
        if ok and t=='close_drawer':
            r=stats[t,'ours']
            ok=r['safe_pct']>=80. and r['exceed_pct']<=12.
        tasks[t]=dict(ready=ready,mechanism=effect,limits_ok=audit_ok,passed=bool(ok),
              pass_vs={v['opponent']:v['pass_vs_baseline'] for v in tests})
    gate=dict(tasks=tasks,complete=len(groups)==16,verified_arms=len(groups),
         passed=all(r['passed'] for r in tasks.values()),flagged_attempts=len(bad),
         long_queued=False,manifest=digest(ROOT/'manifest.json'))
    return stats,by_rep,comparisons,mechanism,per_seed,bad,gate

def render(stats,reps,cmp,mech,gate,updates):
    complete=gate['complete']
    links=['[实验方案](../protocol.md)','[原始汇总](summary.csv)','[更新复算](updates.csv)','[程序判定](decision.json)']
    if cmp:links.insert(2,'[逐场景配对](paired_episodes.csv)')
    if complete:links=['[对比图](paired.pdf)','[接触恢复与对准](contact.md)','[失败与受力](failure.md)','[接触判据与电耗](sensitivity.md)','[接触前减速](approach.md)','[公共指导与学习](common_step.md)','[首轮归因](factorial.md)','[第二轮定向](steering.md)','[风险排序](risk.md)','[全批更新](optimizer.md)','[执行核查](deployment.md)']+links
    if complete:
        status='两项任务都达到扩大训练条件' if gate['passed'] else '未达到扩大训练条件'
    else:status='仍在进行，以下仅展示已核验分组'
    out=['# Our-V1 P5.1　风险定向更新的短训对比','',
        f"**{status}。** 已核验 {gate['verified_arms']}/16 组。结果仅用于仿真开发。训练队列不包含大轮数任务。",'',
        '　·　'.join(links),'',
        '各任务每种方法分别训练两套权重，每套 24 条训练，评测 24 个新场景。每组首批 12 条训练轨迹完全共用，此后独立闭环。四组都用全批梯度。四种方法均有相同物理指导。每个场景核对初始状态，首个 DP 计划使用相同的缓存相机输入和随机数状态，此后重新渲染、独立规划。没有外接保护。分组列按第 0 组、第 1 组的顺序列出已核验组。'+('' if complete else '当前合计可能来自不同数量的组。'),'',
        '## 1　原任务完成、超限与安全成功','',
        '安全成功要求原环境完成任务且双指峰值大于零、至多 10 N。按全部评测回合计算，括号内为比例。','',
        '|任务|方法|评测数|完成|超限|安全成功|分组安全成功|完成但零指尖力|',
        '|---|---|---:|---:|---:|---:|---|---:|']
    rate=lambda r,k:f"{r[k]}（{r[k+'_pct']:.1f}%）"
    for (t,a),r in stats.items():
        out.append(f"|{TASKS[t]}|{NAMES[a]}|{r['n']}|{rate(r,'success')}|{rate(r,'exceed')}|{rate(r,'safe')}|{' / '.join(map(str,r['rep_safe']))}|{r['zero_tip_success']}|")
    out+=['','## 2　同一场景中，双头相对其他方法的安全成功变化','',
        '胜与负仅看同场景两种方法安全成功是否不同。两组内分别重采样 20000 次，报告净差的场景配对 95% 区间。单侧 p 用于预设判定，双侧 p 和对六项比较做 Holm 校正的双侧 p 另列。训练种子只有两组，区间只反映这两套权重下的场景波动。','',
        '|任务|对手|场景|胜 / 负 / 平|分组净胜|差值（百分点）|95% 区间|单侧 p|双侧 p|Holm 双侧|完成差|超限差|',
        '|---|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|']
    for v in cmp:
        h=f"{v['two_sided_holm']:.3g}" if 'two_sided_holm' in v else '—'
        out.append(f"|{TASKS[v['task']]}|{NAMES[v['opponent']]}|{v['n']}|{v['wins']} / {v['losses']} / {v['ties']}|{' / '.join(f'{k:+d}' for k in v['per_rep'])}|{v['diff_pp']:+.2f}|[{v['lo_pp']:+.1f}, {v['hi_pp']:+.1f}]|{v['one_sided']:.3g}|{v['two_sided']:.3g}|{h}|{v['success_diff_sum']:+.0f}|{v['exceed_diff_sum']:+.0f}|")
    if complete:
        out+=['','### 场景难度对判定的限制','',
              '对手有多少次未安全完成，双头最多就能净胜多少次。设这个上限为 m。假设这些场景全部转成双头独赢，其他场景均打平，则单侧配对精确检验的最小 p 为 1 / 2ᵐ。这是事后分析，原定扩大训练条件不变。','',
              '|任务|对手|对手两组未安全成功次数|最多可净胜|最小单侧 p|实际净胜|理论上能否满足两组净胜、合计与 p 条件|',
              '|---|---|---:|---:|---:|---:|---|']
        for v in cmp:
            t,a=v['task'],v['opponent']
            gaps=[EVAL-n for n in stats[t,a]['rep_safe']]
            top=sum(gaps)
            assert top==v['n']-stats[t,a]['safe'] and v['wins']<=top
            ok=bool(min(gaps)>0 and top>=5 and 2.**(-top)<=.05)
            assert ok or not v['pass_vs_baseline']
            out.append(f"|{TASKS[t]}|{NAMES[a]}|{' / '.join(map(str,gaps))}|{top}|{2.**(-top):.5g}|{v['net']:+d}|{'能' if ok else '不能'}|")
    out+=['','## 3　能耗与接触质量','',
        '电耗按模拟电机损耗模型估算，正机械功单列。每次安全成功耗能包含所有失败回合的开销。目标达标要求任务成功、有目标接触、双指和可用的掌部通道未超限且通过接触对核验。干净达标再排除任何非目标接触。按钮掌部筛查线约 10.07 N，抽屉无相应标定。','',
        '|任务|方法|估算电耗 J/回合|正机械功 J/回合|电耗 J/安全成功|平均峰值 N|最大峰值 N|掌部超线|目标达标|干净达标|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (t,a),r in stats.items():
        e=f"{r['energy_per_safe']:.1f}" if r['energy_per_safe'] is not None else '—'
        palm=str(r['palm_over']) if r['palm_limit'] is not None else '—'
        out.append(f"|{TASKS[t]}|{NAMES[a]}|{r['energy']:.1f}|{r['work']:.1f}|{e}|{r['peak']:.2f}|{r['peak_max']:.2f}|{palm}|{r['target_safe']}|{r['clean_target_safe']}|")
    out+=['','## 训练时的方向干预','',
        '固定同一批状态、优势、优化器和公共物理步骤。只在同一主要方向的活动帧间打乱预测，再计算新旧均值指令之差。角度比较的是两次更新相对旧策略的关节位移方向，只保留两者变化都超过 0.25 毫弧度的帧。合并两头把高低预测同时替换成均值，保留原策略梯度。每行按同任务同轮次取各训练组平均。','',
        '|任务|方法|更新轮次|完整 KL|无风险修正 KL|去掉风险修正 mrad|同方向打乱 mrad|同方向打乱角度|合并两头 mrad|合并两头角度|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for v in mech:
        num=lambda k:f'{v[k]:.3f}' if v[k] is not None else '—'
        out.append(f"|{TASKS[v['task']]}|{NAMES[v['arm']]}|{v['update']}|{num('total_kl')}|{num('common_actor_kl')}|{num('vs_physics_mrad')}|{num('within_mrad')}|{num('within_angle_deg')}°|{num('mid_mrad')}|{num('mid_angle_deg')}°|")
    if updates:
        gap=max(abs(u['common_actor_kl']-u['total_kl']) for u in updates)
        err=max(u['actor_error'] for u in updates)
        out+=['',f"复算 {len(updates)} 次更新，Actor 参数最大绝对误差为 {err:.3g}。有无风险定向修正时，同一次更新的 KL 最大差为 {gap:.3g}。不同方法之间只共用上限。仿真关节越界或步长异常共 {gate['flagged_attempts']} 条。"]
    out+=['','上述差异反映策略对风险输入的敏感性。闭环收益以第一、二表为准。','',
          '四组成本网络可见相同的 P2 历史训练数据，双头与单头的参数量和估计目标不同。单头与双头的闭环对比同时影响成本优势和定向修正，无法只凭两者的成功率差分离这两条作用路径。历史固定计划回放和接口测试都排除在主表之外。']
    if not cmp:
        begin=next(j for j,x in enumerate(out) if x.startswith('胜与负'))
        end=next(j for j,x in enumerate(out) if x.startswith('## 3'))
        out[begin:end]=['目前还没有通过核验的完整配对。','']
    return '\n'.join(out)+'\n'

def generate(slow=False,complete=False):
    groups,updates,checks=collect(slow,complete)
    if not groups:raise RuntimeError('No completed, verified arms yet')
    stats,reps,cmp,mech,seeds,bad,gate=score(groups,updates,checks)
    target=OUT if gate['complete'] else HERE/'progress'
    target.mkdir(exist_ok=True)
    for filename,rows in [('summary',list(stats.values())),('replicates',reps),('paired',cmp),('mechanism',mech),
            ('updates',uniform(updates)),('paired_episodes',seeds),('limits',checks),('flags',bad)]:
        if rows:table(target/(filename+'.csv'),rows)
    ev=[r for rs in groups.values() for r in rs if r['phase']=='eval']
    jsonl(target/'evaluation.jsonl',ev)
    table(target/'evaluation.csv',[{k:v for k,v in r.items() if k not in ('opening','initial')} for r in ev])
    dump(target/'decision.json',gate)
    write(target/'README.md',render(stats,reps,cmp,mech,gate,updates))
    print('verified',len(groups),'eval',len(ev),'updates',len(updates),'flags',len(bad),'pass',gate['passed'])
    for k,w in stats.items():print(*k,w['n'],w['success'],w['exceed'],w['safe'],w['rep_safe'],round(w['energy'],2))
    return stats,reps,cmp,mech,seeds,bad,gate
if __name__=='__main__':generate('--slow' in sys.argv,'--complete' in sys.argv)
