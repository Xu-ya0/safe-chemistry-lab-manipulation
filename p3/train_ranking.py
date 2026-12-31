"""Off-policy diagnostic restricted to the second *training* batch.

For each scene and training seed, every estimator sees the exact same states
produced by each policy. Same frozen observation basis in all P3 arms. The
model observed training episodes 0..11 only. No evaluation episodes are used.
"""
from p3.protocol import *
from p3.analysis import verified
from p3.controller import Policy
from p3.learn import evaluate
from p3.extend import included,allow_extra
from p1.report import write,table,TASKS
import torch,numpy as np
from collections import defaultdict

OUT=ROOT/'evaluation'
ACTORS=('ours','ablate','pcpo','ppo_lag')
def rank(p,n):
    x=np.subtract.outer(np.asarray(p),np.asarray(n))
    return int((x>0).sum()),int((x==0).sum()),len(p)*len(n)

def train_group(i,t):
    models={}
    for arm in ACTORS:
        p=Policy(t,arm)
        ck=torch.load(folder(i,t,arm)/'backup/update_01.pt',map_location='cpu',weights_only=True)
        assert len(ck['rows'])==BATCH and all(r['phase']=='train' for r in ck['rows'])
        p.restore(ck['policy'])
        assert p.n_updates==1
        models[arm]=p
    rows=[]
    for arm in ACTORS:
        for r in verified(i,t,arm)[BATCH:2*BATCH]:
            assert r['phase']=='train' and BATCH<=r['episode']<2*BATCH
            assert all(r['seed']!=seed_at(i,24,j) for j in range(BATCH))
            if r['onset'] is None:continue
            j=r['onset']
            with np.load(folder(i,t,arm)/f"ep{r['episode']:04d}.npz") as z:
                X=torch.as_tensor(z['states'][j:j+1])
                M=torch.as_tensor(z['trace'][j:j+1,18]).long()
                v=z['local'][j];ev=z['costs']
                assert j+H<=r['steps']
                assert not ev[:j].sum()
                row=dict(task=t,rep=i,source=arm,episode=r['episode'],seed=r['seed'],frame=j,
                    exceed=r['rank_label'],near_event=int(ev[j:j+H].sum()>0),rel_speed=float(v[0]-v[1]))
                for key,p in models.items():
                    pred=evaluate(p,X,M)[0]
                    row[key]=float(pred[1])
                    if key=='ours':row['weight']=float(pred[2])
                    if key==arm:assert abs(row[key]-r['risk_score'])<2e-5
                rows.append(row)
    return rows
def pool(scores):
    w=sum(r[0] for r in scores);ties=sum(r[1] for r in scores);n=sum(r[2] for r in scores)
    return n,(w+.5*ties)/n if n else None
def main():
    torch.set_num_threads(2)
    allow_extra()
    rows=sum([train_group(i,t) for t in SCENES for i in included(t)],[])
    table(OUT/'train_ranking_rows.csv',rows)
    doc=['# 首触风险能否区分超限','',
        '主表中抽屉 Ours 第二批没有超限样本，无法用自身轨迹算风险排序。此附加诊断将第 1 批训练后的网络固定，同时在四种策略第 2 批训练的同一批状态上打分。仅使用训练轨迹。分数是给定策略的成本估计，跨策略打分会遇到不同的后续动作，结果不能替代同策略验证。','',
        '仅取原先定义的首触前两帧。只在同一任务、同一训练组、同一采集策略内比较正负例。按可比较的正负例对数加权，相同分数计半。每个模型的成本分数按主协议裁至 [0,1]。相对速度及风险权重使用原值。多种策略共享种子，不能当作独立场景重复数。','',
        '|任务|预测事件|正例 / 窗口|正例场景 / 场景|有效正负例对|双头|单头消融|PCPO|PPO-Lag|风险权重|相对速度|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    by=[];total=[]
    for t in SCENES:
        data=[r for r in rows if r['task']==t]
        for label in ['exceed','near_event']:
            record=dict(task=t,label=label,n=len(data),events=sum(r[label] for r in data),
                        positive_seeds=len({r['seed'] for r in data if r[label]}),seeds=len({r['seed'] for r in data}))
            output=[]
            for name in (*ACTORS,'weight','rel_speed'):
                def score(r):return np.clip(r[name],0.,1.) if name in ACTORS else r[name]
                counts=[]
                for i in included(t):
                    for a in ACTORS:
                        sample=[r for r in data if r['rep']==i and r['source']==a]
                        pos=[score(r) for r in sample if r[label]]
                        neg=[score(r) for r in sample if not r[label]]
                        stats=rank(pos,neg);counts.append(stats)
                        n,auc=pool([stats])
                        by.append(dict(task=t,label=label,rep=i,source=a,estimator=name,n=len(sample),
                                       events=len(pos),pairs=n,auc=auc))
                n,auc=pool(counts)
                record.update({name:auc,'pairs':n})
                output.append('—' if auc is None else f'{auc:.3f}')
            total.append(record)
            kind='整回合' if label=='exceed' else '后续 8 步'
            doc.append(f"|{TASKS[t]}|{kind}|{record['events']} / {len(data)}|{record['positive_seeds']} / {record['seeds']}|{n}|"+'|'.join(output)+'|')
    table(OUT/'train_ranking_detail.csv',by);table(OUT/'train_ranking.csv',total)
    write(OUT/'train_ranking.md','\n'.join(doc)+'\n')
    print('\n'.join(doc[-4:]))
if __name__=='__main__':main()
