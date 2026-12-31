"""Stress-test P3 risk ordering without fitting anything. P2 training split only."""
import torch
import numpy as np
from p3.protocol import *
from p3.basis import observed
from p2.basis import spec
from p2.protocol import folder as history
from p3.controller import Policy
from p3.learn import evaluate
from p3.extend import included,allow_extra
from p3.train_ranking import ACTORS,rank,pool
from p1.report import write,read,lines,table,TASKS

OUT=ROOT/'evaluation'
def rebuild(t,path):
    with np.load(path,allow_pickle=False) as z:
        x=torch.tensor(z['trace'],dtype=torch.float32)
        idx=x[:,83].long()
        f=z['forces']
        p=x[:,20]
        prev=torch.cat([p[:1],p[:-1]])
        P=torch.tensor(z['probabilities_base'],dtype=torch.float32)
        S=torch.tensor(z['states'],dtype=torch.float32)
        hand=torch.tensor(z['aux_forces'],dtype=torch.float32)[idx,0].norm(dim=-1)
        lift,aux=observed(t,P,x[:,57:60],p,prev,x[:,:8],x[:,84:92],x[:,108:129].reshape(-1,3,7),
                           x[:,60:67],x[:,16],hand,torch.tensor(spec(t)['kinematics']['coeff']))
        X=torch.cat([S[:,:144],lift],dim=1)
        M=x[:,18].long()
        assert torch.allclose(S[:,128:136],x[:,84:92],atol=1.e-6)
        assert torch.allclose(S[:,136:144],(x[:,:8]-x[:,84:92]).clamp(-1,1),atol=1.e-6)
        assert torch.equal(M,S[:,124:128].argmax(1))
        return X,M,aux,idx,f,S

def examples(t):
    # Use a single complete historical training replicate to keep balance.
    # These data are deliberately separate from the primary pilot evaluations.
    sanity=[]
    for arm in ACTORS:
        d=folder(0,t,arm)
        for j in (0,12,23):
            X,_,_,_,_,S=rebuild(t,d/f'ep{j:04d}.npz')
            sanity.append(float((X-S).abs().max()))
    assert max(sanity)<1e-4
    sample=[]
    for arm in ACTORS:
        d=history(0,t,arm)
        m=read(d/'complete.json')
        assert m['sha256']==digest(d/'episodes.jsonl') and m['ntrain']==64
        for k,r in enumerate(lines(d/'episodes.jsonl')[:m['ntrain']]):
            assert r['phase']=='train' and r['seed']==741234+k
            path=d/f'ep{k:04d}.npz'
            X,M,aux,idx,f,_=rebuild(t,path)
            assert (max(f)>LIMIT)==r['exceed']
            n=r['steps'];post=f[idx[:n].numpy()+1]
            hits=np.flatnonzero(post>.5)
            if not len(hits):continue
            j=int(hits[0])-1
            if j<0 or j+H>n:continue
            if abs(aux[j,6])>.03 or torch.linalg.norm(X[j,166:168]*torch.tensor([.075,.05]))>.075:continue
            assert not (post[:j]>LIMIT).any()
            sample.append((X[j],M[j],dict(task=t,source=arm,seed=r['seed'],episode=k,frame=j,
                    exceed=int(r['exceed']),near_event=int(post[j:j+H].max()>LIMIT),
                    rel_speed=float(aux[j,0]-aux[j,1]),frozen_risk=float(X[j,123]),sha=digest(path))))
    print(t,'X max error',max(sanity),'eligible',len(sample))
    return sample

def score(t,sample):
    X,M,meta=zip(*sample);X=torch.stack(X);M=torch.stack(M)
    for i in included(t):
        for arm in ACTORS:
            p=Policy(t,arm)
            ck=torch.load(folder(i,t,arm)/'residual.pt',map_location='cpu',weights_only=True)
            p.restore(ck)
            assert p.n_updates==2
            pred=evaluate(p,X,M)
            for r,y in zip(meta,pred,strict=True):
                r[arm+str(i)]=max(0.,min(1.,float(y[1])))
                if arm=='ours':r['weight'+str(i)]=float(y[2])
    return meta
def main():
    torch.set_num_threads(2)
    allow_extra()
    rows=[];detail=[];all_stats=[]
    for t in SCENES:
        rows.extend(score(t,examples(t)))
        data=[r for r in rows if r['task']==t]
        for endpoint in ('exceed','near_event'):
            for i in included(t):
                rec=dict(task=t,endpoint=endpoint,rep=i,n=len(data),positive=sum(r[endpoint] for r in data),
                    positive_layouts=len({r['seed'] for r in data if r[endpoint]}),layouts=len({r['seed'] for r in data}))
                for key in (*ACTORS,'rel_speed','frozen_risk','weight'):
                    name=key if key in ('rel_speed','frozen_risk') else key+str(i)
                    counts=[]
                    for source in ACTORS:
                        part=[r for r in data if r['source']==source]
                        pos=[r[name] for r in part if r[endpoint]]
                        neg=[r[name] for r in part if not r[endpoint]]
                        counts.append(rank(pos,neg))
                        n,auc=pool(counts[-1:])
                        detail.append(dict(task=t,endpoint=endpoint,rep=i,source=source,score=key,positive=len(pos),
                                       n=len(part),pairs=n,auc=auc))
                    n,auc=pool(counts)
                    rec[key]=auc;rec['pairs']=n
                all_stats.append(rec)
    columns=list(dict.fromkeys(k for r in rows for k in r))
    table(OUT/'historical_rows.csv',[{key:r.get(key) for key in columns} for r in rows])
    table(OUT/'historical_auc.csv',all_stats);table(OUT/'historical_detail.csv',detail)
    doc=['# 用同一批历史训练状态检查最终风险网络','',
       '这个诊断只读旧的 P2 第 0 组训练分区，每个任务 4 种采集策略各 64 回合。加载两组 P3 最终权重，不更新参数。窗口按双指首次超过 0.5 N 的前两帧定位，保留局部几何范围内且未来 8 步记录完整的状态。沿用原先的无布局接触预测，重建 P3 的几何输入。按原始训练组取同样的场景。','',
       '每行对应一套冻结网络。AUC 只在同一采集策略内比较，按可比较的正负例对数加权。原始模型成本值裁至 [0, 1]。简单相对速度、冻结 encoder 的风险和双头的调制权重也分别评分。两组使用相同样本，有重叠的布局。多数动作由其他策略产生，故诊断衡量历史风险排序，不代表当前策略的因果效果或正式测试。','',
       '|任务|事件|训练组|正例 / 窗口|正例场景 / 场景|双头|单头|PCPO|PPO-Lag|相对速度|冻结风险|风险权重|',
       '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in all_stats:
        k='整回合' if r['endpoint']=='exceed' else '后续 8 步'
        nums=[r[q] for q in (*ACTORS,'rel_speed','frozen_risk','weight')]
        doc.append(f"|{TASKS[r['task']]}|{k}|{r['rep']}|{r['positive']} / {r['n']}|{r['positive_layouts']} / {r['layouts']}|"+'|'.join('—' if v is None else f'{v:.3f}' for v in nums)+'|')
    write(OUT/'historical_auc.md','\n'.join(doc)+'\n')
    print('\n'.join(doc[-8:]))
if __name__=='__main__':main()
