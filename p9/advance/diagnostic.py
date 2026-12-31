"""Train-only diagnosis. Aggregate within a trajectory before grouping records."""
import sys
import numpy as np
from scipy.ndimage import maximum_filter1d
import torch
from p9.advance.memory import batch,History
from p9.probes.windows import train,SCENES,U,digest,read
from p8.servo.features import lift,design
from p1.report import table,write,TASKS
from p5.verify_results import csv_matches
from pathlib import Path

DIR=Path(__file__).resolve().parent
def classify(t,x,b):
    n=len(x)
    aux=torch.from_numpy(b)
    hist=batch(t,aux,[n])
    if t=='close_drawer':
        ahead=((x[:,108:115]*(x[:,:7]-x[:,84:91])).sum(1))
        candidate=((x[:,20]>.068)&(x[:,20]<.130)&(b[:,6]>-.005)&(b[:,6]<.046)&
                   (b[:,7]<4.)&(b[:,1]<.035)&(ahead<-.005))
        distance=.002
        pos=b[:,9]
    else:
        candidate=((b[:,6]>.111)&(b[:,6]<.210)&(b[:,7]<.1)&(x[:,20]<.003)&(b[:,0]<.030))
        distance=.005
        pos=-b[:,6]
    first=candidate & (np.maximum.accumulate(x[:,20])<(.130 if t=='close_drawer' else .005))
    slow=first & (hist[:,2].numpy()<distance)&(np.arange(n)>=60)
    late=slow & (np.arange(n)>=650)
    # The maximum_filter uses a forward-looking support solely for the OUTCOME.
    mx=maximum_filter1d(pos,61,origin=-30,mode='nearest')
    assert np.allclose(mx[:n-60],np.lib.stride_tricks.sliding_window_view(pos,61).max(axis=1))
    return [first,slow,late], mx-pos<distance

def history_check(t,b):
    aux=torch.from_numpy(b)
    parts=[4,91,len(aux)-95]
    assert all(k>0 for k in parts)
    expected=batch(t,aux,parts)
    rows=[]
    for chunk in aux.split(parts):
        h=History(t)
        rows.extend(h.observe(q) for q in chunk)
    torch.testing.assert_close(torch.stack(rows),expected,rtol=1e-6,atol=1e-7)
    other=aux.clone()
    other[130:]=torch.randn_like(other[130:])
    assert torch.equal(batch(t,other,parts)[:130],expected[:130])

def data():
    records=[];coverage=[]
    for t in SCENES:
        for k,(f,r) in enumerate(train(t)):
            assert r['phase']=='train' and r['episode']<24
            n=r['steps']
            with np.load(f,allow_pickle=False) as z:
                x=z['trace'][:n];b=z['local'][:n]
                if k%41==0:history_check(t,b)
                masks,bad=classify(t,x,b)
                labels=dict(task=t,version=r['version'],rep=r['rep'],arm=r['arm'],seed=r['seed'],
                            episode=r['episode'],file=str(f.relative_to(U)),sha=digest(f),success=r['success'])
                for name,mask in zip(('all','slow','late'),masks,strict=True):
                    use=mask&(np.arange(n)<n-60)
                    records.append(dict(**labels,group=name,frames=int(mask.sum()),
                          full=int(use.sum()),poor=int((bad&use).sum())))
                if r['version']=='p8' and t=='press' and r['arm']=='ours':
                    X=torch.from_numpy(z['states'][:n])
                    J=torch.from_numpy(x[:,108:129]).float().reshape(-1,3,7)
                    Z=lift(t,X,torch.from_numpy(b),J)
                    u=design(Z).abs().amax(dim=(1,2)).numpy()
                    coverage.append(dict(**labels,batch=r['episode']//12,frames=int(masks[0].sum()),
                             active=int((masks[0]&(u>0.)).sum()),maximum=float(u[masks[0]].max(initial=0))))
    assert len(records)==2*3*(192+4*120) and len(coverage)==48
    assert sum(v['frames'] for v in coverage)==8096 and max(v['maximum'] for v in coverage)==0
    return records,coverage

def aggregate(rows):
    result=[]
    for t in SCENES:
        for versions in [('p3','p4','p5'),('p7','p8'),('p8',)]:
            for ok in [True,False]:
                for key in ['all','slow','late']:
                    r=[x for x in rows if x['task']==t and x['success']==ok and x['version'] in versions and x['group']==key]
                    q=[v for v in r if v['frames']>0]
                    def total(k):return sum(y[k] for y in q)
                    result.append(dict(task=t,version='+'.join(versions),success=ok,group=key,n=len(r),
                              active=len(q),layouts=len({v['seed'] for v in q}),frames=total('frames'),
                              with_60=total('full'),slow_future=total('poor')))
    return result

def render(stats):
    doc=['# 哪些接近阶段需要补推','',
       '复核 1,344 条旧训练轨迹。P8.1 按钮双头两组的 48 条训练轨迹中，远距低速有 8,096 帧，六个风险定向分量都没有活动。这些状态仍能由普通梯度和原物理特征处理。两种任务各自有不少成功轨迹在接近时会短暂停顿。','',
       '表中是出现对应阶段的轨迹数，成功沿用原环境判定。候选表示抽屉撤回或按钮远距低速。慢表示过去一秒净进展不足 2 mm 或 5 mm。晚且慢要求已执行至少 650 帧。最后一列只看晚且慢、其后有完整 60 帧的时刻。不同方法可来自同一场景。','',
       '|任务|训练分区|原结果|轨迹|候选|慢|晚且慢|晚且慢涉及布局|下一秒进展仍不足的帧数 / 可观察帧数|',
       '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for j in range(0,len(stats),3):
        a,b,c=stats[j:j+3]
        label='完成' if a['success'] else '未完成'
        doc.append(f"|{TASKS[a['task']]}|{a['version']}|{label}|{a['n']}|{a['active']}|{b['active']}|{c['active']}|{c['layouts']}|{c['slow_future']} / {c['with_60']}|")
    doc+=['','P8.1 单列用于复查，不与 P7.1、P8.1 合并行相加。0 / 0 表示该组无可观察窗口。未来信息只用作统计。该诊断不能判断额外推进后是否会更好，也无法把同一轨迹内的帧当作独立样本。','',
          '[定义](plan.md) · [逐条](episodes.csv) · [旧定向覆盖](coverage.csv) · [分组汇总](summary.csv)']
    return '\n'.join(doc)+'\n'

def main(check):
    torch.set_num_threads(1)
    rows,coverage=data()
    stats=aggregate(rows)
    for k,v in [('episodes',rows),('coverage',coverage),('summary',stats)]:
        file=DIR/(k+'.csv')
        if not check and not file.exists():table(file,v)
        csv_matches(file,v)
    file=DIR/'README.md'
    if not check and not file.exists():write(file,render(stats))
    assert file.read_text()==render(stats)
    print('verified input histories, 1,344 training trajectories, 8,096 low speed frames')
if __name__=='__main__':main('--verify' in sys.argv)
