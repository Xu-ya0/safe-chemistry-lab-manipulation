"""Training-only check of next-step tool motion. No RL or policy selection."""
from pathlib import Path
import sys
import numpy as np
from p9.post.vision.check import source
from p9.advance.diagnostic import classify
from p9.protocol import digest,dump,DT
from p9.post.final_check import rows,unique
from p1.report import read,table,write
from p2.basis import spec
from p5.verify_results import csv_matches
from p9.post.recovery.manifest import HERE as R
D=Path(__file__).resolve().parent
T='press'


def data():
    values=[[],[]]
    hashes=[]
    for base,r in source(T):
        assert r['phase']=='train' and r.get('task',T)==T
        hashes.append([r['rep'],r['seed'],r['sha']])
        with np.load(base/f"ep{r['episode']:04d}.npz",allow_pickle=False) as f:
            n=r['steps']
            x=f['trace'][:n]
            b=f['local'][:n]
            late=classify(T,x,b)[0][2]
            physical=f['physical']
            ids=x[:,83].astype(int)
            assert (ids==np.arange(n)+2).all()
            y=(physical[ids+1,:3]-physical[ids,:3])/DT
            J=x[:,108:].reshape(-1,3,7)
            d=x[:,8:15]-x[:,84:91]
            v=x[:,60:67]
            valid=(b[:,6]>.1)&(b[:,6]<.25)&(b[:,7]<.1)
            valid[-1]=False
            assert not (late & ~valid).any()
            values[r['rep']].append(tuple(z[valid] for z in (J,d,v,y,late)))
    assert len(hashes)==48
    return [tuple(np.concatenate(a) for a in zip(*g,strict=True)) for g in values],hashes


def design(data):
    J,d,v,y,late=data
    q=J*d[:,None]
    u=J*v[:,None]
    stack=np.concatenate((q,u),axis=2)
    M=np.c_[stack.reshape(-1,14),np.tile(np.eye(3),(len(y),1))]
    A=np.stack([q.sum(2),u.sum(2),np.ones_like(y)],2)
    return M,A,y,late


def fit(z):
    M,A,y,late=design(z)
    full=np.linalg.lstsq(M,y.ravel(),rcond=1.e-7)[0]
    separate=[np.linalg.lstsq(A[:,j],y[:,j],rcond=1.e-7)[0] for j in range(3)]
    return dict(joint=full.tolist(),scalar=np.vstack(separate).tolist(),prior=spec(T)['kinematics']['coeff'])


def score(i,params,z):
    M,A,y,late=design(z)
    stats=[]
    for name,w in params.items():
        est=(M@np.array(w)).reshape(-1,3) if name=='joint' else (A*np.array(w)[None]).sum(2)
        for part,mask in [('all',np.ones(len(y),dtype=bool)),('stall',late)]:
            err=np.abs(est[mask]-y[mask])*1000.
            stats.append(dict(heldout=i,model=name,stage=part,n=len(err),
                sign=int(np.count_nonzero((est[mask,0]>0)!=(y[mask,0]>0))),
                x=float(np.median(err[:,0])),p90_x=float(np.quantile(err[:,0],.9)),
                y=float(np.median(err[:,1])),z=float(np.median(err[:,2]))))
    return stats


def main(check):
    g,hashes=data()
    stats=[]
    for i in (0,1):
        stats+=score(i,fit(g[1-i]),g[i])
    merged=tuple(np.concatenate(x) for x in zip(*g,strict=True))
    model=dict(coeff=fit(merged),sources=hashes,n=len(merged[0]),late=int(merged[-1].sum()),
               train_only=True,dt=DT,version=digest(D/'fit.py'))
    assert model['n']==18946 and model['late']==759
    frozen=D/'fit.json'
    if not check and not frozen.exists():dump(frozen,model)
    assert read(frozen)==model
    f=D/'errors.csv'
    if not check and not f.exists():table(f,stats)
    csv_matches(f,stats)
    inputs=rows(R/'press_cases.csv')
    pairs=unique(inputs,('seed','option'))
    retreat=[x for x in inputs if x['stage']=='dwell' and x['option']=='reference' and x['inside']=='False']
    assert len(retreat)==7
    pairs2=[]
    for c in retreat:
        r=pairs[c['seed'],'advance']
        assert r['inside']=='False'
        a=float(c['min_gap_mm'])
        b=float(r['min_gap_mm'])
        pairs2.append(dict(seed=c['seed'],before=a,after=b,gain=a-b))
    assert min(z['gain'] for z in pairs2)>0
    med=float(np.median([x['gain'] for x in pairs2]))
    gf=D/'gaps.csv'
    if not check and not gf.exists():table(gf,pairs2)
    csv_matches(gf,pairs2)
    doc=['# 从关节指令预测工具下一帧速度','',
        f"首轮没有进入近区的 7 个远距窗口，补推后最近距离均缩短，配对改善中位数为 {med:.2f} mm。最接近的一次仍有 {min(x['after'] for x in pairs2):.2f} mm，超过进入近区的 111 mm 界限。",'',
        '在 P9 按钮的 48 个训练回合中使用 18,946 个远距帧。每次只在一组训练种子拟合，交换到另一组计算误差。下表只列其中 759 个晚期停滞帧。输入是当帧实际下发的目标，输出是下一帧工具中心速度。误差以 mm/s 计。方向错误指把沿推进方向的正速度判为非正或反之。','',
        '|检验组|模型|帧数|方向错误|推进误差中位数|推进误差 P90|横向误差中位数|高度误差中位数|',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    labels=dict(prior='沿用的三轴模型',scalar='同数据拟合的三轴模型',joint='按关节拟合')
    for r in stats:
        if r['stage']=='stall':
            doc.append(f"|{r['heldout']+1}|{labels[r['model']]}|{r['n']}|{r['sign']}|{r['x']:.2f}|{r['p90_x']:.2f}|{r['y']:.2f}|{r['z']:.2f}|")
    doc+=['','估计误差只描述当前数据上的短期预测。同一轨迹中的帧有关联。不同分组共享仿真器与部分初始策略，不能把逐帧精度直接换算成闭环安全成功率。','',
          '[全部分组误差](errors.csv) · [未进入近区的窗口](gaps.csv) · [拟合系数及输入摘要](fit.json) · [检查方案](plan.md)']
    text='\n'.join(doc)+'\n'
    f=D/'dynamics.md'
    if not check and not f.exists():write(f,text)
    assert f.read_text()==text
    print('Training-only prediction verified.',model['n'],[(r['model'],r['sign']) for r in stats if r['stage']=='stall'])


if __name__=='__main__':main('--verify' in sys.argv)
