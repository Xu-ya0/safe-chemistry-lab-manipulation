"""Within-state visual input interventions at P9 training starts only."""
import sys
from pathlib import Path
import numpy as np
from p9.protocol import SCENES,REPS,digest,folder,training,ROOT,LAB,weights,atomic,dump,U
from p9.opening import sha
from p1.report import read,table,write,TASKS
from p5.verify_results import csv_matches

D=Path(__file__).resolve().parent
CAMS=('camera_1_rgb','camera_2_rgb')
MODES=('same','cam1','cam2','pair','box3','box5','shift3','shift5')
CASES=('A','again','only1','only2','B','A3','B3','A5','B5')
NAMES=dict(same='同图同随机数',cam1='仅换相机一',cam2='仅换相机二',pair='两路都换',
           box3='两次各做 3×3 均值',box5='两次各做 5×5 均值',
           shift3='同图做 3×3 均值的偏移',shift5='同图做 5×5 均值的偏移')


def source(t):
    meta=read(ROOT/'manifest.json')
    rec=[]
    for rep in REPS:
        base=folder(rep,t,'ours')
        done=read(base/'complete.json')
        assert done['audit']==digest(base/'verified.json')
        assert done['identity']==[t,'ours',rep,meta['tag']]
        rows=read(base/'verified.json')['rows'][:24]
        assert len(rows)==24 and tuple(r['seed'] for r in rows)==training(t,rep)
        for j,r in enumerate(rows):
            assert r['phase']=='train' and r['episode']==j and r['arm']=='ours'
            assert r['opening']['cache']==digest(ROOT/'opening'/t/f"{r['seed']}.npz")
            assert r['sha']==digest(base/f'ep{j:04d}.npz')
            rec.append((base,r))
    assert len({r['seed'] for f,r in rec})==48
    return rec


def trace(base,r):
    with np.load(base/f"ep{r['episode']:04d}.npz",allow_pickle=False) as z:
        x=z['trace'][:20]
        q=x[8:11,84:92].astype(np.float32)[None]
        assert sha(q)==r['opening']['second']['pose']
        assert sha(x[:10,:8].astype(np.float32))==r['opening']['plan']
        assert sha(x[10:20,:8].astype(np.float32))==r['opening']['second']['plan']
        assert x[0,83]==2 and not x[:11,16].any()
        return x,z['physical'][2:13,:6]


def frozen(make=False):
    files=[D/v for v in ('plan.md','check.py','capture.py','run.sh')]
    files+=[U/'p1/launch.py',U/'p9/opening.py',ROOT/'collection.json',ROOT/'manifest.json',LAB/'main.py',
            LAB/'utils/camera_utils.py',LAB/'tasks/base_task.py',LAB/'tasks/press_task.py',
            LAB/'tasks/close_task.py',LAB/'controllers/inference_engines/base_inference_engine.py',
            LAB/'controllers/inference_engines/local_model_inference_engine.py']
    pilot=read(ROOT/'manifest.json')
    tasks={}
    for t in SCENES:
        files.append(LAB/'config'/f'level1_{t}.yaml')
        for f in ('policy.ckpt','policy.yaml','normalize.ckpt'):
            w=weights(t)/f
            assert pilot['inputs'][str(w.relative_to(U))]==digest(w)
            files.append(w)
        tasks[t]=[dict(rep=r['rep'],episode=r['episode'],seed=r['seed'],sha=r['sha'],cache=r['opening']['cache'])
                  for base,r in source(t)]
    spec=dict(files={str(p.relative_to(U.parent)):digest(p) for p in files},tasks=tasks,train_only=True,
              modes=list(CASES),outcomes=False)
    m=D/'frozen.json'
    if make and not m.exists():
        dump(m,spec)
    assert read(m)==spec
    return digest(m)


def compare(t,base,r,f,tag):
    seed=r['seed']
    x,world=trace(base,r)
    orig=r['opening']
    with np.load(f,allow_pickle=False) as z:
        assert int(z['seed'])==seed and str(z['tag'])==tag and tuple(z['cases'])==CASES
        assert z['images'].shape==(2,2,1,3,3,256,256) and z['images'].dtype==np.uint8
        assert z['plans'].shape==(len(CASES),10,8) and np.isfinite(z['plans']).all()
        assert sha(z['initial'])==orig['plan']
        assert sha(z['cpu'])==orig['second']['cpu'] and sha(z['gpu'])==orig['second']['gpu']
        pose_err=float(abs(z['q']-x[None,:11,84:92]).max())
        scene_err=float(abs(z['scene']-world[None]).max())
        assert pose_err<=1.e-7 and scene_err<=1.e-6,(t,seed,pose_err,scene_err)
        assert all(sha(q.astype(np.float32)[None,8:11])==orig['second']['pose'] for q in z['q'])
        imgs=z['images'].astype(float)
        mae=np.abs(imgs[0]-imgs[1]).mean(axis=(1,2,3,4,5))
        plans={k:p for k,p in zip(CASES,z['plans'].astype(float),strict=True)}
        out=dict(task=t,rep=r['rep'],seed=seed,pose_err=pose_err,scene_err=scene_err,
                 mae1=float(mae[0]),mae2=float(mae[1]),identical=int(np.array_equal(plans['A'],plans['again'])),
                 source=digest(f))
        for k,distinct in zip(MODES,[('A','again'),('A','only1'),('A','only2'),('A','B'),
                                        ('A3','B3'),('A5','B5'),('A','A3'),('A','A5')],strict=True):
            v=(plans[distinct[1]]-plans[distinct[0]])[:,:7]*1000
            out[k]=float(np.linalg.norm(v[0]))
            out[k+'_rms']=float(np.sqrt((v*v).mean()))
        return out


def report(data):
    results=[]
    doc=['# 双路相机输入对第二次规划的影响','',
         '原训练布局各重复采集两次。固定第二次规划的姿态及推理随机状态，单独替换相机观测。每项任务 48 个训练起点。统计两次计划首动作中七个关节的差向量范数，单位毫弧度。末列按连续 10 个动作、7 个关节计算均方根，再取场景中位数。','']
    for t in SCENES:
        g=[r for r in data if r['task']==t]
        assert len(g)==48
        same=sum(r['identical'] for r in g)
        med=lambda k:float(np.median([r[k] for r in g]))
        doc.extend(['## '+TASKS[t],'',
            f"相同输入复算时，{same}/48 个起点的整段计划完全相同。两路图像的平均绝对像素差取场景中位数，分别为 {med('mae1'):.3f} 和 {med('mae2'):.3f}，像素值范围 0 到 255。",'',
            '|比较|首动作中位数|首动作 P90|十步均方根中位数|','|---|---:|---:|---:|'])
        for k in MODES:
            q=float(np.quantile([r[k] for r in g],.9))
            m=med(k)
            cost=med(k+'_rms')
            results.append(dict(task=t,mode=k,n=len(g),identical=same,median=m,p90=q,rms=cost,
                                camera_1=med('mae1'),camera_2=med('mae2')))
            doc.append(f"|{NAMES[k]}|{m:.4f}|{q:.4f}|{cost:.4f}|")
        doc.append('')
        if same<48:
            doc+=['相同输入重复推理出现差异，不单独归因于相机。','']
        else:
            for k in ('3','5'):
                gain=med('pair')-med('box'+k)
                shift=med('shift'+k)
                verdict='不建议把这个滤波直接接入原策略。' if shift>gain else '是否改善任务表现仍需独立闭环检验。'
                doc.append(f"采用 {k}×{k} 均值时，重复采集的首动作差异中位数减少量为 {gain:+.3f} mrad，原图加滤波的首动作偏移中位数为 {shift:.3f} mrad。{verdict}")
                doc.append('')
    doc+=['两组图像是新采集的训练观测。提供的是给定姿态、同一随机状态下的输入对照。此前的困难位置只保留了第二次规划时的图像摘要，不能据此还原当时改变了哪几个像素，或断言哪一帧导致任务失败。这里只执行原轨迹前 10 个动作，未产生新的成功率，也未将图像处理用于原实验。','',
          '[方案](plan.md) · [记录](cases.csv) · [汇总](summary.csv) · [原同权复跑](../../repeat/README.md) · [同一状态换权重](../replan.md)']
    return results,'\n'.join(doc)+'\n'


def main(check):
    tag=frozen()
    cases=[]
    for t in SCENES:
        d=D/t
        meta=read(d/'done.json')
        assert meta['tag']==tag and len(meta['outputs'])==48
        for base,r in source(t):
            f=d/f"{r['seed']}.npz"
            q=compare(t,base,r,f,tag)
            assert meta['outputs'][f.name]==q['source']
            cases.append(q)
    assert len(cases)==96
    stats,doc=report(cases)
    for name,rs in [('cases',cases),('summary',stats)]:
        f=D/(name+'.csv')
        if not f.exists() and not check:
            table(f,rs)
        csv_matches(f,rs)
    f=D/'README.md'
    if not check and not f.exists():
        write(f,doc)
    assert f.read_text()==doc
    print('Verified 96 training starts, rendered twice. Identical-input plans:',sum(r['identical'] for r in cases))


if __name__=='__main__':
    if '--freeze' in sys.argv:
        for t in SCENES:
            for b,r in source(t):
                trace(b,r)
        print('Training starts verified. Manifest:',frozen(True))
    else:
        main('--verify' in sys.argv)
