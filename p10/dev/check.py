"""Reconstruct P10-A probes from saved training windows. Does not launch a simulator."""
from p10.dev.manifest import *
from p9.probes.readout import measure
from p9.advance.memory import batch
from p10.pulses import detect,probe
from p3.actuation import command
from p1.analysis.common import LO,HI
import csv,io,sys,torch

LABELS={'reference':'公共初值','plus4':'正向 4 帧','minus4':'反向 4 帧','plus12':'正向 12 帧','minus12':'反向 12 帧'}
def first(x):
    return int(x.argmax()) if x.any() else -1

def publish(p,s,check):
    if not check and not p.exists():atomic(p,lambda f:f.write(s.encode()))
    assert p.read_text()==s,p

def csvtext(rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()

def verify(t,r):
    base=SHEET/t/(r['arm']+'_'+str(r['seed']))
    zpath=base.with_suffix('.npz')
    meta=read(base.with_suffix('.json'))
    assert all(meta[k]==val for k,val in r.items()) and meta['strict']
    assert digest(zpath)==meta['branch_digest']
    _,rows=source(t,r)
    assert rows[r['episode']]['phase']=='train'
    assert digest(U/r['path'])==r['sha']
    original_match(t,r,zpath)
    s,rend=r['start'],r['stop']
    with np.load(U/r['path']) as old,np.load(zpath) as f:
        plan=old['trace'][s:rend]
        previous=old['local'][:s]
        assert state_hash(old['states'][s])==r['state_sha']
        pos=f['poses']
        x=f['traces']
        ctrl=f['control']
        mode=str(f['kinds'][0])
        assert np.array_equal(x[2],x[3]) and np.array_equal(ctrl[0],ctrl[1])
        assert np.max(np.abs(x[0,1:,0]-f['tip'][1:]))<=.1
        assert np.array_equal(pos[:,0],f['states'])
        assert np.max(np.abs(x[2:,:-1,21:28]+plan[None,:,8:15]-ctrl[:,:,24:31]))<2e-7
        assert np.array_equal(f['commands'][2:],ctrl[:,0,24:32])
        assert np.all(ctrl[:,:,59].astype(bool)==ctrl[:,:,59])
        assert (np.abs(ctrl[:,:,23]-ctrl[:,:,31])==0).all()
        B=lambda v:torch.tensor(v,dtype=torch.float32)
        dp=B(plan[:,:8])
        aux=x[2:,:-1,11:21]
        n=len(plan)
        history=B(np.concatenate((np.broadcast_to(previous,(6,s,10)),aux),axis=1))
        hh=batch(t,history.reshape(-1,10),[rend]*6).reshape(6,rend,4)[:,s:]
        assert np.allclose(hh.numpy(),ctrl[:,:,60:64],rtol=1e-5,atol=1e-6)
        a=x[2,:-1];init=ctrl[0]
        k0=-1;seen=False
        for j in range(n):
            b=aux[0,j]
            seen|=(t=='close_drawer' and b[9]>.13)
            J=B(init[j,38:59]).view(3,7)
            mat=J@(dp[j,:7]-B(pos[2,j,:7]))
            event=detect(t,j,b,B(a[j,2:5]),B(a[j,31:].reshape(2,3).sum(0)),a[j,5],hh[0,j],mat,seen)
            if event is not None:
                kind,vec,scale=event
                assert kind==mode
                k0=j
                assert np.all(ctrl[:,j:,32:35]==np.array(vec)) and (ctrl[:,j:,35]==scale).all()
                break
        assert k0==init[-1,37]
        assert (mode=='none')==(k0<0)
        if k0<0:assert (ctrl[:,:,37]==-1).all() and np.all(x[2:]==x[2])
        else:
            assert (ctrl[:,:k0,37]==-1).all() and (ctrl[:,k0:,37]==k0).all()
        data=[]
        for i,tag in enumerate(OPTIONS[2:]):
            controls=ctrl[i]
            y=x[i+2]
            poses=pos[i+2]
            p=Pulse(t,tag)
            ticks=np.arange(n)
            active=(k0>=0)&(ticks>=k0)&(ticks<k0+p.length)
            assert np.array_equal(controls[:,36],active*p.sign)
            q=B(poses[:-1,:8])
            lim=B(controls[:,59]).bool()
            jac=B(controls[:,38:59]).view(-1,3,7)
            mu=B(controls[:,:8])
            actual=mu.clone()
            for j in np.flatnonzero(active):
                actual[j]=probe(mu[j],dp[j],q[j],jac[j],lim[j],vec,scale,p.sign)
            assert np.allclose(actual.numpy(),controls[:,8:16],atol=1e-6,rtol=0)
            targets=command(actual,dp,q,LO,HI,lim)
            assert np.max(np.abs(targets.numpy()-controls[:,24:32]))<1e-6
            assert np.max(np.abs(command(mu,dp,q,LO,HI,lim).numpy()-controls[:,16:24]))<1e-6
            assert (targets[:,:7]>=LO[:7]).all() and (targets[:,:7]<=HI[:7]).all()
            meas=measure(t,r,tag,y,poses)
            dd=controls[:,24:31]-controls[:,16:23]
            ch=np.linalg.norm(dd,axis=1)>1e-6
            assert not ch[~active].any()
            sign=proj=motion=0.
            if k0>=0 and active.any():
                diff=dd[k0]
                sign=p.sign
                proj=1000.*float(np.dot(vec,controls[k0,38:59].reshape(3,7)@diff))
                k=min(n,k0+p.length)
                motion=1000.*float(np.dot(vec,y[k,28:31]-a[k,28:31])) if k<n else 1000.*float(np.dot(vec,y[k,28:31]-x[2,k,28:31]))
            if tag=='ref_repeat':continue
            data.append(dict(task=t,seed=r['seed'],arm=r['arm'],start=s,stage=r['stratum'],option=tag,
                      kind=mode,trigger=k0,changed=first(ch),active=int(active.sum()),signed_mm=proj,
                      realized_mm=motion,first_over=first(y[1:,0]>10),n=n,
                      **{k:meas[k] for k in ['tip','palm','over','palm_over','any_reach','target','fixture','sustained_safe','held','max_mm','oob','inside']},
                      tip_target=bool(np.max(y[1:,6])>.1),joint_peak=float((targets[:,:7]-q[:,:7]).norm(dim=1).max())))
    return data

def total(data):
    def add(v):return sum(int(x[v]) for x in data)
    return dict(n=len(data),triggers=sum(r['trigger']>=0 for r in data),
            commands=sum(r['changed']>=0 for r in data),reached=add('any_reach'),held=add('sustained_safe'),
            over=add('over'),hand=add('palm_over'),oob=add('oob'),peak=max(x['tip'] for x in data))

def summarize(t,writeout=False,check=False):
    plans=read(SHEET/t/'windows.json')
    d=SHEET/t
    if writeout:
        done=read(d/'done.json')
        assert done['n']==len(plans) and done['branches']==8*len(plans)
        assert done['sha']==digest(d/'records.json') and done['tag'][0]==frozen() and not done['trial']
        assert done['tag'][2]==digest(d/'windows.json')
        assert read(d/'records.json')==[read(d/(r['arm']+'_'+str(r['seed'])+'.json')) for r in plans]
    data=[]
    for r in plans:
        f=d/(r['arm']+'_'+str(r['seed'])+'.json')
        if not f.exists() and not writeout:continue
        data.extend(verify(t,r))
    if not data:return [],[],[]
    allsets=['all','withdraw','other'] if t=='close_drawer' else ['all','dwell','near']
    def subset(k,r):return (k=='all' or k==r['stage'] or k=='other' and r['stage']!='withdraw' or k=='near' and r['stage']!='dwell')
    groups={v['seed']:{x['option']:x for x in data if x['seed']==v['seed']} for v in data if v['option']=='reference'}
    assert len(groups)*5==len(data)
    tot=[]
    for k in allsets:
        for tag in LABELS:
            g=[r for r in data if subset(k,r) and r['option']==tag]
            if not g:continue
            s=total(g)
            for suffix,field in [('held','sustained_safe'),('over','over'),('palm','palm_over')]:
                deltas=[int(r[field])-int(groups[r['seed']]['reference'][field]) for r in g]
                s['gained_'+suffix]=deltas.count(1)
                s['lost_'+suffix]=deltas.count(-1)
            tot.append(dict(task=t,stage=k,option=tag,**s))
    risk=[v for v in groups.values() if v['reference']['over']]
    if writeout:
        publish(HERE/(t+'_windows.csv'),csvtext(data),check)
        publish(HERE/(t+'_totals.csv'),csvtext(tot),check)
    return data,tot,risk

def main(partial=False,check=False):
    names={'close_drawer':'关抽屉','press':'按按钮'}
    torch.set_num_threads(1)
    frozen()
    doc=['# P10-A 旧计划下的物理分支','',
        '仅用历史训练窗口。每个窗口复现原记录和公共初值各两次，另试 4 个有时限的改动。正向是预设的纠偏方向，反向为物理对照。观察结束即止。除公共初值和四个动作外的分支只用于复核。此处均为窗口计数，不能当作完整任务结果。','',
        '[开发方案](plan.md) · [动作定义](../pulses.py) · [复核程序](check.py)','']
    for t in SCENES:
        data,tot,risk=summarize(t,not partial,check)
        if not data:continue
        base=[r for r in tot if r['stage']=='all']
        print(t,base[0]['n'],'verified',[(x['option'],x['held'],x['over'],x['hand']) for x in base],flush=True)
        doc+=['## '+names[t],'',
            '|分组|动作|窗口|改变指令|到位|合规保持|新增 / 丢失保持|超限|新增 / 消除超限|掌部超线|状态越界|',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in tot:
            k=dict(all='全部',withdraw='撤回',other='其余',dwell='远距',near='近距')[r['stage']]
            doc.append(f"|{k}|{LABELS[r['option']]}|{r['n']}|{r['commands']}|{r['reached']}|{r['held']}|{r['gained_held']} / {r['lost_held']}|{r['over']}|{r['gained_over']} / {r['lost_over']}|{r['hand'] if t=='press' else '—'}|{r['oob']}|")
        doc+=['','公共初值超过 10 N 的全部窗口。每格为指尖峰值 N / 最长连续达标帧。原超限按控制步计，从 0 开始。','',
              '|种子|首次超限|最早改变|初值|正向 4|反向 4|正向 12|反向 12|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for g in risk:
            ref=g['reference']
            s=min((v['changed'] for v in g.values() if v['changed']>=0),default='无')
            doc.append(f"|{ref['seed']}|{ref['first_over']}|{s}|"+'|'.join(f"{g[k]['tip']:.2f} / {g[k]['held']}" for k in LABELS)+'|')
        doc+=['',f'[全部窗口]({t}_windows.csv) · [各分组汇总]({t}_totals.csv)','']
    if not partial:publish(HERE/'README.md','\n'.join(doc),check)

if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    main('--partial' in sys.argv,'--verify' in sys.argv)
