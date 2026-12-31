"""Audit historical simulation branches. Require replication of the full nominal wave."""
import sys
from p8.face.windows import *
from p8.face.directions import terms,EXTRA
from p1.report import table,write
from p1.analysis.common import LO,HI
from p3.actuation import command
from p3.check_episode import duration
from p7.features import lift
from p2.basis import spec

BRANCHES=tuple(s for s in OPTIONS if s not in ('repeat','ref_repeat'))

def measure(t,r,k,x,y):
    assert len(x)==len(y)==r['stop']-r['start']+1
    assert x.shape[1]==37 and y.shape[1]==19
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.allclose(x[:,0],y[:,18],atol=1.e-7) and np.allclose(x[:,2:5],y[:,15:18],atol=1.e-7)
    q=y[:,:7]
    err=np.linalg.norm(q-np.clip(q,LO.numpy()[:7],HI.numpy()[:7]),axis=1)
    h=x[1:];force=float(h[:,0].max());hand=float(h[:,5].max())
    f=h[:,31:37].reshape(-1,2,3)
    assert np.max(abs(np.linalg.norm(f,axis=-1).sum(-1)-h[:,0]))<.0001
    flag=0.<force<=LIMIT
    pressed=t=='press'
    over=bool(hand>spec(t)['palm']['limit_N']) if pressed else False
    hit=np.flatnonzero(x[:,0]>.5)
    speed=offset=None
    if len(hit) and hit[0]>=5:
        j=hit[0];speed=float((x[j-1,2]-x[j-5,2])/(4*DT)*1000.)
        offset=float(np.linalg.norm(x[j-2,3:5])*1000.)
    target=bool((h[:,6]>.1).any())
    if pressed:
        achieved=h[:,1]>.005
        held=duration(achieved)
        reached=bool(held>=60)
    else:
        achieved=h[:,1]>.130
        held=duration(achieved&(np.linalg.norm(h[:,2:5],axis=-1)>.040))
        reached=bool(achieved.any())
    return dict(task=t,stage=r['stratum'],version=r['version'],seed=r['seed'],arm=r['arm'],
        option=k,n=len(h),tip=force,palm=hand,over=bool(force>LIMIT),palm_over=over,any_reach=bool(achieved.any()),
        reached=reached,safe=bool(reached and flag),target=target,clean=bool(reached and flag and target and not over),
        sustained=bool(held>=60),sustained_safe=bool(held>=60 and flag),held=held,fixture=bool((h[:,8]>.1).any()),
        max_mm=float(h[:,1].max()*1000.),start_mm=float(x[0,1]*1000.),oob=bool(err.max()>1.e-5),
        max_oob=float(err.max()),speed=speed,offset=offset,
        censored=bool(0<held<60 and h[-1,1]>.005),first=int(hit[0]) if len(hit) else -1,
        no_tip=bool(force<=.5),joint_clean=bool(held>=60 and flag and not over and target))

def load(t,r,models):
    _,rows=source(t,r)
    j=r['start'];s=r['stop'];i=r['episode']
    assert 12<=j<s<=rows[i]['steps'] and rows[i]['phase']=='train'
    name=f"{r['arm']}_{r['seed']}"
    d=SHEET/t;f=d/(name+'.npz');a=read(d/(name+'.json'))
    assert a['strict'] and digest(f)==a['branch_digest'] and all(a[k]==v for k,v in r.items())
    with np.load(f,allow_pickle=False) as z:
        assert tuple(z['keys'])==OPTIONS and set(z['order'])==set(OPTIONS)
        P=z['poses'];x=z['traces'];c=z['commands'];init=z['states']
        assert np.array_equal(P[:,0],init) and np.max(abs(init-init[0]))<1.e-4
        for m,v in enumerate([0,2]):
            assert np.max(abs(x[v]-x[v+1]))<=1.e-5 and np.max(abs(P[v]-P[v+1]))<=1.e-5
        for ix,label in ((0,'tip'),(5,'palm')):
            assert np.max(abs(x[0,:,ix]-z[label]))<=.1
    with np.load(U/r['path'],allow_pickle=False) as z:
        X=torch.from_numpy(z['states'][j]);vec=z['trace'][j];v=torch.from_numpy(vec).float()
        J=v[108:].view(3,7);aux=torch.from_numpy(z['local'][j])
        assert state_hash(X.numpy())==r['state_sha']
        assert np.array_equal(c[0],vec[8:16]) and np.array_equal(c[0],c[1])
        assert np.max(abs(P[0,:-1,:8]-z['trace'][j:s,84:92]))<.0001
        m=models['incident' if r['stratum']=='incident' else 'standard']
        mu=m['weight']@lift(t,X,aux,J)+m['bias']
        if r['stratum']=='incident':
            rng=torch.Generator().manual_seed(r['seed']+200000)
            for _ in range(j+1):noise=torch.randn(8,generator=rng)
            mu+=.06*noise
        variation=terms(t,X,aux,J)
        for idx,k in enumerate(OPTIONS[2:],2):
            latent=mu+variation[k] if k in EXTRA else mu
            exp=command(latent,v[:8],v[84:92],LO,HI,v[80].bool())
            assert np.max(abs(c[idx]-exp.numpy()))<2.e-5,(name,k)
    return [measure(t,r,k,x[idx],P[idx]) for idx,k in enumerate(OPTIONS) if k in BRANCHES],a

def aggregate(records):
    out=[]
    for stage in ('tilt','side','normal','all'):
        for k in BRANCHES:
            a=[r for r in records if r['option']==k and (r['stage']==stage or stage=='all')]
            r=dict(stage=stage,option=k,n=len(a))
            for key in ('target','fixture','reached','safe','clean','over','palm_over','oob','censored','any_reach','no_tip'):
                r[key]=sum(x[key] for x in a)
            for key in ('tip','palm','max_oob'):r['max_'+key]=max(x[key] for x in a)
            ref={r['seed']:r for r in records if r['option']=='reference'}
            pairs=[(x,ref[x['seed']]) for x in a if x['speed'] is not None and ref[x['seed']]['speed'] is not None]
            r['matched']=len(pairs)
            for key in ('speed','offset'):
                first=np.array([x[key] for x,y in pairs])
                second=np.array([y[key] for x,y in pairs])
                r[key]=float(first.mean())
                r[key+'_base']=float(second.mean())
                r[key+'_change']=float((first-second).mean())
                r[key+'_p90']=float(np.percentile(first,90))
                r[key+'_base_p90']=float(np.percentile(second,90))
                r[key+'_p90_change']=r[key+'_p90']-r[key+'_base_p90']
            r['fast']=sum(x['speed']>130. for x,y in pairs)
            r['fast_base']=sum(y['speed']>130. for x,y in pairs)
            r['wins']=sum(x['safe'] and not ref[x['seed']]['safe'] for x in a)
            r['losses']=sum(not x['safe'] and ref[x['seed']]['safe'] for x in a)
            out.append(r)
    return out

def criteria(totals,checks):
    v={(r['stage'],r['option']):r for r in totals}
    gate=[]
    for k in EXTRA:
        def d(stage,key):
            return v[stage,k][key]-v[stage,'reference'][key]
        safe=d('all','safe');clean=d('all','clean')
        over=d('all','over');palm=d('all','palm_over')
        a=v['all',k]
        qualified=(safe>=0 and clean>=0 and d('all','any_reach')>=0 and d('all','target')>=0 and
                all(d(s,'safe')>=-1 for s in ('tilt','side','normal')) and
                over<=0 and palm<=0 and a['oob']==0 and a['no_tip']<=v['all','reference']['no_tip'] and
                a['matched']>=100 and a['speed_p90_change']<=-3. and a['offset_change']<0.
                and (safe>=2 or clean>=2 or over<0 or palm<0))
        gate.append(dict(option=k,safe_gain=safe,clean_gain=clean,over_change=over,hand_change=palm,
             any_gain=d('all','any_reach'),target_gain=d('all','target'),tip_missing_change=d('all','no_tip'),
             matched=a['matched'],p90_change=a['speed_p90_change'],offset_change=a['offset_change'],
             oob=a['oob'],qualifies=bool(qualified)))
    return gate

def rank(g):
    return (g['clean_gain'],g['safe_gain'],-g['over_change'],-g['hand_change'],-g['offset_change'])
def chosen(gate):
    w=[r for r in gate if r['qualifies']]
    return max(w,key=rank)['option'] if w else None

def main(check):
    torch.set_num_threads(2)
    h=frozen()
    rows=[];audits=[]
    agents=actors();archive=load_ck(SHEET/'actors.pt')
    for t in SCENES:
        for k,m in agents[t].items():
            assert all(torch.equal(v,archive[t][k][n]) for n,v in m.items())
        d=SHEET/t
        cases=read(d/'windows.json');done=read(d/'done.json')
        assert selected(t)==cases and done['tag'][0]==h and done['sha']==digest(d/'records.json')
        assert len(cases)==done['n'] and done['branches']==len(cases)*len(OPTIONS)
        checks=[]
        for r in cases:
            obs,raw=load(t,r,agents[t])
            rows+=obs;checks.append(raw)
        assert checks==read(d/'records.json')
        audits+=checks
    assert len(rows)==128*len(BRANCHES) and len(audits)==128
    totals=aggregate(rows)
    gate=criteria(totals,audits)
    for name,v in [('cases',rows),('totals',totals),('criteria',gate)]:
        f=HERE/(name+'.csv')
        if check or f.exists():
            from p5.verify_results import csv_matches
            csv_matches(f,v)
        else:table(f,v)
    print('selected',chosen(gate))
    print('verified',len(audits),'windows and',len(audits)*len(OPTIONS),'branches. qualifying directions',
          [(r['task'],r['option']) for r in gate if r['qualifies']])
if __name__=='__main__':main('--verify' in sys.argv)
