"""Independent checks against per-physics-step observations, not aggregate logs."""
import numpy as np
from p8.protocol import DT,LIMIT,ARMS,BATCH
from p2.objects import CONTACT,decode,dominant,pair_strength,consistency
from p2.basis import spec
from p3.basis import AUX,STATE_DIM
from p3.actuation import command,alpha
from p1.analysis.common import LO,HI
import torch
from p2.features import KEYS
from p1.report import check

def duration(mask):
    z=np.r_[False,mask,False].astype(int)
    return int(np.max(np.flatnonzero(np.diff(z)<0)-np.flatnonzero(np.diff(z)>0),initial=0))

def audit(path,row,task,arm,return_data=False):
    with np.load(path,allow_pickle=False) as z:
        v={k:z[k] for k in z.files}
    x,y,v0=v['trace'],v['forces'],v['physical']
    n=row['steps'];idx=x[:n,83].astype(int)
    assert x.shape==(row['commands'],129) and len(x) in (n,n+1)
    assert all(np.isfinite(a).all() for a in v.values() if a.dtype.kind in 'if')
    assert idx[0]==2 and idx[-1]+1==len(y)-1 and np.all(np.diff(x[:,83])==1)
    assert v0.shape==(len(y),27) and v['gripper'].shape==(len(y),3)
    assert v['states'].shape==(len(x),STATE_DIM)
    assert v['probabilities'].shape==(len(x),len(KEYS)) and list(v['prediction_keys'])==KEYS
    assert v['local'].shape==(len(x),len(AUX)) and list(v['local_keys'])==AUX
    assert np.array_equal(v['probabilities'],v['states'][:,144:160])
    assert not x[:,19].any() and not x[:,31].any() and np.array_equal(x[:,43:50],x[:,50:57])
    assert row['pre']==row['post']==0 and row['guard_penalty']==0
    assert row['limit']==LIMIT
    assert row['phase'] in ('train','eval')
    if row['phase']=='eval':
        assert np.array_equal(x[:,92:100],x[:,100:108])
    elif row['episode']<BATCH:
        # All arms sample from a common fitted nonzero mean. The exact mean
        # is recomputed independently by p8.analysis before any update.
        assert arm!='dp' and np.isfinite(x[:,92:100]).all()
    if arm=='dp':
        assert not x[:,92:108].any() and np.max(abs(x[:,:8]-x[:,8:16]))<1.e-6
    else:
        assert np.array_equal(x[:,80].astype(bool),(x[:,16]>0)|(x[:,18]!=0))
        xt=torch.tensor(x,dtype=torch.float32)
        cmd=command(xt[:,100:108],xt[:,:8],xt[:,84:92],LO,HI,xt[:,80].bool())
        assert float((cmd-xt[:,8:16]).abs().max())<1.e-6
        assert torch.allclose(alpha(xt[:n,100:108]),torch.from_numpy(v['alpha']),atol=1.e-6)
    assert np.array_equal(x[:,16],y[x[:,83].astype(int)])
    assert np.array_equal(v['probabilities_base'],v['probabilities'])
    assert v['pred'].shape==(n,6) and v['dense'].shape==(n,)
    ff=y[idx+1]/LIMIT
    assert np.allclose(v['dense'],.25*np.maximum(0,ff-.70)**2+v['costs']+.50*np.maximum(0,ff-1.),rtol=1.e-5,atol=2.e-6)
    assert np.max(abs(v['local'][:,6]-x[:,24]))<1.e-6
    force=v0[:,21:27].reshape(-1,2,3)
    assert np.allclose(np.linalg.norm(force,axis=2).sum(1),y,atol=2.e-6,rtol=1.e-6)
    assert np.allclose(v0[idx,0:3]-v0[idx,3:6],x[:n,57:60],atol=1.e-9)
    assert np.array_equal(v0[idx,6],x[:n,20])
    assert np.array_equal(v0[idx,7:21],x[:n,60:74])
    if task=='press':
        assert v['layout'].shape==(3,3)
        ok=v0[:,6]>.005
    else:
        assert np.allclose(np.linalg.norm(v0[:,3:6]-v0[0,3:6],axis=1),v0[:,6],atol=1.e-9)
        ok=(v0[:,6]>.13)&(np.linalg.norm(v['gripper']-v0[:,3:6],axis=1)>.04)
    longest=duration(ok)
    assert row['success']==(longest>=60),(path,longest,row['success'])
    assert abs(row['peak']-y.max())<1.e-6 and row['exceed']==(y.max()>LIMIT)
    assert row['contact']==bool(y.max()>0)
    assert row['safe']==bool(row['success'] and 0<y.max()<=LIMIT)
    assert abs(row['impulse']-np.maximum(0.,y-LIMIT).sum()*DT)<1.e-6
    assert abs(row['soft_impulse']-np.maximum(0.,y-7.5).sum()*DT)<1.e-6
    c=v['costs']
    assert len(c)==n and c.sum()==row['cost']==int(row['exceed'])
    if c.sum():assert int(np.argmax(c))==int(np.flatnonzero(y[idx+1]>LIMIT)[0])
    assert v['rewards'].shape==(n,) and abs(v['rewards'].sum()-row['reward_sum'])<1e-6
    vel=v0[idx+1,7:14];tau=v0[idx+1,14:21]
    w=np.maximum(vel*tau,0.)
    assert abs(w.sum()*DT-row['work'])<1e-6
    assert abs((w/.8+.015*tau*tau+.1*vel*vel).sum()*DT-row['energy'])<1e-6
    hand=v['aux_forces'][:,0];peak=np.linalg.norm(hand,axis=1).max()
    assert abs(row['hand_peak']-peak)<1.e-6
    tb=spec(task)['palm']['limit_N']
    assert row['palm_limit']==tb
    assert row['palm_over']==bool(tb is not None and peak>tb)
    assert row['any_over']==bool(row['exceed'] or row['palm_over'])
    p=decode(task,len(y),v['pairs'],v['impulses'])
    err,_=consistency(p,force,hand)
    assert abs(err-row['pair_error'])<1.e-6 and row['pair_ok']==(err<=.01)
    # Keep every episode. A failed pair audit invalidates the secondary label.
    events=pair_strength(p)
    assert row['target']==bool(events[:,:2].max()>CONTACT)
    assert row['non_target']==bool(events[:,2:].max()>CONTACT)
    assert row['target_safe']==bool(row['success'] and row['target'] and not row['any_over'] and row['pair_ok'])
    for j,k in enumerate(['tip_target','palm_target','fixture','distractor']):
        assert row[k]==bool(events[:,j].max()>CONTACT)
    if return_data:
        v['pair_tensor']=p
        v['class']=dominant(p)
        v['longest']=longest
        return v
    return v['initial']

def opening_match(rows):
    first=rows[0]['opening']
    for k in ('cache','pose','cpu','gpu','plan'):
        assert all(r['opening'][k]==first[k] for r in rows),k
    assert len({r['seed'] for r in rows})==1
