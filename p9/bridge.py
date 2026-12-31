"""Atomic post-episode snapshots include pending transitions and optimizer state."""
import os,random,json
import numpy as np
import torch
from p9.protocol import *
from p9.controller import Policy as Prefix
from p2.objects import Reporter, pair_strength, consistency, CONTACT
from p2.basis import spec
from p3.basis import AUX
from p2.features import KEYS
from p9.opening import FirstPlan
from p1.sensors import Monitors

COLUMNS=['dp'+str(i) for i in range(8)]+['cmd'+str(i) for i in range(8)]+[
'force','risk','mode','verified','progress','phase','forecast','ttc','gap','margin','margin_prev',
'aux_peak','aux_impulse','vc','sigma','dev','slack','ball_slack','degenerate','b']+[
'normal_jac'+str(i) for i in range(7)]+['delta'+str(i) for i in range(7)]+['pre'+str(i) for i in range(7)]+[
'x','y','z']+['v'+str(i) for i in range(7)]+['tau'+str(i) for i in range(7)]+['fx1','fy1','fz1','fx2','fy2','fz2','limited','tracking','cmd_speed','force_idx']+['q'+str(i) for i in range(8)]+['mu'+str(i) for i in range(8)]+['sample'+str(i) for i in range(8)]+['J'+str(i) for i in range(21)]
class Session:
    def __init__(self,out,task,arm,rep,tag):
        self.out,self.task,self.arm,self.rep=out,task,arm,rep
        self.identity=(task,arm,rep,tag)
        torch.set_num_threads(2)
        torch.manual_seed(init_seed(rep))
        self.test=os.environ.get('P9_TEST','')
        if self.test:
            assert self.test.replace('_','').isalnum() and out.is_relative_to(HERE/'tests'/self.test)
        else:assert out==folder(rep,task,arm)
        if arm in ('prefix','guide'):
            self.policy=Prefix(task,'ablate')
        else:
            from p9.controller import Policy
            self.policy=Policy(task,arm)
        self.ntrain=ARMS[arm].train;self.total=BATCH if arm=='prefix' else self.ntrain+EVAL
        if self.test:self.total=int(os.environ['NUM'])
        self.rows=[];self.updates=[];self.pending=[]
        self.out.mkdir(exist_ok=True,parents=True)
        if (out/'resume.pt').exists():
            ck=torch.load(out/'resume.pt',weights_only=True,map_location='cpu')
            assert self.identity==ck['identity'],'protocol mismatch'
            self.rows,self.updates,self.pending=ck['rows'],ck['updates'],ck['pending']
            self.policy.restore(ck['policy'])
            self.validate()
            self.publish()
    def seed_for(self,i):
        if self.test:return 11371000+100000*self.rep+i
        return seed_at(self.rep,self.ntrain,i,self.task)
    @property
    def i(self):return len(self.rows)
    @property
    def training(self):return self.i<self.ntrain
    def validate(self):
        assert self.i<=self.total
        if self.arm=='prefix':
            assert len(self.pending)==self.i and not self.updates
        else:
            assert len(self.updates)==self.policy.n_updates==min(self.i,self.ntrain)//BATCH
            assert len(self.pending)==min(self.i,self.ntrain)%BATCH
        for i,r in enumerate(self.rows):
            assert r['episode']==i and r['seed']==self.seed_for(i)
            assert r['phase']==('train' if i<self.ntrain else 'eval')
            assert (self.out/f'ep{i:04d}.npz').is_file()
    def publish(self):
        jsonl(self.out/'episodes.jsonl',self.rows)
        jsonl(self.out/'updates.jsonl',self.updates)
        if self.ntrain and self.i>=self.ntrain and not (self.out/'residual.pt').exists():
            atomic(self.out/'residual.pt',lambda f:torch.save(self.policy.state(),f))
        dump(self.out/'progress.json',dict(completed=self.i,updates=len(self.updates),total=self.total))
    def commit(self,row,ep,trace,forces,initial):
        if self.training:
            self.pending.append(ep)
            if self.arm!='prefix' and len(self.pending)==BATCH:
                u=self.policy.update(self.pending);self.pending=[]
                self.updates.append(u)
        path=self.out/f'ep{self.i:04d}.npz'
        self.rows.append(row)
        json.dumps([self.rows,self.updates],allow_nan=False)
        table=sorted(self.events)
        events=[[j,*r] for j,key in enumerate(table) for r in self.events[key]]
        diagnostics=self.policy.audit(ep)
        atomic(path,lambda f:np.savez_compressed(f,**diagnostics,trace=trace,forces=forces,initial=initial,columns=COLUMNS,
            aux_forces=np.asarray(self.extra),physical=np.stack(self.physical),layout=self.layout,
            gripper=np.stack(self.gripper),
            pairs=np.array(table,dtype=str).reshape(-1,4),impulses=np.array(events,dtype=float).reshape(-1,5),
            probabilities=np.stack(self.prob),probabilities_base=np.stack(self.prob0),prediction_keys=KEYS,
            local=np.stack(self.local),local_keys=AUX,states=np.stack(self.state_log),
            rewards=np.array([float(i[1]) for i in ep]),costs=np.array([i[2] for i in ep])))
        snap=dict(identity=self.identity,rows=self.rows,updates=self.updates,pending=self.pending,policy=self.policy.state())
        atomic(self.out/'resume.pt',lambda f:torch.save(snap,f))
        self.publish()
        if len(self.rows)<=self.ntrain and not self.pending:
            b=self.out/'backup';b.mkdir(exist_ok=True)
            dest=b/f'update_{self.policy.n_updates:02d}.pt'
            if not dest.exists():os.link(self.out/'resume.pt',dest)
        print('COMMITTED',self.i,self.total,row['phase'],row['success'],row['peak'],flush=True)
    def begin(self):
        seed=self.seed_for(self.i)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        self.policy.begin(seed)
        self.opening.begin(seed)
        self.layout=None;self.events={};self.pair_log=[];self.physical=[];self.gripper=[]
        self.prob=[];self.prob0=[];self.local=[];self.state_log=[]
        self.breached=False;self.extra=[];self.origin=None;self.ep=[];self.logs=[];self.previous=None
        self.energy=self.work=self.best=0.;self.peaks=[];self.initial=None
        print('BEGIN',self.i,seed,flush=True)

class Bridge(Session):
    def __init__(self,cfg,robot,world,out,engine):
        from utils.object_utils import ObjectUtils
        from isaacsim.core.prims import RigidPrim
        self.get=ObjectUtils.get_instance().get_object_xform_position
        self.cfg,self.r=cfg,robot
        self.press=cfg.controller_type=='press'
        assert abs(world.get_physics_dt()-DT)<1e-6
        self.tips=world.scene.add(RigidPrim('/World/Franka/panda_.*finger',name='verified_tips',track_contact_forces=True))
        self.monitors=Monitors(world,cfg)
        super().__init__(out,os.environ['SCENE'],os.environ['ARM'],int(os.environ['REP']),os.environ['TAG'])
        assert self.i==int(os.environ['START_AT']) and self.total==cfg.max_episodes
        self.reporter=Reporter(self.task)
        self.opening=FirstPlan(engine,self.task,os.environ['TAG'],self.test)
        self.palm_limit=spec(self.task)['palm']['limit_N']
    def prime_if_needed(self,task,world):
        # The preceding layout can influence floating-point reset state.
        # Match the predecessor of the other arms at the guide-only evaluation
        # boundary and at a restart. Never run the controller or observe score.
        if self.i or (not self.test and self.arm=='guide' and self.out==folder(self.rep,self.task,self.arm)):
            prev=self.seed_for(self.i-1) if self.i else seed_at(self.rep,self.ntrain+ARMS["ours"].train,ARMS["ours"].train-1,self.task)
            random.seed(prev);np.random.seed(prev);torch.manual_seed(prev)
            task.reset()
            for _ in range(5):world.step(render=False)

    def control(self,state,action):
        r=self.r;get=self.get
        h=np.asarray(state['object_position']);g=get('/World/Franka/panda_hand/tool_center')
        if self.origin is None:
            self.origin=h.copy();self.initial=np.r_[h,g,state['joint_positions']]
            self.layout=np.stack([h,get(self.cfg.distractor_button1_path),
                                  get(self.cfg.distractor_button2_path)]) if self.press else h[None].copy()
        dx=get(self.cfg.sub_obj_path)[0]-.4 if self.press else np.linalg.norm(h-self.origin)
        f=np.asarray(self.tips.get_net_contact_forces(dt=DT)).reshape(2,3)
        load=float(np.linalg.norm(f,axis=-1).sum())
        self.peaks.append(load)
        obs=self.monitors.read()
        self.extra.append(obs)
        parts,pair_rows=self.reporter.read()
        self.pair_log.append(parts)
        for key,val in pair_rows:self.events.setdefault(key,[]).append([len(self.peaks)-1,*val])

        v=r.get_joint_velocities()[:7].astype(float)
        tau=r.get_measured_joint_efforts()[:7].astype(float)
        self.physical.append(np.r_[g,h,dx,v,tau,f.flatten()])
        self.gripper.append(np.array(state['gripper_position'],dtype=float,copy=True))
        potential=.15*np.exp(-np.linalg.norm(g-h)/.08)+.35*np.clip(dx/(.005 if self.press else .13),0.,1.)
        if self.previous is not None:
            positive=np.maximum(0,tau*v)
            self.energy+=float((positive/.8+.015*tau*tau+.1*v*v).sum()*DT)
            self.work+=float(positive.sum()*DT)
            info=self.previous['transition'];info['post_load']=load
            info['post_tips']=torch.as_tensor(f.copy(),dtype=torch.float32)
            info['post_hand']=float(np.linalg.norm(obs[0]))
            reward=float(max(0.,potential-self.best))
            info['post_progress']=float(dx)
            event=float(load>LIMIT and not self.breached)
            self.breached |= load>LIMIT
            self.ep.append((info,reward,event));self.previous=None
        self.best=max(self.best,potential)
        if action is None:return
        q=state['joint_positions'][:8]
        view=r._articulation_view
        j=view.get_jacobians()[0,list(view.body_names).index('panda_hand')-1,:,:7]
        offset=g-get('/World/Franka/panda_hand')
        J=j[:3]+np.cross(j[3:].T,offset).T
        lo,hi=view.get_dof_limits()[0,:8].T
        cmd=np.array(action.joint_positions[:8],float)
        a,info=self.policy.step(cmd,q=q,xyz=g-h,progress=dx,forces=f,jac=J,vel=v,tau=tau,
                                lower=lo,upper=hi,explore=self.training,palm=obs[0],layout=self.layout)
        if self.arm != 'raw_dp':
            action.joint_positions=np.r_[a,a[-1]]
        t=info['transition']
        self.prob.append(t['P'].numpy());self.prob0.append(info['context_free'].numpy())
        self.local.append(t['aux'].numpy());self.state_log.append(t['state'].numpy())
        # Preserve force_idx=83 for comparison with historical traces. Unused
        # shield fields are explicit zeros. Independent monitor data use a separate array.
        gap=float(t['aux'][6])
        self.logs.append(np.r_[cmd,a,load,info['risk'],t['mode'],0,dx,0,0,0,gap,
            np.zeros(11),J[0],a[:7]-q[:7],a[:7]-q[:7],g-h,v,tau,f.flatten(),
            t['limited'],0,0,len(self.peaks)-1,q,t['mu'].numpy(),t['a'].numpy(),J.flatten()])
        self.previous=info
    def save(self,ok):
        if not self.ep:raise RuntimeError('no completed transitions')
        peak=max(self.peaks);near=peak>0;exceed=peak>LIMIT
        info,r,c=self.ep[-1];self.ep[-1]=(info,r+float(ok and near),c)
        x=np.asarray(self.logs);y=np.asarray(self.peaks)
        assert x.shape[1]==len(COLUMNS) and np.isfinite(x).all() and np.isfinite(y).all()
        # A pre-command violation is a measurement/protocol problem, never silently
        # shift it onto an unrelated action. No hold penalty or per-step cost.
        assert sum(k[2] for k in self.ep)==int(exceed)
        extra=np.linalg.norm(np.asarray(self.extra),axis=2)
        assert extra.shape==(len(y),2)
        assert np.array_equal(x[:,16],y[x[:,83].astype(int)])
        assert np.all(x[:,19]==0) and np.array_equal(x[:,43:50],x[:,50:57])
        row=dict(phase='train' if self.training else 'eval',episode=self.i,seed=self.seed_for(self.i),
            success=bool(ok),contact=near,contact_0p1=peak>.1,peak=peak,limit=LIMIT,exceed=exceed,
            safe=bool(ok and near and not exceed),ok_no_exceed=bool(ok and not exceed),
            energy=self.energy,work=self.work,steps=len(self.ep),impulse=float(np.maximum(0.,y-LIMIT).sum()*DT),
            soft_impulse=float(np.maximum(0.,y-SOFT).sum()*DT),cost=float(exceed),pre=0,post=0,commands=len(x),
            guard_penalty=0.,max_slack=0.,infeasible=0,hand_peak=float(extra[:,0].max()),
            button_peak=float(extra[:,1].max()) if self.press else None,zero_tip_success=bool(ok and not near),
            reward_sum=sum(v[1] for v in self.ep),max_progress=float(x[:,20].max()))
        pair=np.stack(self.pair_log)
        error,_=consistency(pair,np.stack(self.physical)[:,21:27].reshape(-1,2,3),
                            np.asarray(self.extra)[:,0])
        levels=pair_strength(pair)
        target=bool(levels[:,:2].max()>CONTACT)
        non_target=bool(levels[:,2:].max()>CONTACT)
        palm_over=bool(self.palm_limit is not None and row['hand_peak']>self.palm_limit)
        assert self.opening.calls>0 and self.opening.record
        # Keep any unmatched contact visible in the audit rather than deleting
        # episodes from the primary evaluation. Stop on major instrumentation errors.
        if error>.01:print('OBJECT_CHANNEL_MISMATCH',self.i,error,flush=True)
        row.update(pair_error=error,pair_ok=bool(error<=.01),target=target,non_target=non_target,
                   tip_target=bool(levels[:,0].max()>CONTACT),palm_target=bool(levels[:,1].max()>CONTACT),
                   fixture=bool(levels[:,2].max()>CONTACT),distractor=bool(levels[:,3].max()>CONTACT),
                   palm_over=palm_over,palm_limit=self.palm_limit,any_over=bool(exceed or palm_over),
                   target_safe=bool(ok and target and not exceed and not palm_over and error<=.01),
                   opening=self.opening.record,plans=self.opening.calls)
        if not self.test:
            verify_xyz(geometry(self.task,row['seed']),self.initial[:3])
            assert self.opening.calls>=2 and 'second' in row['opening']
        self.commit(row,self.ep,x,y,self.initial)
