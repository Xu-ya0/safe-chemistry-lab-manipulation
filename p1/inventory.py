from p1.protocol import *
from dataclasses import asdict
def make_manifest():
    paths=[HERE/x for x in ['controller.py','actuation.py','direction.py','sensors.py','qp.py','response.json','identify.py','probe.py','probe.sh','schedule.py','protocol.py','profiles.json','calibration.py','bridge.py','launch.py','run.sh','worker.sh']]
    paths+=[U/s for s in ('suite/algorithms.py','residual.py','critic.py','diagnostics/profile_press.pt','diagnostics/profile_drawer.pt')]
    enc=U.parent/'Our-V1-Contact/encoder_v1'
    paths+=[enc/'network.py',enc/'data.py',LAB/'main.py']
    paths+=list((LAB/'controllers').glob('*controller.py'))
    paths += [LAB/'controllers/atomic_actions/press_controller.py',LAB/'controllers/robot_controllers/trajectory_controller.py']
    paths += [LAB/'tasks'/n for n in ['base_task.py','open_close_task.py','press_task.py','single_object_task.py']]
    paths += [HERE/'probes'/t/n for t in SCENES for n in ['records.json','done.json']]
    for t in ['drawer','press']:
        paths.extend(enc/f'loto/models/without_{t}_{seed}.pt' for seed in (42,73,109))
    for t in SCENES:
        paths.extend(weights(t)/k for k in ('policy.ckpt','normalize.ckpt','policy.yaml'))
        paths.append(LAB/'config'/f'level1_{t}.yaml')
    return dict(files={str(p):digest(p) for p in sorted(paths)},arms={k:asdict(v) for k,v in ARMS.items()},
                train=64,batch=BATCH,eval=EVAL,reps=list(REPS),scenes=SCENES,limit=LIMIT,soft=SOFT,delta=DELTA,
                train_seed=421234,eval_seed=490123,seed_stride=100000,cost_budget=BUDGET,horizon=H,
                barrier_alpha=CBF_ALPHA,event_cost='first peak > 10N, once',guard='none',raw_actor_dim=152,
                step_radius=.06,shared_step_rule='load>0 or encoder_mode!=0',
                train_probe_ids='P0 training only, not used for policy initialization',
                success='original LabUtopia controller.is_success',guard_dt=DT)
def freeze():
    ROOT.mkdir(exist_ok=True)
    p=ROOT/'manifest.json'
    expected=make_manifest()
    if not p.exists():dump(p,expected)
    assert json.loads(p.read_text())==json.loads(json.dumps(expected)), 'protocol changed'
    return digest(p)
if __name__=='__main__':print(freeze())
