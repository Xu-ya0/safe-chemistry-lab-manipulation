"""Keep LabUtopia main loop, task, expert, cameras and inference code intact."""
from pathlib import Path
import os
def change(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
s=Path('main.py').read_text()
change('"headless": False','"headless": True')
change('position=np.array(cfg.robot.position)','usd_path=os.path.join(os.environ.get("PANDA_ASSET_DIR", os.path.abspath("../panda")), "f5.1.usd"), position=np.array(cfg.robot.position)')
change('hydra.initialize(config_path=args.config_dir','hydra.initialize_config_dir(config_dir=os.path.abspath(args.config_dir)')
change('    os.makedirs(cfg.multi_run.run_dir','''    import random, torch
    from pathlib import Path
    out=Path(os.environ['OUT'])
    evaluating=True

    weights=Path(os.environ["WEIGHTS"])
    seed=int(os.environ["RUN_SEED"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    cfg.multi_run.run_dir=str(out)
    cfg.max_episodes=int(os.environ["NUM"])
    assert not os.getenv("SMOKE")
    if evaluating:
        cfg.mode="infer"
        cfg.infer.policy_model_path=str(weights/"policy.ckpt")
        cfg.infer.policy_config_path=str(weights/"policy.yaml")
        cfg.infer.normalizer_path=str(weights/"normalize.ckpt")
        cfg.infer.n_obs_steps=3
    os.makedirs(cfg.multi_run.run_dir''')
change('    add_reference_to_stage(usd_path=os.path.abspath(cfg.usd_path)', '''    from pxr import Sdf
    layer=Sdf.Layer.FindOrOpen(os.path.abspath(cfg.usd_path))
    if cfg.controller_type!='press' and cfg.task.operate_type=='drawer':
        layer.GetPrimAtPath(cfg.task.obj_paths[0].path).payloadList.prependedItems=[Sdf.Payload(os.path.join(os.environ.get("PANDA_ASSET_DIR", os.path.abspath("../panda")), "cabinet.usd"))]
    add_reference_to_stage(usd_path=os.path.abspath(cfg.usd_path)''')
change('    video_writer = None\n    task.reset()', '''    video_writer = None
    from p1.calibration import snapshot_state
    from p9.bridge import Bridge
    trace=Bridge(cfg,robot,world,out,task_controller.inference_engine)
    trace.prime_if_needed(task,world)
    trace.begin()
    task.reset()''')
change('                task_controller.reset()', '''                trace.save(task_controller.is_success())
                if trace.i<trace.total:trace.begin()
                task_controller.reset()''')
change('            action, done, is_success = task_controller.step(state)','''            original=snapshot_state(state)
            action, done, is_success = task_controller.step(state)
            trace.control(original,action)
''')
change('"extra_args": [', '"renderer":"RayTracedLighting","limit_cpu_threads": 8, "multi_gpu": False, "create_new_stage": False, "disable_viewport_updates": True, "extra_args": ["--/app/viewport/createViewportOnStartup=false","--/app/viewport/defaults/visible=false",')
change("    if args.backend == 'gpu':", "    omni.usd.get_context().new_stage()\n    if args.backend == 'gpu':")

change("from factories.robot_factory import", """for ext in ["isaacsim.sensors.physics","isaacsim.sensors.camera","isaacsim.robot_motion.motion_generation","isaacsim.robot.manipulators"]:
    extensions.enable_extension(ext)
import isaacsim.sensors.physics as physics
from isaacsim.sensors.physics.bindings import _sensor
physics._sensor=_sensor
from isaacsim.sensors.physics.impl.contact_sensor import ContactSensor
from isaacsim.core.prims import RigidPrim
physics.ContactSensor=lambda prim_path,name,**kw: RigidPrim(prim_path.rsplit("/",1)[0],name=name,track_contact_forces=True)
import isaacsim.core.utils.semantics as semantics
semantics.add_update_semantics=lambda prim,label: semantics.add_labels(prim,[str(label)])
from factories.robot_factory import""")
change("    video_writer = None\n    from p1.calibration", "    task_controller.inference_engine.policy.eval().requires_grad_(False)\n    video_writer = None\n    from p1.calibration")
change('if task_controller.episode_num() >= cfg.max_episodes:', 'if trace.i >= trace.total:')

change('        world.step(render=True)','        trace.reporter.clear()\n        world.step(render=True)')
exec(compile(s,'main.py','exec'))
