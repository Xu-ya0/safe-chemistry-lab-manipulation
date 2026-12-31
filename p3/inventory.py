"""Immutable inputs for this small paired simulation experiment."""
from p3.protocol import *
from p1.inventory import make_manifest as shared
def freeze():
    files=shared()['files']
    src='__init__.py protocol.py opening.py bridge.py launch.py run.sh worker.sh inventory.py controller.py basis.py learn.py direction.py actuation.py schedule.py protocol.md'.split()
    refs=[HERE/p for p in src]+[U/'p2'/s for s in ('objects.py','basis.py','features.py','controller.py','protocol.py')]
    refs.extend(LAB/'controllers/inference_engines'/p for p in ('base_inference_engine.py','local_model_inference_engine.py'))
    refs.extend(LAB/'utils'/p for p in ('camera_utils.py','object_utils.py'))
    refs.extend([LAB/'policy/policy/diffusion_unet_image_policy.py',LAB.parent/'panda/f5.1.usd',LAB.parent/'panda/cabinet.usd'])
    for task in SCENES:
        refs.extend(U/'p2/calibration'/task/p for p in ['contact.pt','model.json'])
    files.update({str(p):digest(p) for p in refs})
    obj=dict(version='Our-V1 P3 phase pilot 01',partition='development',files=files,guard='none',
        tasks=list(SCENES),reps=list(REPS),arms={a:b.train for a,b in ARMS.items()},
        seed_train=seed_at(0,1,0),seed_eval=seed_at(0,0,0),stride=100000,
        eval=EVAL,batch=BATCH,limit=LIMIT,budget=BUDGET,std=[.20,.06],delta=DELTA,
        method='shared action space 7 arm residuals + DP speed gate, phase regression in ours and ablate only')
    ROOT.mkdir(exist_ok=True)
    p=ROOT/'manifest.json'
    if not p.exists():dump(p,obj)
    assert json.loads(p.read_text())==obj,'P3 pilot training inputs changed'
    return digest(p)
if __name__=='__main__':print(freeze())
