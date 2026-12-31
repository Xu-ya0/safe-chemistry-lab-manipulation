"""Common first camera stack, not cached actions. Later plans remain closed-loop."""
import hashlib
import numpy as np
import torch
from p9.protocol import atomic, digest, ROOT, HERE

def sha(a):
    if isinstance(a,torch.Tensor):a=a.detach().cpu().contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

class FirstPlan:
    def __init__(self,engine,scene,tag,trial):
        self.root=(HERE/'tests'/trial if trial else ROOT)/'opening'/scene
        self.root.mkdir(exist_ok=True,parents=True)
        self.tag=tag
        assert not engine.policy.training and engine.n_obs_steps==3
        self.predict=engine._predict_action
        engine._predict_action=self.run

    def begin(self,seed):
        self.seed=seed
        self.record={}
        self.calls=0

    def run(self,obs,*args,**kwargs):
        self.calls+=1
        if self.calls==2:
            # Log the next truly closed-loop observation for repeatability.
            # No image or action from another policy is fed to this call.
            cams=sorted(set(obs)-{'agent_pose'})
            second=dict(cpu=sha(torch.random.get_rng_state()),gpu=sha(torch.cuda.get_rng_state()),
                        pose=sha(obs['agent_pose']),cameras=[sha(obs[k]) for k in cams])
            result=self.predict(obs,*args,**kwargs)
            self.record['second']=dict(second,plan=sha(result))
            return result
        if self.calls!=1:return self.predict(obs,*args,**kwargs)
        path=self.root/f'{self.seed}.npz'
        cams=sorted(set(obs)-{'agent_pose'})
        assert len(cams)==2
        current={k:(obs[k]*255).round().to(torch.uint8).cpu().numpy() for k in cams}
        pose=obs['agent_pose'].cpu().numpy()
        for k in cams:
            assert torch.equal(torch.as_tensor(current[k],device=obs[k].device).float()/255,obs[k])
        cpu=torch.random.get_rng_state()
        gpu=torch.cuda.get_rng_state()
        if not path.exists():
            atomic(path,lambda f:np.savez_compressed(f,**current,pose=pose,cpu=cpu.numpy(),gpu=gpu.numpy(),
                                                     tag=self.tag,seed=self.seed))
        with np.load(path,allow_pickle=False) as z:
            assert z['tag'].item()==self.tag and int(z['seed'])==self.seed
            assert np.array_equal(z['pose'],pose)
            assert np.array_equal(z['gpu'],gpu.numpy()) and np.array_equal(z['cpu'],cpu.numpy())
            # All methods re-evaluate the unchanged frozen policy on the same
            # initial 3 images per view. Do not reuse any following observations.
            inputs=dict(obs)
            for k in cams:inputs[k]=torch.as_tensor(z[k],device=obs[k].device).float()/255
            mae=float(np.mean([np.abs(z[k].astype(float)-current[k]).mean() for k in cams]))
        result=self.predict(inputs,*args,**kwargs)
        self.record=dict(cache=digest(path),pose=sha(pose),gpu=sha(gpu),cpu=sha(cpu),
                         plan=sha(result),raw=[sha(current[k]) for k in cams],raw_mae=mae)
        return result
