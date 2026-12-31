"""Low-data calibration of a causal impact model. Velocity in m/s, force in N."""
import numpy as np
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
LIMITS={'drawer':17.48899745941162,'press':7.640890836715698}
def representation(p,v,offset):
    gap=-p[...,0]-offset
    speed=v[...,0]
    ttc=gap/np.maximum(.01,speed)
    lateral=np.linalg.norm(p[...,1:]+v[...,1:]*ttc[...,None],axis=-1)
    return np.stack([speed/.2, v[...,1]/.1,v[...,2]/.1,p[...,1]/.04,p[...,2]/.04,
            lateral/.04, (speed/.2)**2, (p[...,1]/.04)**2,(p[...,2]/.04)**2],axis=-1),ttc
def predict(p,v,profile):
    x,t=representation(p,v,profile['offset'])
    y=np.clip(x@profile['coef']+profile['bias'],0,3)
    active=(t>.005)&(t<.10)&(x[...,0]>.3)&(x[...,5]<1.8)
    return y,t,active
def calibrate(task):
    from experts import observations,prepare
    p,v,f=prepare(observations(task,range(1,21)),LIMITS[task])
    idx=(f>.2).argmax(1);assert (idx>10).all()
    offset=float(np.median(-p[np.arange(len(idx)),idx,0]))
    x,t=representation(p,v,offset)
    k=np.arange(f.shape[1])[None,:]
    m=(k<idx[:,None])&(k>=idx[:,None]-6)
    a=x[m];b=np.broadcast_to(f.max(1)[:,None],f.shape)[m]
    ac=a-a.mean(0)
    coef=np.linalg.solve(ac.T@ac+np.eye(a.shape[1])*.5,ac.T@(b-b.mean()))
    return dict(offset=offset,coef=coef.tolist(),bias=float(b.mean()-a.mean(0)@coef),limit=LIMITS[task],threshold=1.,episodes=[1,20])
def aligned(delta):
    # Exclude steep vertical transits through the approach plane.
    return (delta[...,0]>0)&(np.abs(delta[...,2])<=.35*delta[...,0])
def aligned_history(p):
    return aligned(p-p[:,np.maximum(0,np.arange(p.shape[1])-15)])
class Forecast:
    def __init__(self,task):
        self.profile=json.loads((ROOT/'profiles.json').read_text())[task]
        self.reset()
    def reset(self):
        self.history=[];self.prev=None;self.scale=1.;self.touched=False
    def step(self,p,force):
        p=np.asarray(p,dtype=float)
        v=np.zeros(3) if self.prev is None else (p-self.prev)*60
        self.prev=p.copy()
        self.touched|=bool(force>.2*self.profile['limit'])
        peak,ttc,active=predict(p,v,self.profile)
        self.history.append(p.copy())
        stable=aligned(p-self.history[0])
        self.history=self.history[-15:]
        fire=bool(active and stable and not self.touched and peak>self.profile['threshold'])
        target=1.-min(.60,.45+float(peak-1)*.7) if fire else 1.
        self.scale=1. if self.touched else float(np.clip(target,self.scale-.20,self.scale+.04))
        return self.scale,float(peak*self.profile['limit']),float(ttc),fire
if __name__=='__main__':
 profiles={t:calibrate(t) for t in LIMITS}
 (ROOT/'profiles.json').write_text(json.dumps(profiles,indent=2))
