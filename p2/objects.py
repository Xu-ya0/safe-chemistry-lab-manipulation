"""Rigid-body interaction labels. Forces have separate tip and palm channels.

Offline and live data use the same mapping. The policy sees forecasts only.
Labels and pair impulses stay on the supervision / audit side of the bridge.
"""
from functools import lru_cache
import numpy as np
from p2.protocol import DT

OBJECTS = ('target','fixture','distractor','other')
BODIES = ('left','right','palm')
CLASSES = ('none','tip_target','palm_target','fixture','distractor','other')
CONTACT = .10
MIN_FORCE = 1.e-5

def body(path):
    return {'panda_leftfinger':0,'panda_rightfinger':1,'panda_hand':2}.get(path.split('/')[-1],-1)

def role(scene, actor, collider):
    paths = (actor,collider)
    def has(prefix):
        return any(p==prefix or p.startswith(prefix+'/') for p in paths)
    if scene == 'press':
        if has('/World/target_button/button'): return 0
        if has('/World/target_button'): return 1
        if any(p.startswith('/World/distractor_button_') for p in paths): return 2
    elif scene == 'close_drawer':
        if has('/World/Cabinet_02/drawer_handle_top'): return 0
        if has('/World/Cabinet_02'): return 1
    else: raise ValueError(scene)
    return 3

def decode(scene, n, pairs, values):
    # tensor[t,robot_link,other_object,xyz]. Do not add palm to the finger metric.
    out=np.zeros((n,3,4,3),np.float64)
    for ix, (robot,actor,collider,surface) in enumerate(pairs):
        i=body(robot)
        if i<0:continue
        j=role(scene,actor,surface)
        sel=values[values[:,0]==ix]
        np.add.at(out[:,i,j],sel[:,1].astype(int),sel[:,2:])
    return out

def pair_strength(p):
    """Five event classes. Sum norms across two fingers, never across opposing vectors."""
    norms=np.linalg.norm(p,axis=-1)
    tips=norms[...,:2,:].sum(-2)
    palm=norms[...,2,:]
    return np.concatenate([tips[...,:1],palm[...,:1],np.maximum(tips,palm)[...,1:]],-1)

def dominant(p):
    s=pair_strength(p)
    return np.where(s.max(-1)>CONTACT,s.argmax(-1)+1,0)

def consistency(p,tips,palm):
    from_pairs=p.sum(-2)
    # RigidPrim wildcard in this scene returns right, left (verified by
    # single-contact replays). Pair paths are the source of body identities.
    measured=np.concatenate([tips[...,::-1,:],palm[...,None,:]],-2)
    dif=np.linalg.norm(from_pairs-measured,axis=-1)
    # Provide both signs in the diagnostics in case of a changed simulator convention.
    inv=np.linalg.norm(from_pairs+measured,axis=-1)
    return float(dif.max()),float(inv.max())

class Reporter:
    """Clear before each physics step. Never accumulate reset or terminal frames."""
    def __init__(self,scene):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        self.scene=scene
        @lru_cache(None)
        def path(k):return str(PhysicsSchemaTools.intToSdfPath(k))
        self.path=path
        self.error=None
        self.clear()
        self.sub=get_physx_simulation_interface().subscribe_contact_report_events(self.listener)
        assert self.sub is not None

    def clear(self):
        self.current={}

    def listener(self,headers,data):
        try:
            for h in headers:
                if not h.num_contact_data:continue
                a,b=self.path(h.actor0),self.path(h.actor1)
                if '/Franka/' in a:
                    key=a,b,self.path(h.collider0),self.path(h.collider1)
                    sign=1.
                elif '/Franka/' in b:
                    key=b,a,self.path(h.collider1),self.path(h.collider0)
                    sign=-1.
                else:continue
                arr=self.current.setdefault(key,np.zeros(3))
                for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    f=data[k].impulse
                    arr += np.array([f[0],f[1],f[2]])*(sign/DT)
        except Exception as exc:
            self.error=str(exc)

    def read(self):
        if self.error:raise RuntimeError(self.error)
        p=np.zeros((3,4,3))
        rows=[]
        for key,v in self.current.items():
            if np.linalg.norm(v)<=MIN_FORCE:continue
            rows.append((key,v.copy()))
            a,b,_,surface=key
            i=body(a)
            if i>=0:p[i,role(self.scene,b,surface)]+=v
        return p,rows
