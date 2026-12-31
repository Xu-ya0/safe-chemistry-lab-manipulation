"""Read collision vertices from the same Franka, cabinet and button assets as the simulations."""
from pathlib import Path
import numpy as np
from p5.protocol import U,LAB,digest,dump
from p1.report import read

HERE=Path(__file__).resolve().parent
PARTS=LAB.parent/'panda'
STAGE=LAB/'assets/chemistry_lab/lab_003/lab_003.usd'
FILE=HERE/'dimensions.json'
def measure():
    from pxr import Usd,UsdGeom,UsdPhysics
    from scipy.spatial import ConvexHull
    def open_stage(f):
        scene=Usd.Stage.Open(str(f))
        assert np.isclose(UsdGeom.GetStageMetersPerUnit(scene),1.)
        return scene,UsdGeom.XformCache()
    def vertices(s,c,p):
        prim=s.GetPrimAtPath(p)
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        M=np.array(c.GetLocalToWorldTransform(prim))
        return np.array(prim.GetAttribute('points').Get())@M[:3,:3]+M[3,:3]
    s,c=open_stage(PARTS/'f5.1.usd')
    T=c.GetLocalToWorldTransform(s.GetPrimAtPath('/panda/panda_hand/tool_center'))
    R=c.GetLocalToWorldTransform(s.GetPrimAtPath('/panda/panda_hand'))
    arms=[]
    for j,name in enumerate(('panda_leftfinger','panda_rightfinger'),1):
        p=s.GetPrimAtPath('/panda/panda_hand/panda_finger_joint'+str(j))
        assert str(p.GetRelationship('physics:body1').GetTargets()[0])=='/panda/'+name
        assert p.GetAttribute('physics:axis').Get()=='X'
        axis=np.array(p.GetAttribute('physics:localRot0').Get().Transform((1.,0.,0.)))
        assert np.allclose(axis,[0.,(-1)**(j+1),0.],atol=1.e-5)
        base=vertices(s,c,'/panda/'+name+'/geometry/'+name)
        pts=(base-np.array(T)[3,:3])@np.array(R.GetInverse())[:3,:3]
        pt=pts[ConvexHull(pts).vertices]
        assert len(pt)==66 and .008<pt[:,2].max()<.010
        arms.append(pt.tolist())
    s,c=open_stage(STAGE)
    org=np.array(c.GetLocalToWorldTransform(s.GetPrimAtPath('/World/target_button')))[3,:3]
    a=vertices(s,c,'/World/target_button/button')-org
    b=vertices(s,c,'/World/target_button/Cube')-org
    assert np.allclose(a.max(0),[.04]*3) and np.allclose(a.min(0),[-.04]*3)
    s,c=open_stage(PARTS/'cabinet.usd')
    z=vertices(s,c,'/cabinet/drawer_handle_top/collisions/collisions')
    handle=(z.max(0)-z.min(0))/2
    assert np.allclose(handle,[.01958,.0835,.01217],atol=.0001)
    sources=[STAGE,PARTS/'f5.1.usd',PARTS/'cabinet.usd',PARTS/'sektion_cabinet_collisions.usd']
    sources.extend(PARTS/'Props'/f'panda_{k}finger.usd' for k in ('left','right'))
    return dict(sources={str(p.relative_to(U.parent)):digest(p) for p in sources},
        left=arms[0],right=arms[1],press=a.max(0).tolist(),close_drawer=handle.tolist(),
        fixture=[b.min(0).tolist(),b.max(0).tolist()],unit='m')
def _resolve_source(key):
    import os
    lab_dir = LAB if LAB.exists() else Path(os.environ.get('LABUTOPIA_DIR', str(LAB)))
    panda_dir = Path(os.environ.get('PANDA_ASSET_DIR', str(lab_dir.parent / 'panda')))
    prefix_lab = 'v8_labutopia/LabUtopia/'
    prefix_panda = 'v8_labutopia/panda/'
    if key.startswith(prefix_lab):
        return lab_dir / key[len(prefix_lab):]
    if key.startswith(prefix_panda):
        return panda_dir / key[len(prefix_panda):]
    return U.parent / key
def assets():
    v=read(FILE)
    assert all(digest(_resolve_source(f))==h for f,h in v['sources'].items())
    return v
if __name__=='__main__':
    r=measure()
    if not FILE.exists():dump(FILE,r)
    assert assets()==r
    print('checked physical hulls',len(r['left']),len(r['right']),r['press'],r['close_drawer'])
