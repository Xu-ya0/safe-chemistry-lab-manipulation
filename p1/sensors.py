"""Additional net contact measurements are diagnostics only."""
import numpy as np
from p1.protocol import DT

class Monitors:
    def __init__(self,world,cfg):
        from isaacsim.core.api.sensors.rigid_contact_view import RigidContactView
        class View(RigidContactView):
            # Isaac Sim 6.1 Scene expects a public name and reset hooks.
            @property
            def name(self):return self._name
            def is_valid(self):return self.is_physics_handle_valid()
            def post_reset(self):pass
        paths=['/World/Franka/panda_hand']
        if cfg.controller_type=='press':
            paths.append(cfg.sub_obj_path)
        self.views=[world.scene.add(View(prim_paths_expr=p,filter_paths_expr=[],
            name='p1_force_'+str(i),disable_stabilization=False)) for i,p in enumerate(paths)]

    def read(self):
        f=np.zeros((2,3),dtype=float)
        for i,v in enumerate(self.views):
            f[i]=np.asarray(v.get_net_contact_forces(dt=DT)).reshape(3)
        assert np.isfinite(f).all()
        return f
