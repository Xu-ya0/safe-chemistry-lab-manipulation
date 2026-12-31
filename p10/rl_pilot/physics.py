"""Per-episode physics regime switching for press with zero visual change."""

PRESS_PERTURB = dict(
    mass=2.0,
    linear_damping=40.0,
    static_friction=0.42,
    dynamic_friction=0.34,
    combine='max',
)


class PressPhysicsController:
    def __init__(self, stage):
        from pxr import PhysxSchema, Sdf, UsdPhysics, UsdShade

        self.stage = stage
        self.prim = stage.GetPrimAtPath('/World/target_button/button')
        assert self.prim.IsValid(), 'Missing /World/target_button/button'

        # Create reusable physics-only materials (never touch visual OmniPBR bindings).
        pmat_path = Sdf.Path('/World/PerturbPhysMat')
        self.perturb_mat = UsdShade.Material.Define(stage, pmat_path)
        mp = self.perturb_mat.GetPrim()
        pm = UsdPhysics.MaterialAPI.Apply(mp)
        pm.CreateStaticFrictionAttr().Set(float(PRESS_PERTURB['static_friction']))
        pm.CreateDynamicFrictionAttr().Set(float(PRESS_PERTURB['dynamic_friction']))
        pm.CreateRestitutionAttr().Set(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(mp).CreateFrictionCombineModeAttr().Set(
            PRESS_PERTURB['combine']
        )

        nmat_path = Sdf.Path('/World/NormalPhysMat')
        self.normal_mat = UsdShade.Material.Define(stage, nmat_path)
        np_ = self.normal_mat.GetPrim()
        nm = UsdPhysics.MaterialAPI.Apply(np_)
        nm.CreateStaticFrictionAttr().Set(0.50)
        nm.CreateDynamicFrictionAttr().Set(0.50)
        nm.CreateRestitutionAttr().Set(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(np_).CreateFrictionCombineModeAttr().Set('average')

        self.mass_api = UsdPhysics.MassAPI.Apply(self.prim)
        self.rb_api = PhysxSchema.PhysxRigidBodyAPI.Apply(self.prim)
        self.bind_api = UsdShade.MaterialBindingAPI.Apply(self.prim)

    def set_regime(self, regime: str, ep_idx: int, seed: int):
        from pxr import UsdShade

        assert regime in ('normal', 'perturb'), regime
        if regime == 'perturb':
            self.mass_api.CreateMassAttr().Set(float(PRESS_PERTURB['mass']))
            self.rb_api.CreateLinearDampingAttr().Set(float(PRESS_PERTURB['linear_damping']))
            self.bind_api.Bind(
                self.perturb_mat,
                bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                materialPurpose='physics',
            )
            mode = 'bound_perturb'
        else:
            # 0.0 restores USD/PhysX default density-derived mass and zero damping.
            self.mass_api.CreateMassAttr().Set(0.0)
            self.rb_api.CreateLinearDampingAttr().Set(0.0)
            if hasattr(self.bind_api, 'UnbindDirectBinding'):
                self.bind_api.UnbindDirectBinding(materialPurpose='physics')
                mode = 'unbound'
            else:
                self.bind_api.Bind(
                    self.normal_mat,
                    bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                    materialPurpose='physics',
                )
                mode = 'bound_normal'

        m_val = float(self.mass_api.GetMassAttr().Get())
        d_val = float(self.rb_api.GetLinearDampingAttr().Get())
        print(
            f'REGIME_SET ep={ep_idx} seed={seed} regime={regime} '
            f'mass={m_val} damp={d_val} mat={mode}',
            flush=True,
        )


DRAWER_PERTURB = dict(mass=3.5)


class DrawerPhysicsController:
    def __init__(self, stage):
        from pxr import UsdPhysics

        self.stage = stage
        self.prim = stage.GetPrimAtPath('/World/Cabinet_02/drawer_top')
        assert self.prim.IsValid(), 'Missing /World/Cabinet_02/drawer_top'
        self.mass_api = UsdPhysics.MassAPI.Apply(self.prim)

    def set_regime(self, regime: str, ep_idx: int, seed: int):
        assert regime in ('normal', 'perturb'), regime
        attr = self.mass_api.GetMassAttr()
        if regime == 'perturb':
            self.mass_api.CreateMassAttr().Set(float(DRAWER_PERTURB['mass']))
            m_val = float(self.mass_api.GetMassAttr().Get())
        else:
            if attr and attr.IsAuthored():
                attr.Clear()
            m_val = 'default'
        print(
            f'REGIME_SET ep={ep_idx} seed={seed} regime={regime} mass={m_val}',
            flush=True,
        )
