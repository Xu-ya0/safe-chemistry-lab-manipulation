"""16-parameter Physical-Manifold Residual RL actor (fair zero-shield comparison)."""
import copy
import math
import torch
from torch import nn
from p3 import learn
from p3.actuation import command
from p3.basis import observed
from p8 import risk
from p8.protocol import BATCH, LIMIT
from p8.servo.kinematics import axes
from p8.vector.model import estimates
from p9.advance.memory import History
from p9.features import lift
from p10.rl_pilot.policy import PilotPolicy
from residual import vector
from suite.algorithms import project


MANIFOLD_SPECS = {
    'm_ours': dict(base_arm='ours', dual_critic=True, use_modal=True, algo='cpo'),
    'm_ablate': dict(base_arm='ablate', dual_critic=False, use_modal=True, algo='cpo'),
    'm_pcpo': dict(base_arm='pcpo', dual_critic=False, use_modal=False, algo='cpo'),
    'm_ppo_lag': dict(base_arm='ppo_lag', dual_critic=False, use_modal=True, algo='ppo_lag'),
}

MANIFOLD_V2_SPECS = {
    'm2_ours': dict(base_arm='ours', dual_critic=True, use_modal_sigma=True, algo='cpo'),
    'm2_ablate': dict(base_arm='ours', dual_critic=True, use_modal_sigma=False, algo='cpo'),
    'm2_pcpo': dict(base_arm='pcpo', dual_critic=False, use_modal_sigma=False, algo='cpo'),
    'm2_ppo_lag': dict(base_arm='ppo_lag', dual_critic=False, use_modal_sigma=False, algo='ppo_lag'),
}

MANIFOLD_V3_SPECS = {
    'm3_ours': dict(base_arm='ours', dual_critic=True, use_modal_sigma=True, algo='cpo'),
    'm3_ablate': dict(base_arm='ours', dual_critic=True, use_modal_sigma=False, algo='cpo'),
    'm3_pcpo': dict(base_arm='pcpo', dual_critic=False, use_modal_sigma=False, algo='cpo'),
    'm3_ppo_lag': dict(base_arm='ppo_lag', dual_critic=False, use_modal_sigma=False, algo='ppo_lag'),
}

MANIFOLD_V4_SPECS = {
    'm4_ours': dict(base_arm='ours', dual_critic=True, use_modal_sigma=True, algo='cpo'),
    'm4_ablate': dict(base_arm='ours', dual_critic=True, use_modal_sigma=False, algo='cpo'),
    'm4_pcpo': dict(base_arm='pcpo', dual_critic=False, use_modal_sigma=False, algo='cpo'),
    'm4_ppo_lag': dict(base_arm='ppo_lag', dual_critic=False, use_modal_sigma=False, algo='ppo_lag'),
}

MANIFOLD_V5_SPECS = {
    'm5_ours': dict(base_arm='ours', dual_critic=True, use_modal_sigma=True, algo='cpo'),
    'm5_ablate': dict(base_arm='ours', dual_critic=True, use_modal_sigma=False, algo='cpo'),
    'm5_pcpo': dict(base_arm='pcpo', dual_critic=False, use_modal_sigma=False, algo='cpo'),
    'm5_ppo_lag': dict(base_arm='ppo_lag', dual_critic=False, use_modal_sigma=False, algo='ppo_lag'),
}


class ManifoldPolicy(PilotPolicy):
    def __init__(self, scene, arm_name, ntrain=72, delta=0.03, std_start=0.50, std_end=0.15):
        assert arm_name in MANIFOLD_SPECS, arm_name
        spec = MANIFOLD_SPECS[arm_name]
        super().__init__(scene, spec['base_arm'], ntrain=ntrain, mode='tr')
        self.arm_name = arm_name
        self.dual_critic = spec['dual_critic']
        self.use_modal = spec['use_modal']
        self.algo = spec['algo']
        self.delta = float(delta)
        self.std_start = float(std_start)
        self.std_end = float(std_end)
        self.std = self.std_start
        self.ppo_lr = 0.03

        # Freeze the shared p9 linear prior so all 4 arms start from exact guide behavior.
        for p in self.actor.parameters():
            p.requires_grad_(False)
        self.actor.eval()

        # 16-parameter zero-initialized residual actor on the 2-D local contact manifold.
        self.manifold_actor = nn.Linear(8, 2, bias=False)
        nn.init.zeros_(self.manifold_actor.weight)
        self.manifold_opt = torch.optim.Adam(self.manifold_actor.parameters(), lr=0.03)

    def begin(self, seed):
        super().begin(seed)
        self.motion = History(self.scene)
        denom = max(1, self.spec.train // BATCH - 1)
        self.std = self.std_start - (self.std_start - self.std_end) * min(1.0, self.n_updates / denom)

    def state(self):
        s = super().state()
        s.update(
            manifold_actor=self.manifold_actor.state_dict(),
            manifold_opt=self.manifold_opt.state_dict(),
        )
        return s

    def restore(self, d):
        super().restore(d)
        self.manifold_actor.load_state_dict(d['manifold_actor'])
        self.manifold_opt.load_state_dict(d['manifold_opt'])

    @torch.no_grad()
    def _basis(self, mu_0, q, dq, J, limited):
        e_v = mu_0.new_zeros(8)
        e_v[7] = -1.0
        nx = axes(mu_0[None], q[None], dq[None], J[None], torch.tensor([limited]))[0][0]
        nx7 = nx[:7]
        if float(nx7.norm()) > 1e-3:
            e_n = torch.cat([-nx7 / nx7.norm(), mu_0.new_zeros(1)])
        else:
            e_n = mu_0.new_zeros(8)
        return e_v, e_n

    @torch.no_grad()
    def _phi(self, state, J, prob, mode, load, aux):
        load_norm = float(torch.clamp(load / LIMIT, 0.0, 2.0))
        gap_factor = max(0.0, min(1.0, (0.06 - float(aux[6])) / 0.06))
        speed_factor = max(0.0, min(1.5, float(aux[0]) / 0.15))
        close_speed = gap_factor * speed_factor
        if self.use_modal:
            m = prob[:4]
        else:
            m = state.new_tensor([1.0, 0.0, 0.0, 0.0])
        vf = risk.features(self.scene, state[None], J[None])
        lo, hi = estimates(self.cost, vf, self.dual_critic)
        if self.dual_critic:
            sig_m = self.cost.controller.sigma[mode]
            c0 = torch.lerp(lo[0, 0], hi[0, 0], sig_m).clamp(0.0, 2.0)
            c1 = (2.0 * (hi[0, 0] - lo[0, 0]).clamp_min(0.0)).clamp(0.0, 2.0)
            cost_est = c0
        else:
            c0 = lo[0, 0].clamp(0.0, 2.0)
            c1 = lo[0, 1].clamp(0.0, 2.0)
            sig_m = state.new_zeros(())
            cost_est = c0
        phi = torch.cat([m, state.new_tensor([load_norm, close_speed]), torch.stack([c0, c1])])
        val = self.value(state[None]).flatten()[0]
        pred = torch.stack([val, cost_est, state.new_ones(()), sig_m, lo[0, 1], hi[0, 1]])
        return phi, pred

    @torch.no_grad()
    def step(self, base, *, q, vel, tau, xyz, progress, forces, palm, jac, lower, upper, layout=None, explore=False):
        q, dp, lo, hi = [vector(v, 8) for v in (q, base, lower, upper)]
        vel, tau, xyz = vector(vel, 7), vector(tau, 7), vector(xyz, 3)
        J = vector(jac, 21).reshape(3, 7)
        f = vector(forces, 6).reshape(2, 3)
        hand = vector(palm, 3)
        load = f.norm(dim=1).sum()
        z, load_risk, prob = self.encoder.step(float(load) / LIMIT, progress, xyz, vel, tau)
        mode = int(prob.argmax())
        P = self.pairs.read(xyz, dp, q, J, vel, f, hand, progress)
        p = torch.tensor(float(progress))
        prev = self.prev_progress if self.prev_progress is not None else p
        local, aux = observed(self.scene, P, xyz, p, prev, dp, q, J, vel, load, hand.norm(), self.coeff)
        self.prev_progress = p
        dq = (dp - q).clamp(-1, 1)
        state = torch.cat([z, load_risk, prob, q, dq, local])
        mu_0 = self.actor(lift(self.scene, state, aux, J, self.motion.observe(aux)))
        limited = bool(load > 0 or mode != 0)
        e_v, e_n = self._basis(mu_0, q, dq, J, limited)
        phi, pred = self._phi(state, J, prob, mode, load, aux)
        c_mu = self.manifold_actor(phi)
        c_a = c_mu + self.std * torch.randn(2, generator=self.generator) if explore else c_mu
        mu = mu_0 + c_mu[0] * e_v + c_mu[1] * e_n
        a = mu_0 + c_a[0] * e_v + c_a[1] * e_n
        out = command(a, dp, q, lo, hi, torch.tensor(limited))
        if not torch.isfinite(out).all():
            raise ValueError('nonfinite action')
        transition = dict(
            state=state, a=a, mu=mu, phi=phi, c_mu=c_mu, c_a=c_a,
            mode=mode, limited=limited, load=float(load), P=P, aux=aux,
            pred=pred.clone(), J=J, dp=dp,
        )
        return out.numpy(), dict(transition=transition, risk=float(load_risk), context_free=P)

    @torch.no_grad()
    def _manifold_cpo_step(self, eps, U, A, old, ar, ac_true, gap, gap_proj):
        U_d = U.double()
        D = (A - old).double() / (self.std ** 2)
        n = len(eps)
        step = project(U_d, A, old, ar, ac_true, self.std, n, gap_proj, self.delta)
        safe_cost = (lambda v: v < 0.) if gap > 0. else (lambda v: v + gap <= 0.)
        w0 = self.manifold_actor.weight.clone()

        def try_dir(direction, kl_cap, n_tries):
            for k in range(n_tries):
                change = direction * (0.5 ** k)
                shift = U_d @ change
                kl = float(shift.square().sum(1).mean() / (2. * self.std ** 2))
                if not (0. < kl <= kl_cap):
                    continue
                ratio = ((D * shift).sum(1) - shift.square().sum(1) / (2. * self.std ** 2)).exp()
                if not torch.isfinite(ratio).all():
                    continue
                dc = float(((ratio - 1.) * ac_true.double()).sum() / n)
                gain = float(((ratio - 1.) * ar.double()).mean())
                if not safe_cost(dc):
                    continue
                self.manifold_actor.weight.copy_((w0.double() + change.T).float())
                mu_fp = self.manifold_actor(U)
                shift_fp = (mu_fp - old).double()
                kl_fp = float(shift_fp.square().sum(1).mean() / (2. * self.std ** 2))
                ratio_fp = (((A - old).double() * shift_fp - 0.5 * shift_fp.square()).sum(1) / (self.std ** 2)).exp()
                dc_fp = float(((ratio_fp - 1.) * ac_true.double()).sum() / n)
                if torch.isfinite(ratio_fp).all() and kl_fp <= kl_cap + 1e-6 and safe_cost(dc_fp):
                    return dict(accepted=True, kl=kl_fp, backtracks=k, dc=dc_fp, gain=gain)
                self.manifold_actor.weight.copy_(w0)
            return None

        res = try_dir(step, self.delta, 20)
        if res is not None:
            return dict(res, used_fallback=False, b_cos=1.0)
        F_mat = U_d.T @ U_d / (len(U_d) * self.std ** 2) + 0.01 * torch.eye(U_d.shape[1], dtype=U_d.dtype)
        b_true = U_d.T @ (D * ac_true.double()[:, None]) / n
        if float(b_true.norm()) > 1e-12:
            p = torch.linalg.solve(F_mat, b_true)
            p_step = -p * (2. * self.delta / (p * b_true).sum().clamp_min(1e-16)).sqrt()
            res = try_dir(p_step, 0.5 * self.delta, 20)
            if res is not None:
                return dict(res, used_fallback=True, b_cos=1.0)
        return dict(accepted=False, used_fallback=False, kl=0., backtracks=20, dc=0., gain=0., b_cos=1.0)

    def _manifold_ppo_lag(self, U, A, old, ar, ac, gap):
        self.dual = max(0., self.dual + 0.5 * gap)
        adv = ar - self.dual * ac
        adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-3)
        n_tot = max(self.spec.train // BATCH, 1)
        rate = self.ppo_lr * self.factor * (0.55 + 0.45 * math.cos(math.pi * self.n_updates / n_tot))
        opt = self.manifold_opt
        opt.param_groups[0]['lr'] = rate
        inv = 1.0 / (self.std ** 2)

        def surrogate(mu):
            shift = mu - old
            logp = ((A - old) * shift - 0.5 * shift.square()).sum(1) * inv
            ratio = logp.exp()
            return torch.minimum(ratio * adv, ratio.clamp(0.85, 1.15) * adv).mean()

        kl = 0.0
        accepts = 0
        start = final = 0.0
        for epoch in range(8):
            mu = self.manifold_actor(U)
            gain = surrogate(mu)
            if epoch == 0:
                start = float(gain.detach())
                final = start
            opt.zero_grad(set_to_none=True)
            (-gain).backward()
            before = copy.deepcopy((self.manifold_actor.state_dict(), opt.state_dict()))
            torch.nn.utils.clip_grad_norm_(self.manifold_actor.parameters(), 1.0, error_if_nonfinite=True)
            accepted = False
            for attempt in range(2 if epoch == 0 and bool(opt.state) else 1):
                if attempt:
                    self.manifold_actor.load_state_dict(before[0])
                    opt.state.clear()
                opt.step()
                proposed = copy.deepcopy(self.manifold_actor.state_dict())
                with torch.no_grad():
                    for k in range(16):
                        if k:
                            self.manifold_actor.load_state_dict({
                                name: torch.lerp(before[0][name], v, 2.0 ** (-k))
                                for name, v in proposed.items()
                            })
                        new_mu = self.manifold_actor(U)
                        trial = float((new_mu - old).square().sum(1).mean() * (0.5 * inv))
                        if not math.isfinite(trial) or trial > self.delta:
                            continue
                        target = float(surrogate(new_mu))
                        if not math.isfinite(target) or target < float(gain.detach()) - 1e-9:
                            continue
                        accepts += 1
                        accepted = True
                        kl = trial
                        final = target
                        break
                if accepted:
                    break
            if not accepted:
                self.manifold_actor.load_state_dict(before[0])
                opt.load_state_dict(before[1])
                break
            if k:
                break
        return dict(
            accepted=accepts >= 1,
            kl=kl,
            backtracks=0,
            dc=0.0,
            gain=final - start,
            used_fallback=False,
            b_cos=1.0,
        )

    def update(self, episodes):
        B, rate, success, lens = self.prepare(episodes)
        tr = [x for ep in episodes for x, r, e in ep]
        PHI = torch.stack([x['phi'] for x in tr])
        C_A = torch.stack([x['c_a'] for x in tr])
        C_OLD = torch.stack([x['c_mu'] for x in tr])
        ar = B['AR']
        assert torch.allclose(self.manifold_actor(PHI), C_OLD, atol=1e-5)
        if self.last_success is not None and self.last_success >= 0.75 and success < self.last_success - 0.15:
            self.factor = max(0.125, 0.5 * self.factor)
        self.last_success = success
        gap = rate - self.budget

        if self.dual_critic:
            with torch.no_grad():
                lo_all, hi_all = estimates(self.cost, B['VF'], True)
                V_mid = 0.5 * (lo_all[:, 0] + hi_all[:, 0])
                ac_true = self._gae_with_baseline(B, lens, V_mid)
                spread0 = (hi_all[:, 0] - lo_all[:, 0]).clamp_min(0.0)
                sp_excess = (spread0 - spread0.median()).clamp_min(0.0)
                gap_eff = gap + 0.15 * float(sp_excess.mean())
        else:
            ac_true = B['AC']
            spread0 = torch.zeros_like(ac_true)
            sp_excess = spread0
            gap_eff = gap

        if self.algo == 'cpo':
            upd = self._manifold_cpo_step(episodes, PHI, C_A, C_OLD, ar, ac_true, gap, gap_eff)
        else:
            upd = self._manifold_ppo_lag(PHI, C_A, C_OLD, ar, ac_true, gap)
        assert upd['kl'] <= self.delta + 1e-6

        rng = torch.Generator().manual_seed(self.update_seed + 313)
        loss = risk.update_critics(self, B, lens, rng)
        self.n_updates += 1

        out = dict(
            kl=upd['kl'],
            total_kl=upd['kl'],
            accepted=upd['accepted'],
            final_skipped=not upd['accepted'],
            backtracks=upd['backtracks'],
            final_dc=upd['dc'],
            objective_delta=upd['gain'],
            steering_fraction=0.0,
            dual=self.dual if self.algo == 'ppo_lag' else 0.0,
            penalty=self.dual if self.algo == 'ppo_lag' else 0.0,
            cost_gap=gap,
            gap_eff=gap_eff,
            mean_spread=float(spread0.mean()),
            mean_sp_excess=float(sp_excess.mean()),
            used_fallback=upd['used_fallback'],
            b_cos=upd['b_cos'],
            loss=loss,
            observed_event_rate=rate,
            success_contact=success,
            mean_risk_weight=1.0,
            ac_std=float(ac_true.std(unbiased=False)),
            peak_training_force=float(B['post'].max()),
            used_frames=len(PHI),
            critic_replay=len(self.replay),
            std=self.std,
            theta_norm=float(self.manifold_actor.weight.detach().norm()),
            theta=[[round(x, 4) for x in row] for row in self.manifold_actor.weight.tolist()],
        )
        if self.dual_critic:
            out.update(
                sigma=self.cost.controller.sigma.tolist(),
                lam=self.cost.controller.lam.tolist(),
                mean_width=float(spread0.mean()),
            )
        return out


class ManifoldV2Policy(ManifoldPolicy):
    """10-parameter (2 x 5) physical-manifold actor with dual-head 12-step peak risk."""

    def __init__(self, scene, arm_name, ntrain=72, delta=0.03, std_start=0.50, std_end=0.15):
        assert arm_name in MANIFOLD_V2_SPECS, arm_name
        spec = MANIFOLD_V2_SPECS[arm_name]
        PilotPolicy.__init__(self, scene, spec['base_arm'], ntrain=ntrain, mode='tr')
        self.arm_name = arm_name
        self.dual_critic = spec['dual_critic']
        self.use_modal = True
        self.use_modal_sigma = spec['use_modal_sigma']
        self.algo = spec['algo']
        self.delta = float(delta)
        self.std_start = float(std_start)
        self.std_end = float(std_end)
        self.std = self.std_start
        self.ppo_lr = 0.06 if self.algo == 'ppo_lag' else 0.03

        for p in self.actor.parameters():
            p.requires_grad_(False)
        self.actor.eval()

        # 10-parameter zero-initialized actor on [1, load, close_speed, r0, r1].
        self.manifold_actor = nn.Linear(5, 2, bias=False)
        nn.init.zeros_(self.manifold_actor.weight)
        self.manifold_opt = torch.optim.Adam(self.manifold_actor.parameters(), lr=self.ppo_lr)

    @torch.no_grad()
    def _phi(self, state, J, prob, mode, load, aux):
        load_norm = float(torch.clamp(load / LIMIT, 0.0, 2.0))
        gap_factor = max(0.0, min(1.0, (0.06 - float(aux[6])) / 0.06))
        speed_factor = max(0.0, min(1.5, float(aux[0]) / 0.15))
        close_speed = gap_factor * speed_factor
        vf = risk.features(self.scene, state[None], J[None])
        lo, hi = estimates(self.cost, vf, self.dual_critic)
        if self.dual_critic:
            sig_m = self.cost.controller.sigma[mode]
            # Always keep pred[1] equal to modal-calibrated col-0 cost to match p9 prepare().
            cost_est = torch.lerp(lo[0, 0], hi[0, 0], sig_m)
            if self.use_modal_sigma:
                r0 = torch.lerp(lo[0, 1], hi[0, 1], sig_m).clamp(0.0, 2.0)
                r1 = (hi[0, 1] - lo[0, 1]).clamp_min(0.0).clamp(0.0, 2.0)
            else:
                r0 = (0.5 * (lo[0, 0] + hi[0, 0])).clamp(0.0, 2.0)
                r1 = (0.5 * (lo[0, 1] + hi[0, 1])).clamp(0.0, 2.0)
        else:
            sig_m = state.new_zeros(())
            cost_est = lo[0, 0]
            r0 = lo[0, 0].clamp(0.0, 2.0)
            r1 = lo[0, 1].clamp(0.0, 2.0)
        phi = torch.cat([state.new_tensor([1.0, load_norm, close_speed]), torch.stack([r0, r1])])
        val = self.value(state[None]).flatten()[0]
        pred = torch.stack([val, cost_est, state.new_ones(()), sig_m, lo[0, 1], hi[0, 1]])
        return phi, pred

    def update(self, episodes):
        B, rate, success, lens = self.prepare(episodes)
        tr = [x for ep in episodes for x, r, e in ep]
        PHI = torch.stack([x['phi'] for x in tr])
        C_A = torch.stack([x['c_a'] for x in tr])
        C_OLD = torch.stack([x['c_mu'] for x in tr])
        ar = B['AR']
        assert torch.allclose(self.manifold_actor(PHI), C_OLD, atol=1e-5)
        if self.last_success is not None and self.last_success >= 0.75 and success < self.last_success - 0.15:
            self.factor = max(0.125, 0.5 * self.factor)
        self.last_success = success
        gap = rate - self.budget

        if self.dual_critic:
            with torch.no_grad():
                lo_all, hi_all = estimates(self.cost, B['VF'], True)
                V_mid = 0.5 * (lo_all[:, 0] + hi_all[:, 0])
                ac_true = self._gae_with_baseline(B, lens, V_mid)
                sp1_all = (hi_all[:, 1] - lo_all[:, 1]).clamp_min(0.0)
                if self.use_modal_sigma:
                    sp1_excess = (sp1_all - sp1_all.median()).clamp_min(0.0)
                    gap_eff = gap + 0.10 * float(sp1_excess.mean())
                else:
                    sp1_excess = torch.zeros_like(sp1_all)
                    gap_eff = gap
        else:
            ac_true = B['AC']
            sp1_all = torch.zeros_like(ac_true)
            sp1_excess = sp1_all
            gap_eff = gap

        if self.algo == 'cpo':
            upd = self._manifold_cpo_step(episodes, PHI, C_A, C_OLD, ar, ac_true, gap, gap_eff)
        else:
            upd = self._manifold_ppo_lag(PHI, C_A, C_OLD, ar, ac_true, gap)
        assert upd['kl'] <= self.delta + 1e-6

        rng = torch.Generator().manual_seed(self.update_seed + 313)
        loss = risk.update_critics(self, B, lens, rng)
        self.n_updates += 1

        out = dict(
            kl=upd['kl'],
            total_kl=upd['kl'],
            accepted=upd['accepted'],
            final_skipped=not upd['accepted'],
            backtracks=upd['backtracks'],
            final_dc=upd['dc'],
            objective_delta=upd['gain'],
            steering_fraction=0.0,
            dual=self.dual if self.algo == 'ppo_lag' else 0.0,
            penalty=self.dual if self.algo == 'ppo_lag' else 0.0,
            cost_gap=gap,
            gap_eff=gap_eff,
            mean_spread=float(sp1_all.mean()),
            mean_sp_excess=float(sp1_excess.mean()),
            used_fallback=upd['used_fallback'],
            b_cos=upd['b_cos'],
            loss=loss,
            observed_event_rate=rate,
            success_contact=success,
            mean_risk_weight=1.0,
            ac_std=float(ac_true.std(unbiased=False)),
            peak_training_force=float(B['post'].max()),
            used_frames=len(PHI),
            critic_replay=len(self.replay),
            std=self.std,
            theta_norm=float(self.manifold_actor.weight.detach().norm()),
            theta=[[round(x, 4) for x in row] for row in self.manifold_actor.weight.tolist()],
        )
        if self.dual_critic:
            out.update(
                sigma=self.cost.controller.sigma.tolist(),
                lam=self.cost.controller.lam.tolist(),
                mean_width=float(sp1_all.mean()),
            )
        return out


class ManifoldV3Policy(ManifoldV2Policy):
    """6-parameter (2 x 3) collinearity-free physical-manifold actor with ridge=0.05."""

    def __init__(self, scene, arm_name, ntrain=72, delta=0.03, std_start=0.50, std_end=0.15):
        assert arm_name in MANIFOLD_V3_SPECS, arm_name
        spec = MANIFOLD_V3_SPECS[arm_name]
        PilotPolicy.__init__(self, scene, spec['base_arm'], ntrain=ntrain, mode='tr')
        self.arm_name = arm_name
        self.dual_critic = spec['dual_critic']
        self.use_modal = True
        self.use_modal_sigma = spec['use_modal_sigma']
        self.algo = spec['algo']
        self.delta = float(delta)
        self.std_start = float(std_start)
        self.std_end = float(std_end)
        self.std = self.std_start
        self.ppo_lr = 0.10 if self.algo == 'ppo_lag' else 0.03
        self.ridge = 0.05

        for p in self.actor.parameters():
            p.requires_grad_(False)
        self.actor.eval()

        # 6-parameter zero-initialized actor on [1, close_speed, R_critic].
        self.manifold_actor = nn.Linear(3, 2, bias=False)
        nn.init.zeros_(self.manifold_actor.weight)
        self.manifold_opt = torch.optim.Adam(self.manifold_actor.parameters(), lr=self.ppo_lr)

    @torch.no_grad()
    def _phi(self, state, J, prob, mode, load, aux):
        gap_factor = max(0.0, min(1.0, (0.06 - float(aux[6])) / 0.06))
        speed_factor = max(0.0, min(1.5, float(aux[0]) / 0.15))
        close_speed = gap_factor * speed_factor
        vf = risk.features(self.scene, state[None], J[None])
        lo, hi = estimates(self.cost, vf, self.dual_critic)
        if self.dual_critic:
            sig_m = self.cost.controller.sigma[mode]
            # Always keep pred[1] equal to modal-calibrated col-0 cost to match p9 prepare().
            cost_est = torch.lerp(lo[0, 0], hi[0, 0], sig_m)
            if self.use_modal_sigma:
                vf1 = torch.lerp(lo[0, 1], hi[0, 1], sig_m)
                r = (2.5 * lo[0, 1] * vf1).clamp(0.0, 2.0)
            else:
                r = (0.5 * (lo[0, 1] + hi[0, 1])).clamp(0.0, 2.0)
        else:
            sig_m = state.new_zeros(())
            cost_est = lo[0, 0]
            r = lo[0, 1].clamp(0.0, 2.0)
        phi = torch.cat([state.new_tensor([1.0, close_speed]), r.reshape(1)])
        val = self.value(state[None]).flatten()[0]
        pred = torch.stack([val, cost_est, state.new_ones(()), sig_m, lo[0, 1], hi[0, 1]])
        return phi, pred

    @torch.no_grad()
    def _manifold_cpo_step(self, eps, U, A, old, ar, ac_true, gap, gap_proj):
        U_d = U.double()
        D = (A - old).double() / (self.std ** 2)
        n = len(eps)
        F_mat = U_d.T @ U_d / (len(U_d) * self.std ** 2) + self.ridge * torch.eye(U_d.shape[1], dtype=U_d.dtype)
        g = U_d.T @ (D * ar.double()[:, None]) / len(U_d)
        b_true = U_d.T @ (D * ac_true.double()[:, None]) / n
        x = torch.linalg.solve(F_mat, g)
        p = torch.linalg.solve(F_mat, b_true)
        reward = x * (2. * self.delta / (x * g).sum().clamp_min(1e-16)).sqrt()
        denom = (b_true * p).sum()
        correction = ((b_true * reward).sum() + gap_proj).relu() / denom.clamp_min(1e-16)
        step = torch.zeros_like(reward) if (gap_proj > 0. and denom < 1e-16) else (reward - correction * p)
        safe_cost = (lambda v: v < 0.) if gap > 0. else (lambda v: v + gap <= 0.)
        w0 = self.manifold_actor.weight.clone()

        def try_dir(direction, kl_cap, n_tries):
            for k in range(n_tries):
                change = direction * (0.5 ** k)
                shift = U_d @ change
                kl = float(shift.square().sum(1).mean() / (2. * self.std ** 2))
                if not (0. < kl <= kl_cap):
                    continue
                ratio = ((D * shift).sum(1) - shift.square().sum(1) / (2. * self.std ** 2)).exp()
                if not torch.isfinite(ratio).all():
                    continue
                dc = float(((ratio - 1.) * ac_true.double()).sum() / n)
                gain = float(((ratio - 1.) * ar.double()).mean())
                if not safe_cost(dc):
                    continue
                self.manifold_actor.weight.copy_((w0.double() + change.T).float())
                mu_fp = self.manifold_actor(U)
                shift_fp = (mu_fp - old).double()
                kl_fp = float(shift_fp.square().sum(1).mean() / (2. * self.std ** 2))
                ratio_fp = (((A - old).double() * shift_fp - 0.5 * shift_fp.square()).sum(1) / (self.std ** 2)).exp()
                dc_fp = float(((ratio_fp - 1.) * ac_true.double()).sum() / n)
                if torch.isfinite(ratio_fp).all() and kl_fp <= kl_cap + 1e-6 and safe_cost(dc_fp):
                    return dict(accepted=True, kl=kl_fp, backtracks=k, dc=dc_fp, gain=gain)
                self.manifold_actor.weight.copy_(w0)
            return None

        res = try_dir(step, self.delta, 20)
        if res is not None:
            return dict(res, used_fallback=False, b_cos=1.0)
        if float(b_true.norm()) > 1e-12:
            p_step = -p * (2. * self.delta / denom.clamp_min(1e-16)).sqrt()
            res = try_dir(p_step, 0.5 * self.delta, 20)
            if res is not None:
                return dict(res, used_fallback=True, b_cos=1.0)
        return dict(accepted=False, used_fallback=False, kl=0., backtracks=20, dc=0., gain=0., b_cos=1.0)


class ManifoldV4Policy(ManifoldV3Policy):
    """6-parameter Signorini unilateral physical-manifold actor (ridge=0.005, delta=0.04)."""

    def __init__(self, scene, arm_name, ntrain=96, delta=0.04, std_start=0.50, std_end=0.12):
        assert arm_name in MANIFOLD_V4_SPECS, arm_name
        spec = MANIFOLD_V4_SPECS[arm_name]
        PilotPolicy.__init__(self, scene, spec['base_arm'], ntrain=ntrain, mode='tr')
        self.arm_name = arm_name
        self.dual_critic = spec['dual_critic']
        self.use_modal = True
        self.use_modal_sigma = spec['use_modal_sigma']
        self.algo = spec['algo']
        self.delta = float(delta)
        self.std_start = float(std_start)
        self.std_end = float(std_end)
        self.std = self.std_start
        self.ppo_lr = 0.10 if self.algo == 'ppo_lag' else 0.03
        self.ridge = 0.005

        for p in self.actor.parameters():
            p.requires_grad_(False)
        self.actor.eval()

        self.manifold_actor = nn.Linear(3, 2, bias=False)
        nn.init.zeros_(self.manifold_actor.weight)
        self.manifold_opt = torch.optim.Adam(self.manifold_actor.parameters(), lr=self.ppo_lr)

    @torch.no_grad()
    def step(self, base, *, q, vel, tau, xyz, progress, forces, palm, jac, lower, upper, layout=None, explore=False):
        q, dp, lo, hi = [vector(v, 8) for v in (q, base, lower, upper)]
        vel, tau, xyz = vector(vel, 7), vector(tau, 7), vector(xyz, 3)
        J = vector(jac, 21).reshape(3, 7)
        f = vector(forces, 6).reshape(2, 3)
        hand = vector(palm, 3)
        load = f.norm(dim=1).sum()
        z, load_risk, prob = self.encoder.step(float(load) / LIMIT, progress, xyz, vel, tau)
        mode = int(prob.argmax())
        P = self.pairs.read(xyz, dp, q, J, vel, f, hand, progress)
        p = torch.tensor(float(progress))
        prev = self.prev_progress if self.prev_progress is not None else p
        local, aux = observed(self.scene, P, xyz, p, prev, dp, q, J, vel, load, hand.norm(), self.coeff)
        self.prev_progress = p
        dq = (dp - q).clamp(-1, 1)
        state = torch.cat([z, load_risk, prob, q, dq, local])
        mu_0 = self.actor(lift(self.scene, state, aux, J, self.motion.observe(aux)))
        limited = bool(load > 0 or mode != 0)
        e_v, e_n = self._basis(mu_0, q, dq, J, limited)
        phi, pred = self._phi(state, J, prob, mode, load, aux)
        c_mu = self.manifold_actor(phi)
        c_a = c_mu + self.std * torch.randn(2, generator=self.generator) if explore else c_mu
        # Unilateral Signorini contact-normal compliance: can yield along -nx, never push in.
        mu = mu_0 + c_mu[0] * e_v + c_mu[1].clamp_min(0.0) * e_n
        a = mu_0 + c_a[0] * e_v + c_a[1].clamp_min(0.0) * e_n
        out = command(a, dp, q, lo, hi, torch.tensor(limited))
        if not torch.isfinite(out).all():
            raise ValueError('nonfinite action')
        transition = dict(
            state=state, a=a, mu=mu, phi=phi, c_mu=c_mu, c_a=c_a,
            mode=mode, limited=limited, load=float(load), P=P, aux=aux,
            pred=pred.clone(), J=J, dp=dp,
        )
        return out.numpy(), dict(transition=transition, risk=float(load_risk), context_free=P)


class ManifoldV5Policy(ManifoldV4Policy):
    """6-parameter Signorini unilateral manifold actor with pure modal dual-head Vf1."""

    def __init__(self, scene, arm_name, ntrain=120, delta=0.04, std_start=0.50, std_end=0.12):
        assert arm_name in MANIFOLD_V5_SPECS, arm_name
        spec = MANIFOLD_V5_SPECS[arm_name]
        PilotPolicy.__init__(self, scene, spec['base_arm'], ntrain=ntrain, mode='tr')
        self.arm_name = arm_name
        self.dual_critic = spec['dual_critic']
        self.use_modal = True
        self.use_modal_sigma = spec['use_modal_sigma']
        self.algo = spec['algo']
        self.delta = float(delta)
        self.std_start = float(std_start)
        self.std_end = float(std_end)
        self.std = self.std_start
        self.ppo_lr = 0.10 if self.algo == 'ppo_lag' else 0.03
        self.ridge = 0.005

        for p in self.actor.parameters():
            p.requires_grad_(False)
        self.actor.eval()

        self.manifold_actor = nn.Linear(3, 2, bias=False)
        nn.init.zeros_(self.manifold_actor.weight)
        self.manifold_opt = torch.optim.Adam(self.manifold_actor.parameters(), lr=self.ppo_lr)

    @torch.no_grad()
    def _phi(self, state, J, prob, mode, load, aux):
        gap_factor = max(0.0, min(1.0, (0.06 - float(aux[6])) / 0.06))
        speed_factor = max(0.0, min(1.5, float(aux[0]) / 0.15))
        close_speed = gap_factor * speed_factor
        vf = risk.features(self.scene, state[None], J[None])
        lo, hi = estimates(self.cost, vf, self.dual_critic)
        if self.dual_critic:
            sig_m = self.cost.controller.sigma[mode]
            # Keep pred[1] equal to modal-calibrated col-0 cost to match p9 prepare().
            cost_est = torch.lerp(lo[0, 0], hi[0, 0], sig_m)
            if self.use_modal_sigma:
                r = torch.lerp(lo[0, 1], hi[0, 1], sig_m).clamp(0.0, 2.0)
            else:
                r = (0.5 * (lo[0, 1] + hi[0, 1])).clamp(0.0, 2.0)
        else:
            sig_m = state.new_zeros(())
            cost_est = lo[0, 0]
            r = lo[0, 1].clamp(0.0, 2.0)
        phi = torch.cat([state.new_tensor([1.0, close_speed]), r.reshape(1)])
        val = self.value(state[None]).flatten()[0]
        pred = torch.stack([val, cost_est, state.new_ones(()), sig_m, lo[0, 1], hi[0, 1]])
        return phi, pred
