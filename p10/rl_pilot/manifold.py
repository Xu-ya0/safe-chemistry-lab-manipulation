"""Physical-manifold residual controllers, including the six-parameter M5 and P1 actors."""
import copy
import json
import math
import torch
from torch import nn
from p3 import learn
from p3.actuation import command
from p3.basis import AUX, STATE_DIM, observed
from p8 import risk
from p8.protocol import BATCH, LIMIT
from p8.servo.kinematics import axes
from p8.vector.model import estimates
from p9.advance.memory import History
from p9.features import lift
from p10.rl_pilot.policy import PilotPolicy, checked_exploration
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
    'm5_ours': dict(base_arm='ours', dual_critic=True, use_modal_sigma=True, use_spread_margin=True, algo='cpo'),
    'm5_ablate': dict(base_arm='ours', dual_critic=True, use_modal_sigma=False, use_spread_margin=False, algo='cpo'),
    'm5_pcpo': dict(base_arm='pcpo', dual_critic=False, use_modal_sigma=False, use_spread_margin=False, algo='cpo'),
    'm5_ppo_lag': dict(base_arm='ppo_lag', dual_critic=False, use_modal_sigma=False, use_spread_margin=False, algo='ppo_lag'),
}

# P1 orthogonal ablation matrix (issue.md Section 5): isolates dual-head, modal fusion, and spread margin.
P1_SPECS = {
    'p1_pcpo': dict(base_arm='pcpo', dual_critic=False, use_modal_sigma=False, use_spread_margin=False, algo='cpo'),
    'p1_ppo_lag': dict(base_arm='ppo_lag', dual_critic=False, use_modal_sigma=False, use_spread_margin=False, algo='ppo_lag'),
    'p1_dual_mid': dict(base_arm='ours', dual_critic=True, use_modal_sigma=False, use_spread_margin=False, algo='cpo'),
    'p1_modal_only': dict(base_arm='ours', dual_critic=True, use_modal_sigma=True, use_spread_margin=False, algo='cpo'),
    'p1_margin_only': dict(base_arm='ours', dual_critic=True, use_modal_sigma=False, use_spread_margin=True, algo='cpo'),
    'p1_full': dict(base_arm='ours', dual_critic=True, use_modal_sigma=True, use_spread_margin=True, algo='cpo'),
}


class RawDPPolicy:
    """Unmodified frozen Visual DP passthrough (zero prior, zero decoder modification; issue.md Q9)."""

    def __init__(self, scene):
        self.scene = scene
        self.n_updates = 0

    def begin(self, seed):
        pass

    def state(self):
        return dict(n_updates=0, raw_dp=True)

    def restore(self, d):
        self.n_updates = 0

    def audit(self, ep):
        return PilotPolicy.audit(self, ep)

    def step(self, base, *, q, vel, tau, xyz, progress, forces, palm, jac, lower, upper, layout=None, explore=False):
        import numpy as np
        dp = vector(base, 8)
        f = vector(forces, 6).reshape(2, 3)
        load = float(f.norm(dim=1).sum())
        transition = dict(
            state=torch.zeros(STATE_DIM),
            a=torch.zeros_like(dp),
            mu=torch.zeros_like(dp),
            mode=0,
            limited=False,
            load=load,
            P=torch.zeros(16),
            aux=torch.zeros(len(AUX)),
            pred=torch.zeros(6),
            J=vector(jac, 21).reshape(3, 7),
            dp=dp.clone(),
        )
        return np.asarray(base, dtype=float).copy(), dict(transition=transition, risk=0.0, context_free=torch.zeros(16))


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
        if self.next_std is None:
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
    """Joint actor/critic and exploration checks on the latent Gaussian."""

    def __init__(self, scene, arm_name, ntrain=120, delta=0.04, std_start=0.50, std_end=0.12):
        specs = {**MANIFOLD_V5_SPECS, **P1_SPECS}
        assert arm_name in specs, arm_name
        spec = specs[arm_name]
        PilotPolicy.__init__(self, scene, spec['base_arm'], ntrain=ntrain, mode='tr')
        self.arm_name = arm_name
        self.dual_critic = spec['dual_critic']
        self.use_modal = True
        self.use_modal_sigma = spec['use_modal_sigma']
        self.use_spread_margin = spec.get('use_spread_margin', spec['use_modal_sigma'])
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

    def audit(self, ep):
        record = super().audit(ep)
        # The normal coordinate is rectified before execution. Never infer its
        # signed sample from the executed action in future replays.
        for key in ('phi', 'c_mu', 'c_a'):
            record[key] = torch.stack([x[key] for x, _, _ in ep]).detach().numpy()
        return record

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

    @torch.no_grad()
    def _recompute_phi_batch(self, phi_old, vf, modes):
        lo, hi = estimates(self.cost, vf, self.dual_critic)
        if self.dual_critic:
            if self.use_modal_sigma:
                sig = self.cost.controller.sigma[modes]
                r = torch.lerp(lo[:, 1], hi[:, 1], sig).clamp(0.0, 2.0)
            else:
                r = (0.5 * (lo[:, 1] + hi[:, 1])).clamp(0.0, 2.0)
        else:
            r = lo[:, 1].clamp(0.0, 2.0)
        return torch.cat([phi_old[:, :2], r[:, None]], dim=1)

    @staticmethod
    def _event_advantages(episodes, rate):
        """Pure 0/1 first-exceedance probability advantage (Q3): E_ep - batch_rate per step (gamma=1.0)."""
        chunks = []
        for ep in episodes:
            # Indicator that an exceedance happens at or after step t inside this episode
            seen = 0.0
            vals = [0.0] * len(ep)
            for idx in range(len(ep) - 1, -1, -1):
                if float(ep[idx][2]) > 0.0:
                    seen = 1.0
                vals[idx] = seen - rate
            chunks.append(torch.tensor(vals, dtype=torch.float32))
        return torch.cat(chunks)

    def _modal_state(self):
        # The controller is not an nn.Module. Its two tensors are absent
        # from cost.state_dict(), yet sigma changes the actor's features.
        if not self.dual_critic:
            return {}
        return {k: getattr(self.cost.controller, k).detach().clone() for k in ('sigma', 'lam')}

    @torch.no_grad()
    def _load_modal(self, state):
        for key, value in state.items():
            getattr(self.cost.controller, key).copy_(value)

    def _snapshot_full(self):
        return dict(
            n_updates=self.n_updates,
            modal=self._modal_state(),
            next_std=self.next_std,
            actor_w=self.manifold_actor.weight.detach().clone(),
            actor_opt=copy.deepcopy(self.manifold_opt.state_dict()),
            cost=copy.deepcopy(self.cost.state_dict()),
            value=copy.deepcopy(self.value.state_dict()),
            critic_opt=copy.deepcopy(self.opt.state_dict()),
            replay=[(t[0].clone(), t[1].clone(), t[2].clone(), t[3].clone()) for t in self.replay],
            dual=float(self.dual),
            factor=float(self.factor),
            last_success=self.last_success,
            std=float(self.std),
        )

    def _restore_full(self, snap):
        self.n_updates = snap['n_updates']
        self.next_std = snap['next_std']
        self._load_modal(snap['modal'])
        with torch.no_grad():
            self.manifold_actor.weight.copy_(snap['actor_w'])
        self.manifold_opt.load_state_dict(copy.deepcopy(snap['actor_opt']))
        self.cost.load_state_dict(copy.deepcopy(snap['cost']))
        self.value.load_state_dict(copy.deepcopy(snap['value']))
        self.opt.load_state_dict(copy.deepcopy(snap['critic_opt']))
        self.replay = [(t[0].clone(), t[1].clone(), t[2].clone(), t[3].clone()) for t in snap['replay']]
        self.dual = float(snap['dual'])
        self.factor = float(snap['factor'])
        self.last_success = snap['last_success']
        self.std = float(snap['std'])

    @staticmethod
    def _interp_cost_state(cost0, cost_cand, alpha):
        if alpha == 0.0:
            return cost0
        if alpha == 1.0:
            return cost_cand
        out = {}
        for k in cost0:
            v0, vc = cost0[k], cost_cand[k]
            if torch.is_floating_point(v0):
                out[k] = v0 + alpha * (vc - v0)
            else:
                out[k] = vc if alpha > 0.0 else v0
        return out

    def _next_std(self, n_updates_after):
        denom = max(1, self.spec.train // BATCH - 1)
        return float(self.std_start - (self.std_start - self.std_end) * min(1.0, n_updates_after / denom))

    def _full_policy_metrics(self, w_cand, phi_cand, c_a, c_old, ar, ac_true, ac_event, n_ep, std_val):
        mu_full = phi_cand @ w_cand.T
        shift = (mu_full - c_old).double()
        kl_full = float(shift.square().sum(1).mean() / (2.0 * std_val ** 2))
        log_r = (((c_a - c_old).double() * shift - 0.5 * shift.square()).sum(1) / (std_val ** 2))
        ratio = log_r.exp()
        if not torch.isfinite(ratio).all():
            return None
        dc = float(((ratio - 1.0) * ac_true.double()).sum() / n_ep)
        dc_event = float(((ratio - 1.0) * ac_event.double()).sum() / n_ep)
        gain = float(((ratio - 1.0) * ar.double()).mean())
        return dict(kl=kl_full, dc=dc, dc_event=dc_event, gain=gain, mu=mu_full)

    def _search_actor_full(self, phi_old, phi_cand, c_a, c_old, ar, ac_true, ac_event, gap, gap_proj, n_ep, w0, opt0, dual0, std_eval):
        """Search actor step on candidate PHI_cand, verifying FULL-POLICY KL, shaped cost, and pure 0/1 event cost."""
        U_d = phi_old.double()
        D = (c_a - c_old).double() / (std_eval ** 2)
        safe_cost = (lambda v: v < 0.0) if gap > 0.0 else (lambda v: v + gap <= 0.0)
        safe_event = (lambda v: v <= 0.0) if gap > 0.0 else (lambda v: v + gap <= 0.0)

        with torch.no_grad():
            critic_shift = (phi_cand @ w0.T - c_old).double()
            critic_kl = float(critic_shift.square().sum(1).mean() / (2.0 * std_eval ** 2))

        # Real cosine between shaped cost gradient and pure 0/1 exceedance event gradient (Q5)
        b_true = U_d.T @ (D * ac_true.double()[:, None]) / n_ep
        b_event = U_d.T @ (D * ac_event.double()[:, None]) / n_ep
        b_denom = (b_true.norm() * b_event.norm())
        b_cos = float((b_true * b_event).sum() / b_denom) if float(b_denom) > 1e-16 else 0.0

        def accept_w(w_cand, kl_cap):
            m = self._full_policy_metrics(w_cand, phi_cand, c_a, c_old, ar, ac_true, ac_event, n_ep, std_eval)
            if m is None or not (m['kl'] <= kl_cap + 1e-6):
                return None
            if not (safe_cost(m['dc']) and safe_event(m['dc_event'])):
                return None
            # Actor-only KL for diagnostics
            a_shift = (phi_old @ w_cand.T - c_old).double()
            actor_kl = float(a_shift.square().sum(1).mean() / (2.0 * std_eval ** 2))
            return dict(m, w=w_cand.clone(), actor_kl=actor_kl, critic_kl=critic_kl)

        if self.algo == 'cpo':
            F_mat = U_d.T @ U_d / (len(U_d) * std_eval ** 2) + self.ridge * torch.eye(U_d.shape[1], dtype=U_d.dtype)
            g = U_d.T @ (D * ar.double()[:, None]) / len(U_d)
            x = torch.linalg.solve(F_mat, g)
            p = torch.linalg.solve(F_mat, b_true)
            reward = x * (2.0 * self.delta / (x * g).sum().clamp_min(1e-16)).sqrt()
            denom = (b_true * p).sum()
            raw_corr = ((b_true * reward).sum() + gap_proj)
            proj_active = bool(float(raw_corr) > 0.0)
            correction = raw_corr.relu() / denom.clamp_min(1e-16)
            step = torch.zeros_like(reward) if (gap_proj > 0.0 and denom < 1e-16) else (reward - correction * p)

            # Try CPO projected step first
            for k in range(20):
                change = step * (0.5 ** k)
                w_cand = (w0.double() + change.T).float()
                res = accept_w(w_cand, self.delta)
                if res is not None:
                    return dict(res, accepted=True, used_fallback=False, backtracks=k, b_cos=b_cos, proj_active=proj_active, dual=0.0, opt_state=opt0)

            # Fallback along pure cost-descent direction -p (tighter KL cap 0.5*delta)
            if float(b_true.norm()) > 1e-12:
                p_step = -p * (2.0 * self.delta / denom.clamp_min(1e-16)).sqrt()
                for k in range(20):
                    change = p_step * (0.5 ** k)
                    w_cand = (w0.double() + change.T).float()
                    res = accept_w(w_cand, 0.5 * self.delta)
                    if res is not None:
                        return dict(res, accepted=True, used_fallback=True, backtracks=k, b_cos=b_cos, proj_active=True, dual=0.0, opt_state=opt0)

            # Also try zero actor change if critic update alone satisfies full-policy safety & KL
            res0 = accept_w(w0, self.delta)
            if res0 is not None:
                return dict(res0, accepted=True, used_fallback=False, backtracks=0, b_cos=b_cos, proj_active=proj_active, dual=0.0, opt_state=opt0)
            return dict(accepted=False, used_fallback=False, backtracks=20, b_cos=b_cos, proj_active=proj_active, critic_kl=critic_kl, dual=0.0)

        # PPO-Lag branch (same full-policy KL / cost / event verification)
        dual_new = max(0.0, min(5.0, float(dual0) + 0.5 * float(gap)))
        penalty = max(0.0, float(dual_new))
        adv_comb = (ar.double() - penalty * ac_true.double())
        adv_norm = (adv_comb - adv_comb.mean()) / adv_comb.std(unbiased=False).clamp_min(1e-6)
        with torch.no_grad():
            self.manifold_actor.weight.copy_(w0)
        self.manifold_opt.load_state_dict(copy.deepcopy(opt0))
        with torch.enable_grad():
            for _ in range(12):
                mu = self.manifold_actor(phi_old)
                shift = mu - c_old
                ratio = (((c_a - c_old) * shift - 0.5 * shift.square()).sum(1) / (std_eval ** 2)).exp()
                clipped = ratio.clamp(0.8, 1.2)
                loss = -torch.minimum(ratio * adv_norm.float(), clipped * adv_norm.float()).mean()
                self.manifold_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.manifold_actor.parameters(), 2.0)
                self.manifold_opt.step()
                with torch.no_grad():
                    kl_a = float((self.manifold_actor(phi_old) - c_old).square().sum(1).mean() / (2.0 * std_eval ** 2))
                if kl_a > self.delta:
                    break
        w_after = self.manifold_actor.weight.detach().clone()
        opt_after = copy.deepcopy(self.manifold_opt.state_dict())
        proj_active = bool(penalty > 0.0)
        for k in range(20):
            fac = 0.5 ** k
            w_cand = (w0.double() + fac * (w_after - w0).double()).float()
            res = accept_w(w_cand, self.delta)
            if res is not None:
                return dict(res, accepted=True, used_fallback=False, backtracks=k, b_cos=b_cos, proj_active=proj_active, dual=dual_new, opt_state=opt_after)
        res0 = accept_w(w0, self.delta)
        if res0 is not None:
            return dict(res0, accepted=True, used_fallback=False, backtracks=0, b_cos=b_cos, proj_active=proj_active, dual=dual_new, opt_state=opt0)
        return dict(accepted=False, used_fallback=False, backtracks=20, b_cos=b_cos, proj_active=proj_active, critic_kl=critic_kl, dual=dual0)

    def update(self, episodes):
        snap = self._snapshot_full()
        try:
            result = self._update_batch(episodes, snap)
            # Keep strict logging errors inside the rollback boundary.
            json.dumps(result, allow_nan=False)
            return result
        except Exception:
            self._restore_full(snap)
            raise

    def _update_batch(self, episodes, snap):
        B, rate, success, lens = self.prepare(episodes)
        tr = [x for ep in episodes for x, r, e in ep]
        PHI = torch.stack([x['phi'] for x in tr])
        C_A = torch.stack([x['c_a'] for x in tr])
        C_OLD = torch.stack([x['c_mu'] for x in tr])
        VF = B['VF']
        M = B['M']
        ar = B['AR']
        n_ep = len(episodes)
        assert torch.allclose(self.manifold_actor(PHI), C_OLD, atol=1e-5)

        if self.last_success is not None and self.last_success >= 0.75 and success < self.last_success - 0.15:
            self.factor = max(0.125, 0.5 * self.factor)
        self.last_success = success
        gap = rate - self.budget
        ac_event = self._event_advantages(episodes, rate)

        if self.dual_critic:
            with torch.no_grad():
                lo_all, hi_all = estimates(self.cost, VF, True)
                V_mid = 0.5 * (lo_all[:, 0] + hi_all[:, 0])
                ac_true = self._gae_with_baseline(B, lens, V_mid)
                sp1_all = (hi_all[:, 1] - lo_all[:, 1]).clamp_min(0.0)
                if self.use_spread_margin:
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

        # Step 1: produce candidate critic + modal weights update (NOT committed yet)
        rng = torch.Generator().manual_seed(self.update_seed + 313)
        loss_cand = risk.update_critics(self, B, lens, rng)
        modal_cand = self._modal_state()
        cost_cand = copy.deepcopy(self.cost.state_dict())
        val_cand = copy.deepcopy(self.value.state_dict())
        opt_cand = copy.deepcopy(self.opt.state_dict())
        replay_cand = [(t[0].clone(), t[1].clone(), t[2].clone(), t[3].clone()) for t in self.replay]

        # Step 2: joint full-policy verification over damped critic step alpha_c in (1, 0.5, 0.25, 0)
        chosen = None
        chosen_alpha = 0.0
        last_diag = None
        for alpha_c in (1.0, 0.5, 0.25, 0.0):
            with torch.no_grad():
                self.cost.load_state_dict(self._interp_cost_state(snap['cost'], cost_cand, alpha_c))
                self._load_modal(self._interp_cost_state(snap['modal'], modal_cand, alpha_c))
                phi_cand = self._recompute_phi_batch(PHI, VF, M)
            cand = self._search_actor_full(
                PHI, phi_cand, C_A, C_OLD, ar, ac_true, ac_event,
                gap, gap_eff, n_ep, snap['actor_w'], snap['actor_opt'], snap['dual'], snap['std'],
            )
            last_diag = cand
            if cand['accepted']:
                chosen = cand
                chosen_alpha = float(alpha_c)
                with torch.no_grad():
                    self.manifold_actor.weight.copy_(cand['w'])
                self.manifold_opt.load_state_dict(copy.deepcopy(cand['opt_state']))
                self.dual = float(cand['dual'])
                if alpha_c > 0.0:
                    # Keep candidate value/opt/replay aligned with damped critic
                    if alpha_c == 1.0:
                        self.value.load_state_dict(copy.deepcopy(val_cand))
                        self.opt.load_state_dict(copy.deepcopy(opt_cand))
                    else:
                        self.value.load_state_dict(self._interp_cost_state(snap['value'], val_cand, alpha_c))
                        self.opt.load_state_dict(copy.deepcopy(snap['critic_opt']))
                    self.replay = [(t[0].clone(), t[1].clone(), t[2].clone(), t[3].clone()) for t in replay_cand]
                else:
                    self.cost.load_state_dict(copy.deepcopy(snap['cost']))
                    self.value.load_state_dict(copy.deepcopy(snap['value']))
                    self.opt.load_state_dict(copy.deepcopy(snap['critic_opt']))
                    self.replay = [(t[0].clone(), t[1].clone(), t[2].clone(), t[3].clone()) for t in snap['replay']]
                break

        if chosen is None:
            # Complete atomic rollback of actor, critic, modal weights, optimizer, replay, and dual (Q4)
            self._restore_full(snap)
            accepted = False
            actor_kl = 0.0
            critic_kl = float(last_diag['critic_kl']) if last_diag is not None else 0.0
            dc_full = 0.0
            dc_event = 0.0
            gain = 0.0
            backtracks = 20
            used_fallback = False
            b_cos = float(last_diag['b_cos']) if last_diag is not None else 0.0
            proj_active = bool(last_diag['proj_active']) if last_diag is not None else False
        else:
            accepted = True
            actor_kl = float(chosen['actor_kl'])
            critic_kl = float(chosen['critic_kl'])
            dc_full = float(chosen['dc'])
            dc_event = float(chosen['dc_event'])
            gain = float(chosen['gain'])
            backtracks = int(chosen['backtracks'])
            used_fallback = bool(chosen['used_fallback'])
            b_cos = float(chosen['b_cos'])
            proj_active = bool(chosen['proj_active'])

        # A rejected batch still consumes one batch of the fixed data budget.
        # Check the committed model, including restored modal parameters.
        self.n_updates += 1
        std_target = self._next_std(self.n_updates)
        with torch.no_grad():
            phi_final = self._recompute_phi_batch(PHI, VF, M)
            mu_final = self.manifold_actor(phi_final)
            shift_final = (mu_final - C_OLD).double()
            s0 = float(snap['std'])
            full_kl = float(shift_final.square().sum(1).mean() / (2.0 * s0 ** 2))
            expected = chosen['kl'] if accepted else 0.0
            if not (full_kl <= self.delta + 1e-6 and math.isclose(full_kl, expected, abs_tol=1e-8)):
                raise ArithmeticError(f'Committed KL {full_kl} differs from expected {expected} or exceeds cap')
            def deltas(ratio):
                return tuple(float(((ratio - 1.) * adv.double()).sum() / n_ep)
                             for adv in (ac_true, ac_event))

            def admissible(ratio):
                dc, event = deltas(ratio)
                if gap > 0.:
                    return dc < 0. and event <= 0.
                return max(dc, event) + gap <= 0.

            cap = self.delta * (0.5 if used_fallback else 1.0)
            std_after, scheduled_kl, kl_with_std, ratio = checked_exploration(
                C_A, C_OLD, mu_final, s0, std_target, cap, accepted, admissible)
            self.next_std = std_after
            if ratio is not None:
                dc_full, dc_event = deltas(ratio)
                gain = float(((ratio - 1.) * ar.double()).mean())

        out = dict(
            kl=actor_kl,
            actor_kl=actor_kl,
            critic_shift_kl=critic_kl,
            full_policy_kl=full_kl,
            total_kl=full_kl,
            full_policy_kl_with_std=kl_with_std,
            scheduled_kl=scheduled_kl,
            std_target=std_target,
            std_before=float(snap['std']),
            std_after=std_after,
            critic_alpha=chosen_alpha,
            accepted=accepted,
            final_skipped=not accepted,
            backtracks=backtracks,
            final_dc=dc_full,
            final_dc_event=dc_event,
            objective_delta=gain,
            steering_fraction=0.0,
            dual=self.dual if self.algo == 'ppo_lag' else 0.0,
            penalty=self.dual if self.algo == 'ppo_lag' else 0.0,
            cost_gap=gap,
            gap_eff=gap_eff,
            mean_spread=float(sp1_all.mean()),
            mean_sp_excess=float(sp1_excess.mean()),
            used_fallback=used_fallback,
            projection_active=proj_active,
            b_cos=b_cos,
            loss=loss_cand if accepted and chosen_alpha > 0.0 else None,
            observed_event_rate=rate,
            success_contact=success,
            mean_risk_weight=1.0,
            ac_std=float(ac_true.std(unbiased=False)),
            peak_training_force=float(B['post'].max()),
            used_frames=len(PHI),
            critic_replay=len(self.replay),
            std=float(snap['std']),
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
