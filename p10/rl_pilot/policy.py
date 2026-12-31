"""Pilot wrapper around p9.controller.Policy with 4-update std/lr schedule."""
import copy
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from p8.protocol import BATCH
from p9.controller import Policy as P9Policy
from p3 import learn
from p8 import risk
from p8.vector.model import estimates
from suite.algorithms import project


@dataclass(frozen=True)
class PilotArm:
    method: str
    guard: str
    torque: bool
    train: int


def pilot_full_ppo(self, B, gap, rng):
    del rng  # Full passes have no minibatch permutation.
    X, A, old, ar, ac, w = [B[k] for k in ('X', 'A', 'old', 'AR', 'AC', 'W')]
    assert len(X) == len(A) == len(old) == len(ar) == len(ac) == len(w)
    self.dual = max(0., self.dual + .5 * gap)
    extra = self.arm in ('ours', 'ablate')
    penalty = self.dual + (2 * max(0., gap) if extra else 0.)
    adv = ar - penalty * w * ac
    adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(.001)
    n_tot = max(self.spec.train // BATCH, 1)
    rate = .0003 * self.factor * (.55 + .45 * math.cos(math.pi * self.n_updates / n_tot))
    opt = self.actor_opt
    opt.param_groups[0]['lr'] = rate
    free = ((X[:, 168] <= .01) & (X[:, 170:173].sum(1) < .01))
    inv = 1. / self.std ** 2

    def surrogate(mu):
        shift = mu - old
        logp = (((A - old) * shift - .5 * shift.square()).sum(1) * inv)
        ratio = logp.exp()
        out = torch.minimum(ratio * adv, ratio.clamp(.85, 1.15) * adv).mean()
        if extra:
            out = out - .001 * (mu.square().sum(1) * free).mean()
        return out

    kl = 0.
    accepts = trials = passes = 0
    restart = False
    grad_err = None
    stop = 'max_passes'
    for epoch in range(8):
        mu = self.actor(X)
        gain = surrogate(mu)
        opt.zero_grad(set_to_none=True)
        (-gain).backward()
        passes += 1
        if epoch == 0:
            assert torch.allclose(mu, old, atol=1e-5, rtol=1e-5)
            with torch.no_grad():
                step = mu - old
                ratio = (((A - old) * step - .5 * step.square()).sum(1) * inv).exp()
                assert ((ratio >= .85) & (ratio <= 1.15)).all()
                expected = (adv * ratio)[:, None] * (A - mu) * inv
                if extra:
                    expected -= .002 * mu * free[:, None]
                reference = -(expected.double().T @ F.pad(X.double(), (0, 1), value=1.0)) / len(X)
                actual = torch.cat([self.actor.weight.grad, self.actor.bias.grad[:, None]], 1).double()
                grad_err = float((actual - reference).norm() / reference.norm().clamp_min(1e-8))
                assert grad_err < 1e-4, grad_err
                start = float(gain)
        before = copy.deepcopy((self.actor.state_dict(), opt.state_dict()))
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1., error_if_nonfinite=True)
        accepted = False
        for attempt in range(2 if epoch == 0 and bool(opt.state) else 1):
            if attempt:
                self.actor.load_state_dict(before[0])
                opt.state.clear()
                restart = True
            opt.step()
            proposed = copy.deepcopy(self.actor.state_dict())
            with torch.no_grad():
                for k in range(16):
                    trials += 1
                    if k:
                        self.actor.load_state_dict({
                            name: torch.lerp(before[0][name], v, 2. ** (-k))
                            for name, v in proposed.items()
                        })
                    new_mu = self.actor(X)
                    trial = float((new_mu - old).square().sum(1).mean() * (inv / 2))
                    if not math.isfinite(trial):
                        raise ArithmeticError('KL')
                    if trial > self.delta:
                        continue
                    target = float(surrogate(new_mu))
                    if not math.isfinite(target) or target < float(gain.detach()) - 1.e-9:
                        continue
                    accepts += 1
                    accepted = True
                    kl = trial
                    final = target
                    break
            if accepted:
                break
        if not accepted:
            self.actor.load_state_dict(before[0])
            opt.load_state_dict(before[1])
            stop = 'rollback'
            break
        if k:
            stop = 'backtracked'
            break
    if not accepts:
        final = start
    assert final >= start - 1.e-7
    return dict(
        kl=kl, accepted=bool(accepts), full_accepted=accepts, full_passes=passes,
        frame_visits=len(X) * passes, used_frames=len(X), gradient_check=grad_err,
        early_stop=stop != 'max_passes', stop_reason=stop, surrogate_start=start,
        surrogate_end=final, line_trials=trials, lr=rate, dual=self.dual,
        penalty=penalty, moment_restart=restart,
    )


@torch.no_grad()
def checked_exploration(samples, old, mu, before, target, cap, accepted, admissible):
    """Backtrack the scheduled noise change after the mean update.

    For isotropic Gaussians on rollout states, KL(old || new) includes the
    scale ratio in every latent dimension. The surrogate must also use the
    *new* density. A rejected mean update cannot advance the noise schedule.
    """
    dims = old.shape[1]
    shift = (mu - old).double()
    noise = (samples - old).double()
    shift_sq = float(shift.square().sum(1).mean())

    def kl(scale):
        r = (before / scale) ** 2
        return 0.5 * (dims * (r - 1.0 - math.log(r)) + shift_sq / scale ** 2)

    proposed = kl(target)
    for k in range(25):
        scale = before if not accepted or k == 24 else before + (target - before) * (0.5 ** k)
        actual = kl(scale)
        if not math.isfinite(actual) or actual > cap + 1.e-6:
            continue
        # At unchanged std the original search already checked the ratios.
        if scale == before:
            return scale, proposed, actual, None
        log_ratio = (dims * math.log(before / scale)
                     + noise.square().sum(1) / (2.0 * before ** 2)
                     - (noise - shift).square().sum(1) / (2.0 * scale ** 2))
        ratio = log_ratio.exp()
        if torch.isfinite(ratio).all() and admissible(ratio):
            return scale, proposed, actual, ratio
    raise ArithmeticError('Committed mean violates the KL cap at rollout variance')


class PilotPolicy(P9Policy):
    def __init__(self, scene, arm, ntrain=48, use_tr=False, mode=None):
        super().__init__(scene, arm)
        assert ntrain % BATCH == 0 and ntrain >= BATCH
        self.spec = PilotArm(self.spec.method, self.spec.guard, self.spec.torque, ntrain)
        if mode is None:
            mode = 'tr' if use_tr else 'legacy'
        assert mode in ('legacy', 'tr', 'cpo', 'dual'), mode
        self.mode = mode
        self.next_std = None
        self.use_tr = mode in ('tr', 'cpo', 'dual')
        self.pilot_arm = f'{arm}_{mode}' if mode != 'legacy' else arm

    def begin(self, seed):
        super().begin(seed)
        if self.next_std is not None:
            self.std = self.next_std

    def state(self):
        return dict(super().state(), next_std=self.next_std)

    def restore(self, d):
        super().restore(d)
        # Historical checkpoints predate noise backtracking.
        self.next_std = d.get('next_std')

    def ppo(self, B, gap, rng):
        return pilot_full_ppo(self, B, gap, rng)

    @staticmethod
    def _gae_with_baseline(B, lens, V_base):
        chunks = []
        for v_ep, G_ep in zip(V_base.split(lens), B['Y'][:, 0].split(lens), strict=True):
            c_step = G_ep.double() - 0.92 * F.pad(G_ep.double()[1:], (0, 1))
            chunks.append(learn.gae(c_step, v_ep.double(), 0.92).float())
        return torch.cat(chunks)

    @torch.no_grad()
    def _cpo_step(self, eps, X, A, old, ar, ac_step, ac_true, gap, gap_proj=None):
        U = torch.cat([X, torch.ones(len(X), 1, dtype=X.dtype)], 1).double()
        D = (A - old).double() / (self.std ** 2)
        n = len(eps)
        gp = gap if gap_proj is None else gap_proj
        step = project(U, A, old, ar, ac_step, self.std, n, gp, self.delta)
        safe_cost = (lambda v: v < 0.) if gap > 0. else (lambda v: v + gap <= 0.)
        w0 = self.actor.weight.clone()
        b0 = self.actor.bias.clone()

        def try_dir(direction, kl_cap, n_tries):
            for k in range(n_tries):
                change = direction * (0.5 ** k)
                shift = U @ change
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
                self.actor.weight.copy_((w0.double() + change[:-1].T).float())
                self.actor.bias.copy_((b0.double() + change[-1]).float())
                mu_fp = self.actor(X)
                shift_fp = (mu_fp - old).double()
                kl_fp = float(shift_fp.square().sum(1).mean() / (2. * self.std ** 2))
                ratio_fp = (((A - old).double() * shift_fp - 0.5 * shift_fp.square()).sum(1) / (self.std ** 2)).exp()
                dc_fp = float(((ratio_fp - 1.) * ac_true.double()).sum() / n)
                if torch.isfinite(ratio_fp).all() and kl_fp <= kl_cap + 1e-6 and safe_cost(dc_fp):
                    return dict(accepted=True, kl=kl_fp, backtracks=k, dc=dc_fp, gain=gain)
                self.actor.weight.copy_(w0)
                self.actor.bias.copy_(b0)
            return None

        b_true = U.T @ (D * ac_true.double()[:, None]) / n
        if ac_step is ac_true:
            b_cos = 1.0
        else:
            b_step = U.T @ (D * ac_step.double()[:, None]) / n
            b_cos = float((b_true * b_step).sum() / (b_true.norm() * b_step.norm()).clamp_min(1e-16))

        res = try_dir(step, self.delta, 20)
        if res is not None:
            return dict(res, used_fallback=False, b_cos=b_cos)
        if gap_proj is not None:
            F_mat = U.T @ U / (len(U) * self.std ** 2) + 0.01 * torch.eye(U.shape[1], dtype=U.dtype)
            p = torch.linalg.solve(F_mat, b_true)
            p_step = -p * (2. * self.delta / (p * b_true).sum().clamp_min(1e-16)).sqrt()
            res = try_dir(p_step, 0.5 * self.delta, 20)
            if res is not None:
                return dict(res, used_fallback=True, b_cos=b_cos)
        return dict(accepted=False, used_fallback=False, kl=0., backtracks=20, dc=0., gain=0., b_cos=b_cos)

    @torch.no_grad()
    def _dual_cpo_step(self, eps, X, A, old, ar, ac_true, spread, sigma, gap):
        U = torch.cat([X, torch.ones(len(X), 1, dtype=X.dtype)], 1).double()
        D = (A - old).double() / (self.std ** 2)
        n = len(eps)
        F_mat = U.T @ U / (len(U) * self.std ** 2) + 0.01 * torch.eye(U.shape[1], dtype=U.dtype)
        g = U.T @ (D * ar.double()[:, None]) / len(U)
        b_all = U.T @ (D * ac_true.double()[:, None]) / n

        risk_score = spread.double() * (0.5 + sigma.double())
        if (risk_score > 0).any():
            thresh = torch.quantile(risk_score, 0.80)
            mask = (risk_score >= thresh) & (risk_score > 1e-4)
        else:
            mask = torch.zeros(len(X), dtype=torch.bool)
        if int(mask.sum()) >= 32:
            ac_m = ac_true.double() * mask.double()
            b_risk = U.T @ (D * ac_m[:, None]) / n
            b_all_norm = b_all.norm()
            b_risk_norm = b_risk.norm().clamp_min(1e-12)
            scale = b_all_norm / b_risk_norm
            b_blend = 0.65 * b_all + 0.35 * (b_risk * scale)
            b_eff = b_blend * (b_all_norm / b_blend.norm().clamp_min(1e-12))
            b_cos = float((b_all * b_eff).sum() / (b_all.norm() * b_eff.norm()).clamp_min(1e-16))
        else:
            mask = torch.ones(len(X), dtype=torch.bool)
            b_eff = b_all
            b_cos = 1.0

        mean_spread = float(spread.mean())
        gap_eff = gap + 1.5 * mean_spread
        x = torch.linalg.solve(F_mat, g)
        p = torch.linalg.solve(F_mat, b_eff)
        reward_step = x * (2. * self.delta / (x * g).sum().clamp_min(1e-16)).sqrt()
        denom = (b_eff * p).sum()
        correction = ((b_eff * reward_step).sum() + gap_eff).relu() / denom.clamp_min(1e-16)
        step = reward_step - correction * p
        p_step = -p * (2. * self.delta / (p * b_eff).sum().clamp_min(1e-16)).sqrt()

        mask_d = mask.double()

        def eval_fp64(change):
            shift = U @ change
            kl = float(shift.square().sum(1).mean() / (2. * self.std ** 2))
            ratio = ((D * shift).sum(1) - shift.square().sum(1) / (2. * self.std ** 2)).exp()
            if not torch.isfinite(ratio).all():
                return None
            dc_all = float(((ratio - 1.) * ac_true.double()).sum() / n)
            dc_risk = float(((ratio - 1.) * ac_true.double() * mask_d).sum() / n)
            gain = float(((ratio - 1.) * ar.double()).mean())
            return kl, dc_all, dc_risk, gain

        def safe_cost(dc_all, dc_risk, strict=True):
            if gap > 0.:
                return (dc_all < 0.) and (dc_risk < 0. if (strict and mask.any()) else True)
            return (dc_all + gap <= 0.) and (dc_risk <= 0.02 if (strict and mask.any()) else True)

        w0 = self.actor.weight.clone()
        b0 = self.actor.bias.clone()

        def try_direction(direction, kl_cap, n_tries, strict_risk, allow_any_descent=False):
            for k in range(n_tries):
                change = direction * (0.5 ** k)
                ev = eval_fp64(change)
                if ev is None:
                    continue
                kl, dc_all, dc_risk, gain = ev
                if not (0. < kl <= kl_cap):
                    continue
                ok = (dc_all < 0.) if allow_any_descent else safe_cost(dc_all, dc_risk, strict=strict_risk)
                if not ok:
                    continue
                self.actor.weight.copy_((w0.double() + change[:-1].T).float())
                self.actor.bias.copy_((b0.double() + change[-1]).float())
                mu_fp = self.actor(X)
                shift_fp = (mu_fp - old).double()
                kl_fp = float(shift_fp.square().sum(1).mean() / (2. * self.std ** 2))
                ratio_fp = (((A - old).double() * shift_fp - 0.5 * shift_fp.square()).sum(1) / (self.std ** 2)).exp()
                dc_all_fp = float(((ratio_fp - 1.) * ac_true.double()).sum() / n)
                dc_risk_fp = float(((ratio_fp - 1.) * ac_true.double() * mask_d).sum() / n)
                ok_fp = (dc_all_fp < 0.) if allow_any_descent else safe_cost(dc_all_fp, dc_risk_fp, strict=strict_risk)
                if torch.isfinite(ratio_fp).all() and kl_fp <= kl_cap + 1e-6 and ok_fp:
                    return dict(
                        accepted=True, kl=kl_fp, backtracks=k, dc=dc_all_fp,
                        dc_risk=dc_risk_fp, gain=gain, gap_eff=gap_eff,
                        mean_spread=mean_spread, mask_frac=float(mask_d.mean()), b_cos=b_cos,
                    )
                self.actor.weight.copy_(w0)
                self.actor.bias.copy_(b0)
            return None

        # Primary candidate with high-risk verifier.
        res = try_direction(step, self.delta, 20, strict_risk=True)
        if res is not None:
            return dict(res, used_fallback=False)
        # Fallback 1: pure safety descent at tighter KL checking both global & high-risk.
        res = try_direction(p_step, 0.5 * self.delta, 12, strict_risk=True)
        if res is not None:
            return dict(res, used_fallback=True)
        # Fallback 2: pure safety descent at tighter KL ensuring global cost descent.
        res = try_direction(p_step, 0.5 * self.delta, 12, strict_risk=False, allow_any_descent=True)
        if res is not None:
            return dict(res, used_fallback=True)
        return dict(
            accepted=False, used_fallback=False, kl=0., backtracks=20, dc=0., dc_risk=0.,
            gain=0., gap_eff=gap_eff, mean_spread=mean_spread,
            mask_frac=float(mask_d.mean()), b_cos=b_cos,
        )

    def update(self, episodes):
        if self.mode == 'legacy':
            return super().update(episodes)
        B, rate, success, lens = self.prepare(episodes)
        Z, A, old, ar, ac = [B[k] for k in ('Z', 'A', 'old', 'AR', 'AC')]
        assert torch.allclose(self.actor(Z), old, atol=1.e-5)
        if self.last_success is not None and self.last_success >= .75 and success < self.last_success - .15:
            self.factor = max(.125, .5 * self.factor)
        self.last_success = success
        gap = rate - self.budget
        extra_diag = {}
        if self.arm == 'ppo_lag':
            # Use the same high-dimensional inputs that generated old. Keep
            # B['X'] intact for the critics, which consume the raw state.
            W = torch.ones_like(ac)
            rng = torch.Generator().manual_seed(self.update_seed)
            upd = self.ppo(dict(B, X=Z, W=W), gap, rng)
            with torch.no_grad():
                shift = (self.actor(Z) - old).double()
                ratio = (((A - old).double() * shift - 0.5 * shift.square()).sum(1) / self.std ** 2).exp()
                upd['dc'] = float(((ratio - 1.) * ac.double()).sum() / len(episodes))
            upd['gain'] = upd['surrogate_end'] - upd['surrogate_start']
            upd['backtracks'] = upd['line_trials'] - upd['full_passes']
            extra_diag = {k: upd[k] for k in (
                'full_passes', 'full_accepted', 'gradient_check', 'stop_reason', 'line_trials',
                'surrogate_start', 'surrogate_end', 'moment_restart', 'lr',
            )}
        elif self.mode == 'dual':
            with torch.no_grad():
                lo_all, hi_all = estimates(self.cost, B['VF'], True)
                V_mid = 0.5 * (lo_all[:, 0] + hi_all[:, 0])
                ac_true = self._gae_with_baseline(B, lens, V_mid)
                spread = (hi_all[:, 1] - lo_all[:, 1]).clamp_min(0.0)
                sp_excess = (spread - spread.median()).clamp_min(0.0)
                bonus_chunks = []
                for s_ep, sp_ep in zip(B['sigma'].split(lens), sp_excess.split(lens), strict=True):
                    bonus = 0.10 * (0.5 + s_ep) * F.pad(sp_ep[1:], (0, 1))
                    bonus_chunks.append(learn.discount(bonus, 0.92 * 0.95))
                bonus_gae = torch.cat(bonus_chunks)
                ac_dual = ac_true + bonus_gae
                ac_dual = (ac_dual - ac_dual.mean()) * (
                    ac_true.std(unbiased=False) / ac_dual.std(unbiased=False).clamp_min(1e-6)
                )
                gap_eff = gap + 0.25 * float(sp_excess.mean())
            W = torch.ones_like(ac_true)
            upd = self._cpo_step(episodes, Z, A, old, ar, ac_dual, ac_true, gap, gap_proj=gap_eff)
            extra_diag = dict(
                bias_mid=float((B['Y'][:, 0] - V_mid).mean()),
                bias_fused=float((B['Y'][:, 0] - B['risk']).mean()),
                mean_spread=float(spread.mean()),
                mean_sp_excess=float(sp_excess.mean()),
                gap_eff=gap_eff,
                b_cos=upd['b_cos'],
                used_fallback=upd['used_fallback'],
            )
        elif self.mode == 'cpo':
            spread = B['heads'][:, 1] - B['heads'][:, 0]
            W = torch.ones_like(ac)
            upd = self._dual_cpo_step(episodes, Z, A, old, ar, ac, spread, B['sigma'], gap)
        else:
            if self.arm == 'ours':
                low, high = B['heads'][:, 0], B['heads'][:, 1]
                W = learn.risk_weight(B['sigma'], low, high)
                W = W / W.mean().clamp_min(1e-6)
                ac_step = W * ac
            else:
                W = torch.ones_like(ac)
                ac_step = ac
            upd = self._cpo_step(episodes, Z, A, old, ar, ac_step, ac, gap)
        assert upd['kl'] <= self.delta + 1.e-6
        if self.mode == 'tr' and self.arm in ('pcpo', 'ppo_lag'):
            def cost_delta(ratio):
                return float(((ratio - 1.) * ac.double()).sum() / len(episodes))

            def admissible(ratio):
                if self.arm == 'ppo_lag':
                    return True  # Lagrangian penalty, no projection.
                dc = cost_delta(ratio)
                return dc < 0. if gap > 0. else dc + gap <= 0.

            target = .20 - .14 * min(1., (self.n_updates + 1) / max(1, self.spec.train // BATCH - 1))
            scale, proposed, actual, ratio = checked_exploration(
                A, old, self.actor(Z).detach(), self.std, target, self.delta, upd['accepted'], admissible)
            self.next_std = scale
            if ratio is not None:
                upd['dc'] = cost_delta(ratio)
            extra_diag.update(std_before=self.std, std_target=target, std_after=scale,
                              scheduled_kl=proposed, full_policy_kl_with_std=actual)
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
            dual=upd.get('dual', 0.0),
            penalty=upd.get('penalty', 0.0),
            cost_gap=gap,
            loss=loss,
            observed_event_rate=rate,
            success_contact=success,
            mean_risk_weight=float(W.mean()),
            w_std=float(W.std(unbiased=False)),
            ac_std=float(ac.std(unbiased=False)),
            peak_training_force=float(B['post'].max()),
            used_frames=len(Z),
            critic_replay=len(self.replay),
        )
        if extra_diag:
            out.update(extra_diag)
        if self.mode == 'cpo':
            out.update(
                dc_risk=upd['dc_risk'],
                used_fallback=upd['used_fallback'],
                gap_eff=upd['gap_eff'],
                mean_spread=upd['mean_spread'],
                mask_frac=upd['mask_frac'],
                b_cos=upd['b_cos'],
            )
        if self.arm == 'ours':
            out.update(
                sigma=self.cost.controller.sigma.tolist(),
                lam=self.cost.controller.lam.tolist(),
                mean_width=float((B['heads'][:, 1] - B['heads'][:, 0]).mean()),
            )
        return out
