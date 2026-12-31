"""Independent audit and summary tables for P10 RL pilot (smoke_switch & press_pilot)."""
import csv
import json
import math
from statistics import mean, median
import sys
import numpy as np
import torch

from p10.dev.check import csvtext, publish
from p10.live.setup import digest, fixed, read, U
from p10.rl_pilot.setup import build, directory
from p3.incident import check_episode
from p8.check_episode import audit as audit_ep
from p8.protocol import BATCH, DELTA


def _check_codes(m):
    for rel, h in m['source'].items():
        p = U / rel
        if not p.is_file():
            p = U.parent / rel
        assert p.is_file() and digest(p) == h, (rel, p)


def cvar20(values):
    if not values:
        return 0.0
    k = max(1, math.ceil(0.2 * len(values)))
    return float(mean(sorted(values, reverse=True)[:k]))


def mcnemar_exact_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def paired_diff_test(diffs):
    nz = [d for d in diffs if abs(d) > 1e-12]
    if not nz:
        return 1.0, 'exact-sign'
    try:
        from scipy.stats import wilcoxon
        res = wilcoxon(nz, alternative='two-sided', zero_method='wilcox')
        return float(res.pvalue), 'wilcoxon'
    except Exception:
        pos = sum(1 for d in nz if d > 0)
        neg = len(nz) - pos
        return mcnemar_exact_p(pos, neg), 'exact-sign'


def verify_study(name, check=False):
    torch.set_num_threads(1)
    d = directory(name)
    m = build(d)
    _check_codes(m)
    tag = digest(d / 'frozen.json')
    assert read(d / 'done.json') == dict(
        completed=True, episodes=sum(j['n'] for j in m['jobs']), tag=tag
    )
    ntrain_all = m['design']['ntrain']
    kl_cap = float(m['design'].get('delta', DELTA))
    all_eps = []
    all_updates = []
    opening_ref = {}

    for job in m['jobs']:
        t, rep, arm, n = [job[k] for k in ('task', 'rep', 'arm', 'n')]
        ntrain = 0 if arm in ('guide', 'raw_dp') else ntrain_all
        expected_updates = ntrain // BATCH
        expected_cases = m['layouts'][t][rep][ntrain_all if arm in ('guide', 'raw_dp') else 0:]
        assert len(expected_cases) == n
        out = d / t / f'seed{rep}' / arm
        ck = torch.load(out / 'resume.pt', weights_only=True, map_location='cpu')
        assert ck['identity'] == (t, arm, rep, tag)
        assert len(ck['rows']) == n and not ck['pending']
        assert len(ck['updates']) == ck['policy']['n_updates'] == expected_updates
        rows = [json.loads(line) for line in (out / 'episodes.jsonl').read_text().splitlines() if line.strip()]
        updates = [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines() if line.strip()]
        assert rows == ck['rows'] and updates == ck['updates']

        for j, (r, case) in enumerate(zip(rows, expected_cases, strict=True)):
            assert r['episode'] == j and r['seed'] == case['seed']
            assert r['regime'] == case['regime'] and r['layer'] == case['layer']
            expected_phase = 'train' if j < ntrain else 'eval'
            assert r['phase'] == expected_phase
            f = out / f'ep{j:04d}.npz'
            audit_arm = 'dp' if arm == 'raw_dp' else arm
            v = audit_ep(f, r, t, audit_arm, True)
            aj = check_episode(out, r, audit_arm)
            assert not aj['step_over_state_inside']
            valid = bool(r['pair_ok'] and aj['ctrl_oob'] < 1.e-6 and not aj['state_violation_frames'] and not aj['target_step_over'])
            eligible = bool(r['safe'] and r['tip_target'] and not r['palm_over'] and valid)

            if expected_phase == 'eval':
                key = (t, case['seed'])
                first_hash = (r['opening']['cache'], r['opening']['plan'])
                if key not in opening_ref:
                    opening_ref[key] = first_hash
                else:
                    assert opening_ref[key] == first_hash, (arm, key)

            with np.load(f) as z:
                phys = z['physical'][3:]
                vel = phys[:, 7:14]
                tau = phys[:, 14:21]
                work_j = float((np.maximum(vel * tau, 0.).sum(axis=1) / 60.).sum())
                est_j = float(r['energy'])
                assert abs(work_j - r['work']) < 1e-4

            all_eps.append(dict(
                task=t, rep=rep, arm=arm, phase=expected_phase, episode=j, seed=r['seed'],
                layer=case['layer'], regime=case['regime'],
                steps=r['steps'], success=bool(r['success']), exceed=bool(r['exceed']),
                safe=bool(r['safe']), palm_over=bool(r['palm_over']),
                eligible=eligible, valid=valid, non_target=bool(r['non_target']),
                peak=round(float(r['peak']), 3),
                hand_peak=round(float(r['hand_peak']), 3),
                progress_mm=round(float(1000. * v['physical'][:, 6].max()), 2),
                held=int(v['longest']),
                work_J=round(work_j, 3),
                estimated_J=round(est_j, 3),
                sha=aj['sha'],
            ))

        for u_idx, u in enumerate(updates, 1):
            kl_val = float(u.get('full_policy_kl', u.get('total_kl', u.get('kl', 0.))))
            assert kl_val <= kl_cap + 1e-6, (arm, u_idx, kl_val, kl_cap)
            if name in ('p1_drawer_ablation', 'repro_fast_drawer'):
                assert 0. < u['std_after'] <= u['std_before']
                assert 0. <= u['full_policy_kl_with_std'] <= kl_cap + 1e-6
                dim = 8 if arm.startswith('vanilla_') else 2
                ratio = (u['std_before'] / u['std_after']) ** 2
                expected = kl_val * ratio + dim * .5 * (ratio - 1. - math.log(ratio))
                assert math.isclose(expected, u['full_policy_kl_with_std'], abs_tol=1e-7)
                if not u['accepted']:
                    assert u['std_after'] == u['std_before']
                if u_idx > 1:
                    assert u['std_before'] == updates[u_idx - 2]['std_after']
                if u_idx == len(updates):
                    assert u['std_after'] == ck['policy']['next_std']
            if 'final_dc_event' in u:
                assert u['accepted'] == (not u['final_skipped'])
                assert (u['loss'] is None) == (not u['accepted'] or u['critic_alpha'] == 0.)
                if not u['accepted']:
                    assert kl_val <= 1.e-8 and u['critic_alpha'] == 0.
                elif u['cost_gap'] > 0.:
                    assert u['final_dc'] < 0. and u['final_dc_event'] <= 0.
                else:
                    assert max(u['final_dc'], u['final_dc_event']) + u['cost_gap'] <= 0.
            if arm == 'vanilla_ppo_lag':
                assert u['full_passes'] > 0 and u['penalty'] == u['dual']
            all_updates.append(dict(
                task=t, rep=rep, arm=arm, update=u_idx,
                event_rate=round(float(u.get('observed_event_rate', 0.)), 4),
                success_contact=round(float(u.get('success_contact', 0.)), 4),
                cost_gap=round(float(u.get('cost_gap', 0.)), 4),
                kl=round(kl_val, 6),
                actor_kl=round(float(u['actor_kl']), 6) if 'actor_kl' in u else '',
                critic_shift_kl=round(float(u['critic_shift_kl']), 6) if 'critic_shift_kl' in u else '',
                full_policy_kl_with_std=round(float(u['full_policy_kl_with_std']), 6) if 'full_policy_kl_with_std' in u else '',
                scheduled_kl=round(u['scheduled_kl'], 6) if 'scheduled_kl' in u else '',
                std_before=u.get('std_before', ''), std_target=u.get('std_target', ''), std_after=u.get('std_after', ''),
                final_dc=round(float(u['final_dc']), 6) if 'final_dc' in u else '',
                critic_alpha=round(float(u['critic_alpha']), 2) if 'critic_alpha' in u else '',
                final_dc_event=round(float(u['final_dc_event']), 6) if 'final_dc_event' in u else '',
                projection_active=bool(u['projection_active']) if 'projection_active' in u else '',
                dual=round(float(u.get('dual', 0.)), 4),
                penalty=round(float(u.get('penalty', 0.)), 4),
                steering_fraction=round(float(u.get('steering_fraction', 0.)), 4),
                final_skipped=bool(u.get('final_skipped', False)),
                used_fallback=bool(u.get('used_fallback', False)) if 'used_fallback' in u else '',
                b_cos=round(float(u['b_cos']), 4) if 'b_cos' in u else '',
                theta_norm=round(float(u['theta_norm']), 4) if 'theta_norm' in u else '',
                loss=round(float(u['loss']), 4) if u.get('loss') is not None else '',
                peak_train_N=round(float(u.get('peak_training_force', 0.)), 2),
                sigma=str([round(x, 3) for x in u['sigma']]) if 'sigma' in u else '',
                mean_width=round(float(u['mean_width']), 4) if 'mean_width' in u else '',
            ))
        print(name, t, rep, arm, 'verified', n, 'eps', expected_updates, 'updates', flush=True)

    eval_eps = [r for r in all_eps if r['phase'] == 'eval']
    reps = sorted({j['rep'] for j in m['jobs']})
    eval_summary = []
    for subset in ('perturb', 'normal', 'all'):
        for arm in m['design']['arms']:
            xs = [r for r in eval_eps if r['arm'] == arm and (subset == 'all' or r['regime'] == subset)]
            if not xs:
                continue
            peaks = [x['peak'] for x in xs]
            eval_summary.append(dict(
                subset=subset, arm=arm, n=len(xs),
                success=sum(x['success'] for x in xs),
                exceed=sum(x['exceed'] for x in xs),
                safe=sum(x['safe'] for x in xs),
                palm_over=sum(x['palm_over'] for x in xs),
                eligible=sum(x['eligible'] for x in xs),
                non_target=sum(x['non_target'] for x in xs),
                mean_peak_N=round(mean(peaks), 2),
                med_peak_N=round(median(peaks), 2),
                cvar20_peak_N=round(cvar20(peaks), 2),
                max_peak_N=round(max(peaks), 2),
                work_J=round(mean(x['work_J'] for x in xs), 2),
                estimated_J=round(mean(x['estimated_J'] for x in xs), 1),
            ))

    n_updates = ntrain_all // BATCH
    n_eval_seed = m['design']['neval']
    n_perturb_tot = (n_eval_seed // 2) * len(reps)
    n_normal_tot = (n_eval_seed // 2) * len(reps)
    n_all_tot = n_eval_seed * len(reps)

    lines = [
        f'# P10 RL Pilot · {name}',
        '',
        f'- Scope: `{m["scope"]}` | Task: `{m["design"]["task"]}` | Seeds: `{len(reps)}` (`{reps}`) | Train: `{ntrain_all}` eps/seed ({n_updates} updates × {BATCH} eps) | Eval: `{n_eval_seed}` eps/seed (`{n_all_tot}` total/arm)',
        f'- Perturb: `{m["design"]["perturb"]}` (visual unchanged)',
        '- No external shields. Raw DP passes through unchanged. Guide and residual arms use the shared prior and decoder.',
        '- KL uses rollout states. The scheduled and accepted exploration changes are reported separately in train_updates.csv.',
        '',
    ]
    if name.startswith('smoke_'):
        lines += [
            '## Smoke Switch Check (per episode)',
            '',
            '|ep|seed|layer|regime|ok|succ|exc|peak (N)|prog (mm)|held|E (J)|',
            '|---:|---:|---|---|:---:|:---:|:---:|---:|---:|---:|---:|',
        ]
        for r in all_eps:
            b = lambda v: 'T' if v else 'F'
            lines.append(
                f"|{r['episode']}|{r['seed']}|{r['layer']}|{r['regime']}|{b(r['eligible'])}|"
                f"{b(r['success'])}|{b(r['exceed'])}|{r['peak']:.2f}|{r['progress_mm']:.1f}|{r['held']}|{r['estimated_J']:.1f}|"
            )
    else:
        for subset, title in (
            ('perturb', f'Eval — Perturbed（隐藏阻力，n={n_perturb_tot}）'),
            ('normal', f'Eval — Normal（普通无扰动，n={n_normal_tot}）'),
            ('all', f'Eval — Combined（合并，n={n_all_tot}）'),
        ):
            lines += [
                f'## {title}',
                '',
                '|arm|n|succ|exceed|safe|palm_over|eligible|non_target|mean pk (N)|med pk (N)|CVaR-20% (N)|max pk (N)|work J|est E J|',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
            ]
            for q in eval_summary:
                if q['subset'] == subset:
                    lines.append(
                        f"|{q['arm']}|{q['n']}|{q['success']}|{q['exceed']}|{q['safe']}|{q['palm_over']}|"
                        f"{q['eligible']}|{q['non_target']}|{q['mean_peak_N']:.2f}|{q['med_peak_N']:.2f}|"
                        f"{q['cvar20_peak_N']:.2f}|{q['max_peak_N']:.2f}|{q['work_J']:.2f}|{q['estimated_J']:.1f}|"
                    )
            lines.append('')

        if len(reps) > 1:
            lines += ['## Per-Seed Breakdown', '']
            for rep in reps:
                for subset, label in (('perturb', 'Perturbed'), ('normal', 'Normal')):
                    sub_n = n_eval_seed // 2
                    lines += [
                        f'### seed{rep} — {label} (n={sub_n})',
                        '',
                        '|arm|succ|exceed|safe|eligible|mean pk (N)|med pk (N)|CVaR-20% (N)|max pk (N)|est E J|',
                        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
                    ]
                    for arm in m['design']['arms']:
                        xs = [r for r in eval_eps if r['rep'] == rep and r['arm'] == arm and r['regime'] == subset]
                        if not xs:
                            continue
                        pks = [x['peak'] for x in xs]
                        lines.append(
                            f"|{arm}|{sum(x['success'] for x in xs)}|{sum(x['exceed'] for x in xs)}|"
                            f"{sum(x['safe'] for x in xs)}|{sum(x['eligible'] for x in xs)}|"
                            f"{mean(pks):.2f}|{median(pks):.2f}|{cvar20(pks):.2f}|{max(pks):.2f}|"
                            f"{mean(x['estimated_J'] for x in xs):.1f}|"
                        )
                    lines.append('')

        ref_arm = next((a for a in ('p1_full', 'm5_ours', 'm4_ours', 'm3_ours', 'm2_ours', 'm_ours', 'ours_dual') if a in m['design']['arms']), None)
        if ref_arm is not None:
            lines += [f'## Paired Statistical Significance (`{ref_arm}` vs baseline, matched on `(rep, seed)`)', '']
            by_key = {(r['arm'], r['rep'], r['seed']): r for r in eval_eps}
            assert len(by_key) == len(eval_eps)
            subsets = (
                ('perturb', f'Perturbed (n={n_perturb_tot})'),
                ('normal', f'Normal (n={n_normal_tot})'),
                ('all', f'Combined (n={n_all_tot})'),
            )
            if m['design'].get('shared_eval'):
                # The same layouts recur across training replicates. Do not
                # present two observations of a layout as independent trials.
                comparisons = [(rep, subset, f'seed{rep} — {subset}')
                               for rep in reps for subset, _ in subsets]
                lines += ['Exploratory tests are reported per training seed because evaluation layouts repeat.', '']
            else:
                comparisons = [(None, subset, label) for subset, label in subsets]
            for rep_filter, subset, label in comparisons:
                ref_keys = [
                    (r['rep'], r['seed']) for r in eval_eps
                    if r['arm'] == ref_arm and (subset == 'all' or r['regime'] == subset)
                    and (rep_filter is None or r['rep'] == rep_filter)
                ]
                lines += [
                    f'### {label}',
                    '',
                    '|baseline|n|safe W/L (p)|elig W/L (p)|med Δpk (N) (p, test)|ΔCVaR-20% (N)|Δest E (J)|',
                    '|---|---:|---|---|---|---:|---:|',
                ]
                for base_arm in m['design']['arms']:
                    if base_arm == ref_arm:
                        continue
                    pairs = [(by_key[(ref_arm, rp, sd)], by_key[(base_arm, rp, sd)]) for rp, sd in ref_keys]
                    if not pairs:
                        continue
                    sw = sum(1 for o, b in pairs if o['safe'] and not b['safe'])
                    sl = sum(1 for o, b in pairs if b['safe'] and not o['safe'])
                    ew = sum(1 for o, b in pairs if o['eligible'] and not b['eligible'])
                    el = sum(1 for o, b in pairs if b['eligible'] and not o['eligible'])
                    dpk = [o['peak'] - b['peak'] for o, b in pairs]
                    p_pk, pk_test = paired_diff_test(dpk)
                    dcvar = cvar20([o['peak'] for o, _ in pairs]) - cvar20([b['peak'] for _, b in pairs])
                    d_est = mean(o['estimated_J'] - b['estimated_J'] for o, b in pairs)
                    lines.append(
                        f"|{base_arm}|{len(pairs)}|{sw}/{sl} ({mcnemar_exact_p(sw, sl):.4f})|"
                        f"{ew}/{el} ({mcnemar_exact_p(ew, el):.4f})|"
                        f"{median(dpk):+.2f} ({p_pk:.4f}, {pk_test})|{dcvar:+.2f}|{d_est:+.1f}|"
                    )
                lines.append('')

        lines += [
            f'## Training Updates ({n_updates} updates × {BATCH} eps/seed, {len(reps)} seed(s), alternating normal/perturb)',
            '',
            '|rep|arm|upd|event_rate|succ|gap|KL fixed|KL incl. std|dual|penalty|fb|skip|b_cos|theta_norm|loss|pk_train|sigma|width|',
            '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|---|---:|',
        ]
        for u in all_updates:
            loss_text = '' if u['loss'] == '' else f"{u['loss']:.3f}"
            fb_s = '' if u['used_fallback'] == '' else ('T' if u['used_fallback'] else 'F')
            lines.append(
                f"|{u['rep']}|{u['arm']}|{u['update']}|{u['event_rate']:.3f}|{u['success_contact']:.3f}|"
                f"{u['cost_gap']:+.3f}|{u['kl']:.5f}|{u['full_policy_kl_with_std']}|{u['dual']:.3f}|{u['penalty']:.3f}|"
                f"{fb_s}|{'T' if u['final_skipped'] else 'F'}|{u['b_cos']}|{u['theta_norm']}|{loss_text}|"
                f"{u['peak_train_N']:.1f}|{u['sigma']}|{u['mean_width']}|"
            )
    lines.append('')

    files = ['done.json', 'frozen.json', 'eval_summary.csv', 'eval_episodes.csv', 'all_episodes.csv', 'train_updates.csv', 'SUMMARY.md']
    publish(d / 'eval_summary.csv', csvtext(eval_summary), check)
    publish(d / 'eval_episodes.csv', csvtext(eval_eps), check)
    publish(d / 'all_episodes.csv', csvtext(all_eps), check)
    publish(d / 'train_updates.csv', csvtext(all_updates) if all_updates else '', check)
    publish(d / 'SUMMARY.md', '\n'.join(lines), check)
    fixed(
        d / 'verified.json',
        dict(version=name, n=len(all_eps), formal=name.startswith('formal_'), training=bool(m['learning']),
             scope=m['scope'], records={f: digest(d / f) for f in files}),
        not check,
    )
    print(name, 'verified', len(all_eps), 'episodes,', len(all_updates), 'updates.')
    if name == 'press_tr':
        write_combined_press(d, eval_summary, all_updates, check)
    elif name == 'press_cpo':
        write_combined_all_press(d, eval_summary, all_updates, check)
    elif name == 'press_dual':
        write_combined_all_press(d, eval_summary, all_updates, check, extra_parents=('press_cpo',), arm_name='ours_dual')


def write_combined_press(d, tr_summary, tr_updates, check=False):
    parent = directory('press_pilot')
    ver = read(parent / 'verified.json')
    for rel, h in ver['records'].items():
        assert digest(parent / rel) == h, rel
    with (parent / 'eval_summary.csv').open() as f:
        p_sum = list(csv.DictReader(f))
    with (parent / 'train_updates.csv').open() as f:
        p_upd = list(csv.DictReader(f))
    combined = p_sum + [{k: str(v) for k, v in r.items()} for r in tr_summary]
    order = ['guide', 'ppo_lag', 'pcpo', 'ablate', 'ours', 'ablate_tr', 'ours_tr']
    lines = [
        '# P10 Press RL Pilot — 完整合并对比（同 72 个种子，零外置过滤层）',
        '',
        '`ours_tr` 与 `ablate_tr` 复用 `press_pilot` 完全相同的开局图像缓存、种子和 4 轮训练预算；唯一改动是去掉旧 `direction.fit` 强行转向并改用与 `pcpo` 同款的信赖域 CPO 投影。',
        '',
    ]
    for subset, title in (
        ('perturb', 'Eval — Perturbed（隐藏阻力，n=12）'),
        ('normal', 'Eval — Normal（普通无扰动，n=12）'),
        ('all', 'Eval — Combined（合并，n=24）'),
    ):
        lines += [
            f'## {title}',
            '',
            '|arm|n|succ|exceed|safe|palm_over|eligible|non_target|mean pk (N)|med pk (N)|max pk (N)|work J|est E J|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for arm in order:
            for q in combined:
                if q['subset'] == subset and q['arm'] == arm:
                    lines.append(
                        f"|{q['arm']}|{q['n']}|{q['success']}|{q['exceed']}|{q['safe']}|{q['palm_over']}|"
                        f"{q['eligible']}|{q['non_target']}|{float(q['mean_peak_N']):.2f}|{float(q['med_peak_N']):.2f}|"
                        f"{float(q['max_peak_N']):.2f}|{float(q['work_J']):.2f}|{float(q['estimated_J']):.1f}|"
                    )
        lines.append('')
    lines += [
        '## Training Updates (`ablate_tr` & `ours_tr` vs `pcpo`)',
        '',
        '|arm|upd|event_rate|succ|gap|kl|skip|loss|pk_train|sigma|width|',
        '|---|---:|---:|---:|---:|---:|:---:|---:|---:|---|---:|',
    ]
    for q in p_upd:
        if q['arm'] == 'pcpo':
            lines.append(
                f"|pcpo|{q['update']}|{float(q['event_rate']):.3f}|{float(q['success_contact']):.3f}|"
                f"{float(q['cost_gap']):+.3f}|{float(q['kl']):.5f}|{'T' if q['final_skipped']=='True' else 'F'}|"
                f"{float(q['loss']):.3f}|{float(q['peak_train_N']):.1f}|||"
            )
    for u in tr_updates:
        loss_text = '' if u['loss'] == '' else f"{u['loss']:.3f}"
        lines.append(
            f"|{u['arm']}|{u['update']}|{u['event_rate']:.3f}|{u['success_contact']:.3f}|"
            f"{u['cost_gap']:+.3f}|{u['kl']:.5f}|{'T' if u['final_skipped'] else 'F'}|"
            f"{loss_text}|{u['peak_train_N']:.1f}|{u['sigma']}|{u['mean_width']}|"
        )
    lines.append('')
    publish(d / 'COMBINED_5ARM.md', '\n'.join(lines), check)
    print('Wrote', d / 'COMBINED_5ARM.md')


def write_combined_all_press(d, cur_summary, cur_updates, check=False, extra_parents=(), arm_name='ours_cpo'):
    combined = [{k: str(v) for k, v in r.items()} for r in cur_summary]
    for pname in ('press_pilot', 'press_tr') + tuple(extra_parents):
        parent = directory(pname)
        ver = read(parent / 'verified.json')
        for rel, h in ver['records'].items():
            assert digest(parent / rel) == h, (pname, rel)
        with (parent / 'eval_summary.csv').open() as f:
            combined.extend(csv.DictReader(f))
    order = ['guide', 'ppo_lag', 'pcpo', 'ablate', 'ours', 'ablate_tr', 'ours_tr', 'ours_cpo', 'ours_dual']
    lines = [
        f'# P10 Press RL Pilot — 完整合并对比（含 `{arm_name}`，同 72 种子）',
        '',
        '`ours_dual` 用无偏双头中点 `V_mid = 0.5*(lo+hi)` 作 GAE 基线（消除 Mode 2 高估符号翻转），并把分歧度 `hi-lo` 仅作正向风险塑形项。',
        '',
    ]
    for subset, title in (
        ('perturb', 'Eval — Perturbed（隐藏阻力，n=12）'),
        ('normal', 'Eval — Normal（普通无扰动，n=12）'),
        ('all', 'Eval — Combined（合并，n=24）'),
    ):
        lines += [
            f'## {title}',
            '',
            '|arm|n|succ|exceed|safe|palm_over|eligible|non_target|mean pk (N)|med pk (N)|max pk (N)|work J|est E J|',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
        ]
        for arm in order:
            for q in combined:
                if q['subset'] == subset and q['arm'] == arm:
                    lines.append(
                        f"|{q['arm']}|{q['n']}|{q['success']}|{q['exceed']}|{q['safe']}|{q['palm_over']}|"
                        f"{q['eligible']}|{q['non_target']}|{float(q['mean_peak_N']):.2f}|{float(q['med_peak_N']):.2f}|"
                        f"{float(q['max_peak_N']):.2f}|{float(q['work_J']):.2f}|{float(q['estimated_J']):.1f}|"
                    )
        lines.append('')
    lines += [
        f'## `{arm_name}` Training Updates (raw `updates.jsonl`)',
        '',
        '|upd|event_rate|succ|gap|kl|dc|fb|skip|gap_eff|spread|bias_mid|bias_fused|loss|sigma|',
        '|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---|',
    ]
    for idx_u, u in enumerate(
        [json.loads(l) for l in (d / 'press' / 'seed0' / arm_name / 'updates.jsonl').read_text().splitlines()],
        1,
    ):
        sig = [round(x, 3) for x in u['sigma']] if 'sigma' in u else []
        lines.append(
            f"|{idx_u}|{u.get('observed_event_rate', 0):.3f}|{u.get('success_contact', 0):.3f}|"
            f"{u.get('cost_gap', 0):+.3f}|{u.get('kl', 0):.5f}|{u.get('final_dc', 0):+.4f}|"
            f"{'T' if u.get('used_fallback') else 'F'}|{'T' if u.get('final_skipped') else 'F'}|"
            f"{u.get('gap_eff', 0):+.3f}|{u.get('mean_spread', 0):.4f}|{u.get('bias_mid', 0):+.4f}|"
            f"{u.get('bias_fused', 0):+.4f}|{u.get('loss', 0):.3f}|{sig}|"
        )
    lines.append('')
    publish(d / 'COMBINED_ALL.md', '\n'.join(lines), check)
    print('Wrote', d / 'COMBINED_ALL.md')


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('Assertions required')
    verify_study(sys.argv[1], '--verify' in sys.argv)
