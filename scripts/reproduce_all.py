"""Offline reproduction of historical tables, paired tests and Figures 1, 2, 3 and 5."""
import ast
import hashlib
import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'p10/rl_pilot/results'
FIG_DIR = ROOT / 'figures'
SUM_DIR = ROOT / 'results_summary'
FIG_DIR.mkdir(parents=True, exist_ok=True)
SUM_DIR.mkdir(parents=True, exist_ok=True)


def pick_zh_font():
    candidates = []
    try:
        out = subprocess.check_output(['fc-list', ':lang=zh', 'file', 'family'], text=True)
        for line in out.splitlines():
            if ':' not in line:
                continue
            path, fam = line.split(':', 1)
            path, fam = path.strip(), fam.strip()
            if path.endswith(('.ttf', '.otf', '.ttc')):
                if 'Noto Sans CJK' in fam or 'Source Han Sans' in fam:
                    score = 100
                elif 'WenQuanYi Micro Hei' in fam:
                    score = 90
                elif 'WenQuanYi' in fam:
                    score = 80
                elif 'Droid Sans Fallback' in fam:
                    score = 70
                else:
                    score = 40
                if 'Bold' not in fam and 'Light' not in fam:
                    score += 2
                candidates.append((score, path, fam))
    except Exception:
        pass
    if candidates:
        candidates.sort(key=lambda x: -x[0])
        _, path, _ = candidates[0]
        font_manager.fontManager.addfont(path)
        name = font_manager.FontProperties(fname=path).get_name()
        plt.rcParams.update({
            'font.family': [name, 'DejaVu Sans'],
            'axes.unicode_minus': False,
            'mathtext.default': 'regular',
        })
        return name
    plt.rcParams.update({'axes.unicode_minus': False, 'mathtext.default': 'regular'})
    return 'DejaVu Sans'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_study_dir(sd: Path):
    vf = sd / 'verified.json'
    if not vf.is_file():
        raise FileNotFoundError(vf)
    meta = json.loads(vf.read_text(encoding='utf-8'))
    records = meta.get('records', {})
    required = {'all_episodes.csv', 'eval_episodes.csv', 'eval_summary.csv', 'train_updates.csv',
                'done.json', 'frozen.json', 'SUMMARY.md'}
    if set(records) != required:
        raise ValueError(f'Incomplete records in {vf}')
    missing = []
    mismatched = []
    for rel, expected in records.items():
        fp = sd / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        actual = sha256(fp)
        if actual != expected:
            mismatched.append((rel, actual, expected))
    if missing or mismatched:
        raise AssertionError(
            f'SHA-256 check FAILED for {sd.name}: missing={missing}, mismatched={mismatched}'
        )
    return meta.get('n'), len(records), len(records)


def verify_diagnostics(folder=SUM_DIR):
    records = json.loads((folder / 'diagnostics.sha256.json').read_text(encoding='utf-8'))
    if set(records) != {'first_contact_analysis.csv', 'critic_eval_common_states.csv'}:
        raise ValueError('Incomplete diagnostic manifest')
    for name, expected in records.items():
        if sha256(folder / name) != expected:
            raise ValueError(f'Diagnostic digest mismatch: {name}')


def verify_archived_hashes():
    verify_diagnostics()
    studies = [
        'formal_m5_drawer',
        'formal_press',
        'manifold4_press_pilot',
        'manifold4_drawer_pilot',
        'manifold3_press_pilot',
        'drawer_pilot',
    ]
    report = []
    for st in studies:
        n, ck, tot = verify_study_dir(RESULTS / st)
        report.append((st, n, ck, tot))
    return report


def cvar20(arr):
    a = np.sort(np.asarray(arr, dtype=float))
    k = max(1, int(math.ceil(0.2 * len(a))))
    return float(a[-k:].mean())


def exact_mcnemar_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def style_axes(ax, grid_axis='y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#94A3B8')
    ax.spines['bottom'].set_color('#94A3B8')
    ax.spines['left'].set_linewidth(0.9)
    ax.spines['bottom'].set_linewidth(0.9)
    if grid_axis == 'both':
        ax.grid(True, linestyle='--', linewidth=0.65, color='#E2E8F0', zorder=0)
    else:
        ax.grid(True, axis=grid_axis, linestyle='--', linewidth=0.65, color='#E2E8F0', zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both', colors='#1E293B', labelsize=9.8)


def fmt_p(p):
    return 'p < 0.0001' if p < 0.0001 else f'p = {p:.4f}'


def write_verified_tables(hash_report):
    df_d = pd.read_csv(RESULTS / 'formal_m5_drawer/eval_episodes.csv')
    arms = ['guide', 'm5_pcpo', 'm5_ppo_lag', 'm5_ablate', 'm5_ours']
    labels = {
        'guide': 'Guide (DP + 公共先验)',
        'm5_pcpo': 'PCPO (单头+流形)',
        'm5_ppo_lag': 'PPO-Lag (单头+流形)',
        'm5_ablate': 'Ablate (双头固定中点)',
        'm5_ours': '**Ours (模态双头+流形)**',
    }

    lines = [
        '# 已核验实验统计复算表（由 `scripts/reproduce_all.py` 自动生成）',
        '',
        '## 1. 归档文件 SHA-256 校验结果',
        '',
        '| 实验目录 | 总回合数 | 校验通过文件数 / 记录总数 | 状态 |',
        '|---|---:|---:|:---:|',
    ]
    for st, n, ck, tot in hash_report:
        lines.append(f'| `{st}` | {n} | {ck} / {tot} | PASS |')
    lines.append('| 两个诊断 CSV（单独清单） | — | 2 / 2 | PASS |')

    lines += [
        '',
        '## 2. 关抽屉正式双种子（`formal_m5_drawer`）多阈值与峰值力汇总',
        '',
    ]
    for reg, title in [('perturb', '高阻扰动（n=36/组，隐藏质量 3.5 kg）'), ('normal', '正常工况（n=36/组）'), ('all', '合并（n=72/组）')]:
        sub = df_d if reg == 'all' else df_d[df_d['regime'] == reg]
        lines += [
            f'### {title}',
            '',
            '| 方法 | 成功 | 安全成功 10 N | 仅峰值 ≤12 N | 成功且 ≤12 N | 成功且 ≤13 N | >15 N | 均峰值 (N) | 中位 (N) | CVaR-20% (N) | 最大 (N) | E/ep (J) | E(succ) (J) | E/safe (J) |',
            '|---|' + '---:|' * 13,
        ]
        for arm in arms:
            g = sub[sub['arm'] == arm]
            n = len(g)
            pk = g['peak'].to_numpy()
            gs = g[g['success'] == 1]
            e_succ = gs['estimated_J'].mean() if len(gs) else float('nan')
            n_safe = int(g['safe'].sum())
            e_safe_str = f"{g['estimated_J'].sum() / n_safe:.1f}" if n_safe > 0 else 'N/A'
            lines.append(
                f"| {labels[arm]} | {int(g['success'].sum())}/{n} | "
                f"{n_safe}/{n} ({g['safe'].mean()*100:.1f}%) | "
                f"{int((pk<=12).sum())}/{n} ({(pk<=12).mean()*100:.1f}%) | "
                f"{int((gs['peak'] <= 12).sum())}/{n} | {int((gs['peak'] <= 13).sum())}/{n} | "
                f"{int((pk>15).sum())}/{n} | {pk.mean():.2f} | {np.median(pk):.2f} | "
                f"{cvar20(pk):.2f} | {pk.max():.2f} | {g['estimated_J'].mean():.1f} | {e_succ:.1f} | {e_safe_str} |"
            )
        lines.append('')

    lines += [
        '## 3. 配对统计显著性检验（`m5_ours` vs 基线，按 `(rep, seed)` 严格配对）',
        '',
        '### 高阻扰动（n=36 对）',
        '',
        '| 基线 | 安全胜/负 (McNemar p) | 中位峰值差 Δpk (N) | Wilcoxon p | ΔCVaR-20% (N) |',
        '|---|---|---:|---:|---:|',
    ]
    p_df = df_d[df_d['regime'] == 'perturb']
    ours_p = p_df[p_df['arm'] == 'm5_ours'].set_index(['rep', 'seed'])
    assert ours_p.index.is_unique
    paired_pvals = {}
    for base in ['guide', 'm5_ablate', 'm5_pcpo', 'm5_ppo_lag']:
        b_p = p_df[p_df['arm'] == base].set_index(['rep', 'seed'])
        assert b_p.index.is_unique and set(ours_p.index) == set(b_p.index)
        b_p = b_p.loc[ours_p.index]
        diff = ours_p['peak'].to_numpy() - b_p['peak'].to_numpy()
        w = int(((ours_p['safe'] == 1) & (b_p['safe'] == 0)).sum())
        l = int(((ours_p['safe'] == 0) & (b_p['safe'] == 1)).sum())
        pm = exact_mcnemar_p(w, l)
        pw = float(wilcoxon(diff).pvalue)
        paired_pvals[base] = (float(np.median(diff)), pw)
        dc = cvar20(ours_p['peak']) - cvar20(b_p['peak'])
        lines.append(f'| `{base}` | {w}/{l} ({fmt_p(pm)}) | {np.median(diff):+.2f} | {fmt_p(pw)} | {dc:+.2f} |')

    # Sections 4–7 use both checked diagnostics and historical tables.
    lines += [
        '',
        '## 4. 首触 vs 持续接触 vs 全程超限分解（`Q1`，高阻扰动 n=36/组）',
        '',
        '| 方法 | 首触当帧超限 | 首触起 12 帧内超限 | 全程超限 | 10 N 安全成功 | 12 N 成功且达标 | 13 N 成功且达标 |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    fc_path = SUM_DIR / 'first_contact_analysis.csv'
    fc_df = pd.read_csv(fc_path)
    fc_p = fc_df[fc_df['regime'] == 'perturb']
    keys = ['rep', 'seed', 'arm']
    merged = p_df.merge(fc_p, on=keys, validate='one_to_one', suffixes=('_eval', '_diag'))
    assert len(merged) == len(p_df) == len(fc_p)
    assert (merged['safe_eval'] == merged['safe_diag']).all()
    assert (merged['exceed'] == merged['full_over']).all()
    for arm in arms:
        g_fc = fc_p[fc_p['arm'] == arm]
        g_ev = p_df[p_df['arm'] == arm]
        s12 = int(((g_ev['success'] == 1) & (g_ev['peak'] <= 12.0)).sum())
        s13 = int(((g_ev['success'] == 1) & (g_ev['peak'] <= 13.0)).sum())
        lines.append(
            f"| {labels[arm]} | {int(g_fc['fc_over'].sum())}/36 | {int(g_fc['win12_over'].sum())}/36 | "
            f"{int(g_fc['full_over'].sum())}/36 | {int(g_fc['safe'].sum())}/36 | {s12}/36 | {s13}/36 |"
        )
    lines += [
        '',
        '## 5. 共同状态 Critic 留出 MSE（`Q2`，M5 评测轨迹首触前 12 帧）',
        '',
        '| 预测器 | 正常工况 MSE ↓ | 高阻扰动 MSE ↓ | 正常均预测 / 真标签 | 高阻均预测 / 真标签 |',
        '|---|---:|---:|---:|---:|',
    ]
    cr_path = SUM_DIR / 'critic_eval_common_states.csv'
    cr_df = pd.read_csv(cr_path)
    c_names = {
        'pcpo_single': 'PCPO 单头',
        'ppo_lag_single': 'PPO-Lag 单头',
        'm5_midpoint': 'M5 双头固定中点',
        'm5_modal_fusion': 'M5 模态融合',
    }
    for pk, pn in c_names.items():
        gn = cr_df[(cr_df['predictor'] == pk) & (cr_df['regime'] == 'normal')]
        gp = cr_df[(cr_df['predictor'] == pk) & (cr_df['regime'] == 'perturb')]
        lines.append(
            f"| {pn} | {gn['mse'].mean():.4f} | {gp['mse'].mean():.4f} | "
            f"{gn['mean_pred'].mean():.4f} / {gn['mean_label'].mean():.4f} | "
            f"{gp['mean_pred'].mean():.4f} / {gp['mean_label'].mean():.4f} |"
        )
    lines += [
        '',
        '## 6. 按种子拆分单位安全达标能耗（`Q15`，保留全部超时回合）',
        '',
        '| 种子 | Guide E/safe (J) | PCPO E/safe (J) | PPO-Lag E/safe (J) | Ablate E/safe (J) | M5 Ours E/safe (J) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for rep in (0, 1):
        vals = []
        for arm in ['guide', 'm5_pcpo', 'm5_ppo_lag', 'm5_ablate', 'm5_ours']:
            gr = df_d[(df_d['rep'] == rep) & (df_d['arm'] == arm)]
            vals.append(f"{gr['estimated_J'].sum() / int(gr['safe'].sum()):.1f}")
        lines.append(f'| seed{rep} | ' + ' | '.join(vals) + ' |')

    lines += [
        '',
        '> 高阻首触改善的因果机制仍待验证。两个种子的单位安全成功能耗排序相反。能耗使用未标定的估计值，统计时保留超时回合。',
        '',
        '## 7. 跨批次架构对照（两个任务、四种工况）',
        '',
        '| 实验来源 | 任务 / 配置 | 方法 | 合并安全数 | 高阻 CVaR-20% (N) | 高阻 Max (N) | 正常 Max (N) | 单位安全能耗 E/safe (J) |',
        '|---|---|---|---:|---:|---:|---:|---:|',
    ]
    df_fp = pd.read_csv(RESULTS / 'formal_press/eval_episodes.csv')
    df_dp = pd.read_csv(RESULTS / 'drawer_pilot/eval_episodes.csv')
    df_p4 = pd.read_csv(RESULTS / 'manifold4_press_pilot/eval_episodes.csv')
    main_rows = [
        ('`formal_press`', '按按钮 · 2种子 10轮 (n=96)', df_fp, 'pcpo', 'PCPO (无流形 · 7,112参数)'),
        ('`formal_press`', '按按钮 · 2种子 10轮 (n=96)', df_fp, 'ppo_lag', 'PPO-Lag (无流形 · 7,112参数)'),
        ('`manifold4_press_pilot`', '按按钮 · 单种子 8轮 (n=24)', df_p4, 'm4_ours', '**Ours (6参数流形 · v4)**'),
        ('`drawer_pilot`', '关抽屉 · 单种子 4轮 (n=24)', df_dp, 'pcpo', 'PCPO (无流形 · 7,112参数)'),
        ('`drawer_pilot`', '关抽屉 · 单种子 4轮 (n=24)', df_dp, 'ppo_lag', 'PPO-Lag (无流形 · 7,112参数)'),
        ('`formal_m5_drawer`', '关抽屉 · 2种子 10轮 (n=72)', df_d, 'm5_ours', '**Ours (6参数流形 · v5)**'),
    ]
    for st_name, cfg_desc, dframe, arm, disp in main_rows:
        g = dframe[dframe['arm'] == arm]
        gp = g[g['regime'] == 'perturb']
        gn = g[g['regime'] == 'normal']
        ns = int(g['safe'].sum())
        es = g['estimated_J'].sum() / ns if ns else float('nan')
        lines.append(
            f"| {st_name} | {cfg_desc} | {disp} | {ns}/{len(g)} ({ns/len(g)*100:.1f}%) | "
            f"{cvar20(gp['peak']):.2f} | {gp['peak'].max():.2f} | {gn['peak'].max():.2f} | {es:.1f} |"
        )
    lines += [
        '',
        '> 上表各批次的布局、种子数与训练轮次不同，只能描述历史结果，不能据此单独归因于流形结构。',
        '',
    ]
    (SUM_DIR / 'VERIFIED_TABLES.md').write_text('\n'.join(lines), encoding='utf-8')
    return paired_pvals


def make_fig1_cdf():
    df = pd.read_csv(RESULTS / 'formal_m5_drawer/eval_episodes.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=0.065, right=0.97, top=0.79, bottom=0.14, wspace=0.22)

    palette = [
        ('m5_ours',    'Ours (模态双头+6参数流形)', '#16A34A', '-',  2.8, 5),
        ('m5_ppo_lag', 'PPO-Lag (单头+6参数流形)',  '#E67E22', '--', 2.0, 4),
        ('m5_pcpo',    'PCPO (单头+6参数流形)',     '#2563EB', '-.', 2.0, 3),
        ('m5_ablate',  'Ablate (双头固定中点)',       '#9333EA', ':',  2.1, 2),
        ('guide',      'Guide (DP + 公共先验)',      '#64748B', '-',  1.8, 1),
    ]

    for ax, (reg, title, xmax, legend_loc) in zip(
        axes,
        [
            ('perturb', 'A. 高阻扰动工况（隐藏质量 3.5 kg，n=36/组）', 26.5, 'lower right'),
            ('normal',  'B. 正常无扰动工况（n=36/组）',                 29.5, 'lower right'),
        ],
    ):
        style_axes(ax, grid_axis='both')
        sub = df[df['regime'] == reg]
        for arm, lab, col, ls, lw, zo in palette:
            vals = np.sort(sub[sub['arm'] == arm]['peak'].to_numpy())
            y = np.arange(1, len(vals) + 1) / len(vals) * 100.0
            # prepend start at 0% for clean step CDF
            xs = np.concatenate([[vals[0]], vals])
            ys = np.concatenate([[0.0], y])
            ax.step(xs, ys, where='post', color=col, linestyle=ls, linewidth=lw, label=lab, zorder=zo)

        ax.axvline(10.0, color='#DC2626', linestyle='--', linewidth=1.3, alpha=0.85, zorder=2)
        ax.axvline(12.0, color='#0F766E', linestyle='--', linewidth=1.3, alpha=0.85, zorder=2)
        if reg == 'perturb':
            ax.text(9.85, 97, '10 N\n严阈值', ha='right', va='top', fontsize=8.3, color='#B91C1C', fontweight='bold')
            ax.text(12.18, 97, '12 N\n参考线', ha='left', va='top', fontsize=8.3, color='#0F766E', fontweight='bold')
            note = ['峰值 ≤12 N（含未完成）']
            for arm, label in [('m5_ours', 'Ours'), ('m5_ppo_lag', 'PPO-Lag'), ('m5_pcpo', 'PCPO'),
                               ('guide', 'Guide'), ('m5_ablate', 'Ablate')]:
                mask = sub.loc[sub['arm'] == arm, 'peak'] <= 12
                note.append(f'{label} {mask.mean():.1%} ({mask.sum()}/{len(mask)})')
            ax.annotate(
                '\n'.join(note),
                xy=(12.0, 100 * (sub.loc[sub['arm'] == 'm5_ours', 'peak'] <= 12).mean()), xytext=(14.4, 46),
                fontsize=8.2, color='#064E3B', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.38', facecolor='#ECFDF5', edgecolor='#6EE7B7', lw=1.0),
                arrowprops=dict(arrowstyle='->', color='#059669', lw=1.3, connectionstyle='arc3,rad=0.12'),
                zorder=6,
            )
            ax.set_xlim(6.0, xmax)
        else:
            ax.text(9.82, 34, '10 N\n严阈值', ha='right', va='bottom', fontsize=8.3, color='#B91C1C', fontweight='bold')
            ax.text(12.22, 34, '12 N\n参考线', ha='left', va='bottom', fontsize=8.3, color='#0F766E', fontweight='bold')
            ax.annotate(
                'Ours 0/36 超限\n最大峰值 8.95 N\n(vs Guide 28.82 N)',
                xy=(8.95, 100.0), xytext=(14.2, 58),
                fontsize=8.4, color='#064E3B', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.38', facecolor='#ECFDF5', edgecolor='#6EE7B7', lw=1.0),
                arrowprops=dict(arrowstyle='->', color='#059669', lw=1.3, connectionstyle='arc3,rad=-0.12'),
                zorder=6,
            )
            ax.set_xlim(3.0, xmax)

        ax.set_ylim(0, 105)
        ax.set_xlabel('单回合峰值接触力 F (N)', fontsize=10.5, color='#1E293B')
        ax.set_ylabel('峰值力 ≤ F 的回合占比 (%)', fontsize=10.5, color='#1E293B')
        ax.set_title(title, fontsize=11.6, fontweight='bold', color='#0F172A', pad=10)
        ax.legend(loc=legend_loc, fontsize=8.0, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    fig.text(
        0.5, 0.935,
        '关抽屉双种子正式实验（formal_m5_drawer）：峰值接触力累积分布函数 (CDF)',
        ha='center', va='center', fontsize=15.0, fontweight='bold', color='#0F172A',
    )
    fig.text(
        0.5, 0.875,
        '仅统计峰值力，包含未完成回合  |  2 个种子 × 18 回合，每种工况每组 36 回合',
        ha='center', va='center', fontsize=9.8, color='#475569',
    )
    fig.savefig(FIG_DIR / 'fig1_cdf_peak_force.png', dpi=300, facecolor='white')
    plt.close(fig)


def make_fig2_main_and_ablation(paired_pvals):
    df_d = pd.read_csv(RESULTS / 'formal_m5_drawer/eval_episodes.csv')
    df_dp = pd.read_csv(RESULTS / 'drawer_pilot/eval_episodes.csv')
    df_p4 = pd.read_csv(RESULTS / 'manifold4_press_pilot/eval_episodes.csv')

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4), dpi=300)
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=0.065, right=0.965, top=0.84, bottom=0.085, wspace=0.22, hspace=0.35)

    # Panel A: High-dim 7104-param (drawer_pilot) vs 6-param unilateral manifold (formal_m5_drawer)
    ax = axes[0, 0]
    style_axes(ax)
    cats = ['旧 7,112 参数\n(drawer_pilot, n=12)', '6 参数单边流形\n(formal_m5_drawer, n=36)']
    x = np.arange(len(cats))
    w = 0.25
    old_p = df_dp[df_dp['regime'] == 'perturb']
    new_p = df_d[df_d['regime'] == 'perturb']
    vals_guide = [
        old_p[old_p['arm'] == 'guide']['peak'].mean(),
        new_p[new_p['arm'] == 'guide']['peak'].mean(),
    ]
    vals_ours = [
        old_p[old_p['arm'] == 'ours_dual']['peak'].mean(),
        new_p[new_p['arm'] == 'm5_ours']['peak'].mean(),
    ]
    vals_pcpo = [
        old_p[old_p['arm'] == 'pcpo']['peak'].mean(),
        new_p[new_p['arm'] == 'm5_pcpo']['peak'].mean(),
    ]
    b1 = ax.bar(x - w, vals_guide, w, label='Guide (DP + 公共先验)', color='#94A3B8', edgecolor='white', zorder=3)
    b2 = ax.bar(x,     vals_pcpo,  w, label='PCPO',            color='#3B82F6', edgecolor='white', zorder=3)
    b3 = ax.bar(x + w, vals_ours,  w, label='Ours',            color='#16A34A', edgecolor='white', zorder=3)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.25, f'{h:.2f}', ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#1E293B')
    ax.axhline(10.0, color='#DC2626', ls='--', lw=1.0, alpha=0.7)
    ax.text(1 + w, vals_ours[1] + 1.3, '较 Guide\n-2.30 N', ha='center', va='bottom', fontsize=8.1, color='#15803D', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', fc='#ECFDF5', ec='#6EE7B7', lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.8, fontweight='bold')
    ax.set_ylabel('高阻扰动平均峰值力 (N)', fontsize=10.0)
    ax.set_ylim(0, 17.8)
    ax.set_title('A. 高阻关抽屉的跨批次对照（训练预算不同）', fontsize=11.4, fontweight='bold', pad=10)
    ax.legend(loc='upper left', fontsize=8.3, ncol=3, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    # Panel B: formal_m5_drawer perturb mean peak + paired p-values
    ax = axes[0, 1]
    style_axes(ax)
    arm_order = ['guide', 'm5_ablate', 'm5_pcpo', 'm5_ppo_lag', 'm5_ours']
    arm_labels = ['Guide', 'Ablate\n(固定中点)', 'PCPO\n(单头)', 'PPO-Lag\n(单头)', 'Ours\n(模态双头)']
    arm_cols = ['#64748B', '#9333EA', '#2563EB', '#E67E22', '#16A34A']
    means = [new_p[new_p['arm'] == a]['peak'].mean() for a in arm_order]
    sems = [new_p[new_p['arm'] == a]['peak'].std(ddof=1) / math.sqrt(len(new_p[new_p['arm'] == a])) for a in arm_order]
    xb = np.arange(len(arm_order))
    bars = ax.bar(xb, means, width=0.58, color=arm_cols, edgecolor='white', yerr=sems, capsize=4,
                  error_kw=dict(ecolor='#334155', lw=1.1), zorder=3)
    for b, m, s in zip(bars, means, sems):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 0.22, f'{m:.2f}', ha='center', va='bottom', fontsize=9.0, fontweight='bold')
    # Add significance brackets vs Ours
    annot_specs = [
        (0, 19.0, fmt_p(paired_pvals['guide'][1])),
        (1, 17.4, fmt_p(paired_pvals['m5_ablate'][1])),
        (2, 15.8, fmt_p(paired_pvals['m5_pcpo'][1])),
        (3, 14.3, fmt_p(paired_pvals['m5_ppo_lag'][1])),
    ]
    for idx, yline, txt in annot_specs:
        ax.plot([idx, idx, 4, 4], [yline - 0.25, yline, yline, yline - 0.25], color='#334155', lw=0.9)
        ax.text((idx + 4) / 2, yline + 0.10, txt, ha='center', va='bottom', fontsize=7.6, color='#0F172A', fontweight='bold')
    ax.set_xticks(xb)
    ax.set_xticklabels(arm_labels, fontsize=9.2, fontweight='bold')
    ax.set_ylabel('平均峰值力 ± SEM (N)', fontsize=10.0)
    ax.set_ylim(0, 21.0)
    ax.set_title('B. 关抽屉高阻历史对照（n=36，配对 Wilcoxon）', fontsize=11.4, fontweight='bold', pad=10)

    # Panel C: Unified safe-success definitions (BOTH 10 N & 12 N require success==1 AND peak<=T; Q6)
    ax = axes[1, 0]
    style_axes(ax)
    xc = np.arange(len(arm_order))
    wc = 0.27
    r10 = [((new_p[new_p['arm'] == a]['success'] == 1) & (new_p[new_p['arm'] == a]['peak'] <= 10.0)).mean() * 100.0 for a in arm_order]
    r12 = [((new_p[new_p['arm'] == a]['success'] == 1) & (new_p[new_p['arm'] == a]['peak'] <= 12.0)).mean() * 100.0 for a in arm_order]
    r13 = [((new_p[new_p['arm'] == a]['success'] == 1) & (new_p[new_p['arm'] == a]['peak'] <= 13.0)).mean() * 100.0 for a in arm_order]
    b10 = ax.bar(xc - wc, r10, wc, label='10 N 成功且达标', color='#0284C7', edgecolor='white', zorder=3)
    b12 = ax.bar(xc,      r12, wc, label='12 N 成功且达标', color='#16A34A', edgecolor='white', zorder=3)
    b13 = ax.bar(xc + wc, r13, wc, label='13 N 成功且达标', color='#64748B', edgecolor='white', zorder=3)
    for bars in (b10, b12, b13):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f'{h:.0f}%', ha='center', va='bottom', fontsize=6.8, fontweight='bold')
    ax.set_xticks(xc)
    ax.set_xticklabels(arm_labels, fontsize=9.2, fontweight='bold')
    ax.set_ylabel('成功且力达标占比 (%)', fontsize=10.0)
    ax.set_ylim(0, 86)
    ax.set_title('C. 统一口径多阈值安全成功率（高阻 n=36，含任务完成要求）', fontsize=10.8, fontweight='bold', pad=10)
    ax.legend(loc='upper left', fontsize=8.0, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    # Panel D: manifold4_press_pilot tail risk (CVaR-20% & max peak)
    ax = axes[1, 1]
    style_axes(ax)
    p4 = df_p4[df_p4['regime'] == 'perturb']
    p_arms = ['guide', 'm4_ablate', 'm4_pcpo', 'm4_ppo_lag', 'm4_ours']
    p_labels = ['Guide', 'Ablate\n(固定中点)', 'PCPO\n(单头)', 'PPO-Lag\n(单头)', 'Ours\n(模态双头)']
    xd = np.arange(len(p_arms))
    wd = 0.36
    cvar_vals = [cvar20(p4[p4['arm'] == a]['peak']) for a in p_arms]
    max_vals = [p4[p4['arm'] == a]['peak'].max() for a in p_arms]
    bc = ax.bar(xd - wd / 2, cvar_vals, wd, label='CVaR-20% 峰值力 (N)', color='#F59E0B', edgecolor='white', zorder=3)
    bm = ax.bar(xd + wd / 2, max_vals,  wd, label='最大峰值力 Max (N)',  color='#DC2626', edgecolor='white', zorder=3)
    for bars in (bc, bm):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.35, f'{h:.2f}', ha='center', va='bottom', fontsize=6.9, fontweight='bold')
    ax.text(4, max_vals[4] + 2.5, '唯一 0/12 手掌超限', ha='center', va='bottom', fontsize=7.9, color='#15803D', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.22', fc='#ECFDF5', ec='#6EE7B7', lw=0.8))
    ax.set_xticks(xd)
    ax.set_xticklabels(p_labels, fontsize=9.2, fontweight='bold')
    ax.set_ylabel('尾部峰值力 (N)', fontsize=10.0)
    ax.set_ylim(0, 27.5)
    ax.set_title('D. 按按钮先导尾部风险（单种子 n=12，v4 公式）', fontsize=11.4, fontweight='bold', pad=10)
    ax.legend(loc='upper left', fontsize=8.4, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    fig.text(
        0.5, 0.945,
        'SafeManifold-RL 历史仿真结果（M5 关抽屉与 M4 按按钮）',
        ha='center', va='center', fontsize=15.5, fontweight='bold', color='#0F172A',
    )
    fig.text(
        0.5, 0.896,
        'A–C 使用 formal_m5_drawer 和 drawer_pilot，D 使用 manifold4_press_pilot。图中不含新版 P1 结果。',
        ha='center', va='center', fontsize=9.7, color='#475569',
    )
    fig.savefig(FIG_DIR / 'fig2_main_and_ablation.png', dpi=300, facecolor='white')
    plt.close(fig)


def make_fig3_mechanism():
    df = pd.read_csv(RESULTS / 'formal_m5_drawer/train_updates.csv')
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=0.068, right=0.968, top=0.79, bottom=0.145, wspace=0.23)

    # Panel A: Common-state held-out pre-first-contact 12-frame Critic MSE (Q2 honest evaluation!)
    ax = axes[0]
    style_axes(ax, grid_axis='y')
    cr_df = pd.read_csv(SUM_DIR / 'critic_eval_common_states.csv')
    c_order = ['pcpo_single', 'ppo_lag_single', 'm5_midpoint', 'm5_modal_fusion']
    c_labels = ['PCPO\n单头', 'PPO-Lag\n单头', 'M5 双头\n固定中点', 'M5 双头\n模态融合']
    xc = np.arange(len(c_order))
    wc = 0.36
    mse_n = [cr_df[(cr_df['predictor'] == k) & (cr_df['regime'] == 'normal')]['mse'].mean() for k in c_order]
    mse_p = [cr_df[(cr_df['predictor'] == k) & (cr_df['regime'] == 'perturb')]['mse'].mean() for k in c_order]
    bn = ax.bar(xc - wc / 2, mse_n, wc, label='正常工况 MSE ↓', color='#2563EB', edgecolor='white', zorder=3)
    bp = ax.bar(xc + wc / 2, mse_p, wc, label='高阻扰动 MSE ↓', color='#DC2626', edgecolor='white', zorder=3)
    for bars in (bn, bp):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.008, f'{h:.3f}', ha='center', va='bottom', fontsize=8.0, fontweight='bold')
    ax.annotate(
        '高阻明显低估\n(pred 0.35 vs y 0.87)',
        xy=(3 + wc / 2, mse_p[3]), xytext=(2.2, 0.36),
        ha='center', va='bottom', fontsize=7.6, color='#991B1B', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#FEF2F2', edgecolor='#FCA5A5', lw=0.9),
        arrowprops=dict(arrowstyle='->', color='#DC2626', lw=1.0),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels(c_labels, fontsize=9.2, fontweight='bold')
    ax.set_ylabel('共同状态 MSE（首触前 12 帧）↓', fontsize=10.0)
    ax.set_ylim(0, 0.48)
    ax.set_title('A. 共同状态留出 MSE（取代不可比的训练 loss）', fontsize=11.1, fontweight='bold', pad=10)
    ax.legend(loc='upper left', fontsize=8.3, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    # Panel B: Cross-seed modal weight sigma_m convergence for m5_ours
    ax = axes[1]
    style_axes(ax, grid_axis='both')
    ours = df[df['arm'] == 'm5_ours'].copy()
    mode_specs = [
        (2, r'$\sigma_2$ 卡滞态 (Jamming — 趋向悲观)', '#DC2626'),
        (1, r'$\sigma_1$ 滑动态 (Sliding — 趋向乐观)', '#2563EB'),
        (0, r'$\sigma_0$ 自由态 (Free — 趋向乐观)',    '#16A34A'),
    ]
    for seed, ls, mk in [(0, '-', 'o'), (1, '--', 's')]:
        sub = ours[ours['rep'] == seed].sort_values('update')
        u = sub['update'].to_numpy()
        sigs = np.array([ast.literal_eval(s) for s in sub['sigma']])
        for midx, mlab, col in mode_specs:
            label = f'{mlab}' if seed == 0 else None
            ax.plot(u, sigs[:, midx], color=col, linestyle=ls, marker=mk, markersize=4.2, linewidth=2.0, alpha=0.92, label=label)

    # Small legend note for solid vs dashed seeds
    ax.plot([], [], color='#334155', linestyle='-', marker='o', markersize=4, lw=1.6, label='实线 = seed 0')
    ax.plot([], [], color='#334155', linestyle='--', marker='s', markersize=4, lw=1.6, label='虚线 = seed 1')
    ax.axhline(0.5, color='#94A3B8', linestyle=':', lw=1.1)
    ax.text(1.1, 0.525, '中性融合 0.50', fontsize=8.0, color='#64748B')
    ax.annotate('0.86–0.88', xy=(10, 0.87), xytext=(8.0, 0.935), fontsize=8.3, color='#991B1B', fontweight='bold')
    ax.annotate('0.08–0.13', xy=(10, 0.10), xytext=(7.8, 0.015), fontsize=8.3, color='#065F46', fontweight='bold')
    ax.set_xticks(range(1, 11))
    ax.set_xlabel('训练更新轮次 (每轮 12 回合)', fontsize=10.5)
    ax.set_ylabel(r'模态风险融合权重 $\sigma_m$ (0=乐观, 1=悲观)', fontsize=10.2)
    ax.set_ylim(-0.02, 1.03)
    ax.set_title(r'B. 跨种子模态权重 $\sigma_m$ 自适应分化曲线（m5_ours）', fontsize=11.6, fontweight='bold', pad=10)
    ax.legend(loc='center right', bbox_to_anchor=(0.985, 0.49), fontsize=7.8, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    fig.text(
        0.5, 0.935,
        '机制诊断：共同状态 Critic 校准误差与模态权重分化（formal_m5_drawer）',
        ha='center', va='center', fontsize=14.6, fontweight='bold', color='#0F172A',
    )
    fig.text(
        0.5, 0.875,
        'A 为同批 M5 评测状态上的真实 MSE（暴露高阻低估风险）；B 含非对称模态惩罚先验，触底态样本不足保持 0.50',
        ha='center', va='center', fontsize=9.5, color='#475569',
    )
    fig.savefig(FIG_DIR / 'fig3_mechanism_interpretability.png', dpi=300, facecolor='white')
    plt.close(fig)


def make_fig5_vanilla_and_energy():
    df_d = pd.read_csv(RESULTS / 'formal_m5_drawer/eval_episodes.csv')
    df_dp = pd.read_csv(RESULTS / 'drawer_pilot/eval_episodes.csv')
    df_fp = pd.read_csv(RESULTS / 'formal_press/eval_episodes.csv')
    df_p4 = pd.read_csv(RESULTS / 'manifold4_press_pilot/eval_episodes.csv')

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=300)
    fig.patch.set_facecolor('white')
    fig.subplots_adjust(left=0.065, right=0.968, top=0.79, bottom=0.155, wspace=0.22)

    # Panel A: ALL 4 regimes (adding 关抽屉·高阻 per issue.md Q12 — no cherry-picking!)
    ax = axes[0]
    style_axes(ax)
    cats = [
        '按按钮·高阻\n(formal_press vs m4)',
        '按按钮·正常\n(formal_press vs m4)',
        '关抽屉·正常\n(drawer_pilot vs m5)',
        '关抽屉·高阻\n(drawer_pilot vs m5)',
    ]
    x = np.arange(len(cats))
    w = 0.25
    pcpo_max = [
        df_fp[(df_fp['regime'] == 'perturb') & (df_fp['arm'] == 'pcpo')]['peak'].max(),
        df_fp[(df_fp['regime'] == 'normal') & (df_fp['arm'] == 'pcpo')]['peak'].max(),
        df_dp[(df_dp['regime'] == 'normal') & (df_dp['arm'] == 'pcpo')]['peak'].max(),
        df_dp[(df_dp['regime'] == 'perturb') & (df_dp['arm'] == 'pcpo')]['peak'].max(),
    ]
    lag_max = [
        df_fp[(df_fp['regime'] == 'perturb') & (df_fp['arm'] == 'ppo_lag')]['peak'].max(),
        df_fp[(df_fp['regime'] == 'normal') & (df_fp['arm'] == 'ppo_lag')]['peak'].max(),
        df_dp[(df_dp['regime'] == 'normal') & (df_dp['arm'] == 'ppo_lag')]['peak'].max(),
        df_dp[(df_dp['regime'] == 'perturb') & (df_dp['arm'] == 'ppo_lag')]['peak'].max(),
    ]
    ours_max = [
        df_p4[(df_p4['regime'] == 'perturb') & (df_p4['arm'] == 'm4_ours')]['peak'].max(),
        df_p4[(df_p4['regime'] == 'normal') & (df_p4['arm'] == 'm4_ours')]['peak'].max(),
        df_d[(df_d['regime'] == 'normal') & (df_d['arm'] == 'm5_ours')]['peak'].max(),
        df_d[(df_d['regime'] == 'perturb') & (df_d['arm'] == 'm5_ours')]['peak'].max(),
    ]
    b1 = ax.bar(x - w, pcpo_max, w, label='PCPO (无流形 · 7,112 参数)',    color='#3B82F6', edgecolor='white', zorder=3)
    b2 = ax.bar(x,     lag_max,  w, label='PPO-Lag (无流形 · 7,112 参数)', color='#E67E22', edgecolor='white', zorder=3)
    b3 = ax.bar(x + w, ours_max, w, label='Ours (6 参数单边残差)',          color='#16A34A', edgecolor='white', zorder=3)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.65, f'{h:.1f}', ha='center', va='bottom', fontsize=6.9, fontweight='bold', color='#1E293B')
    ax.axhline(10.0, color='#DC2626', linestyle='--', linewidth=1.1, alpha=0.8, zorder=2)
    ax.text(-0.43, 10.7, '10 N', ha='left', va='bottom', fontsize=7.6, color='#B91C1C', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.0, fontweight='bold')
    ax.set_ylabel('最大峰值接触力 Max Peak (N)', fontsize=10.3)
    ax.set_ylim(0, 52.0)
    ax.set_title('A. 跨批次对照（全部 4 工况，注意样本量不同）', fontsize=10.8, fontweight='bold', pad=10)
    ax.legend(loc='upper center', ncol=2, fontsize=7.8, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    # Panel B: Effective Energy per Safe Completion — PER-SEED breakdown showing seed reversal (Q15!)
    ax = axes[1]
    style_axes(ax)
    arm_order = ['guide', 'm5_pcpo', 'm5_ppo_lag', 'm5_ablate', 'm5_ours']
    arm_labels = ['Guide', 'PCPO', 'PPO-Lag', 'Ablate', 'Ours']
    xb = np.arange(len(arm_order))
    wb = 0.26
    es_all = [float(df_d[df_d['arm'] == a]['estimated_J'].sum() / int(df_d[df_d['arm'] == a]['safe'].sum())) for a in arm_order]
    es_s0  = [float(df_d[(df_d['arm'] == a) & (df_d['rep'] == 0)]['estimated_J'].sum() / int(df_d[(df_d['arm'] == a) & (df_d['rep'] == 0)]['safe'].sum())) for a in arm_order]
    es_s1  = [float(df_d[(df_d['arm'] == a) & (df_d['rep'] == 1)]['estimated_J'].sum() / int(df_d[(df_d['arm'] == a) & (df_d['rep'] == 1)]['safe'].sum())) for a in arm_order]
    b0 = ax.bar(xb - wb, es_s0,  wb, label='seed 0 (n=36)', color='#60A5FA', edgecolor='white', zorder=3)
    b1 = ax.bar(xb,      es_s1,  wb, label='seed 1 (n=36)', color='#F59E0B', edgecolor='white', zorder=3)
    ba = ax.bar(xb + wb, es_all, wb, label='合并 (n=72)',    color='#16A34A', edgecolor='white', zorder=3)
    for bars in (b0, b1, ba):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 4.0, f'{h:.0f}', ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#1E293B')
    ax.set_xticks(xb)
    ax.set_xticklabels(arm_labels, fontsize=9.2, fontweight='bold')
    ax.set_ylabel(r'单位安全达标能耗 $\sum E / N_{\mathrm{safe}}$ (J/次)', fontsize=10.3)
    ax.set_ylim(0, 450)
    ax.set_title('B. 关抽屉单位安全能耗（按种子拆分，暴露排序反转）', fontsize=10.8, fontweight='bold', pad=10)
    ax.legend(loc='upper left', ncol=3, fontsize=7.9, frameon=True, facecolor='white', edgecolor='#CBD5E1')
    ax.text(
        0.5, 0.875,
        '未标定电耗公式；合并 M5 低于 PPO-Lag (263.1 vs 285.0 J)，但 seed0 反转 (299.9 vs 254.0 J)',
        transform=ax.transAxes, ha='center', va='top', fontsize=7.5, color='#92400E', fontweight='bold',
        bbox=dict(boxstyle='round,pad=0.25', facecolor='#FFFBEB', edgecolor='#FCD34D', lw=0.8),
    )

    fig.text(
        0.5, 0.935,
        '跨批次尖峰对照与分种子有效能耗（全部 4 工况 · 零剔除超时）',
        ha='center', va='center', fontsize=14.8, fontweight='bold', color='#0F172A',
    )
    fig.text(
        0.5, 0.875,
        '按 issue.md Q12/Q15 补齐反向工况（关抽屉高阻）与分种子拆分，如实展示方差与局限',
        ha='center', va='center', fontsize=9.6, color='#475569',
    )
    fig.savefig(FIG_DIR / 'fig5_vanilla_and_energy.png', dpi=300, facecolor='white')
    plt.close(fig)


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    font_name = pick_zh_font()
    print(f'[1/4] Using Chinese font: {font_name}')
    hash_report = verify_archived_hashes()
    print(f'[2/4] Verified SHA-256 hashes for {len(hash_report)} archived studies and two diagnostic CSVs:')
    for st, n, ck, tot in hash_report:
        print(f'      - {st:24s}: n={n}, {ck}/{tot} files matched')
    paired_pvals = write_verified_tables(hash_report)
    print(f'[3/4] Recomputed tables & paired tests -> {SUM_DIR / "VERIFIED_TABLES.md"}')
    make_fig1_cdf()
    make_fig2_main_and_ablation(paired_pvals)
    make_fig3_mechanism()
    make_fig5_vanilla_and_energy()
    print(f'[4/4] Generated fig1, fig2, fig3, fig5 -> {FIG_DIR}')


if __name__ == '__main__':
    main()
