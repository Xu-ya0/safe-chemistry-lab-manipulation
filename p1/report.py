"""P1 live status and verified, unshielded evaluation. Run with python -m p1.report."""
import csv
import fcntl
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import time
from zoneinfo import ZoneInfo

import numpy as np

from p1.protocol import ARMS, BATCH, DT, EVAL, LIMIT, REPS, ROOT, SCENES, atomic, digest, dump, seed_at

NAMES = {'ours': 'Ours', 'pcpo': 'PCPO', 'ppo_lag': 'PPO-Lag'}
TASKS = {'press': '按按钮', 'close_drawer': '关抽屉'}
METRICS = ('success_pct', 'exceed_pct', 'safe_pct', 'impulse_Ns', 'energy_est_J', 'work_positive_J')
TZ = ZoneInfo('Asia/Shanghai')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write(path, text):
    atomic(path, lambda f: f.write(text.encode('utf-8')))


def table(path, rows):
    if not rows:
        path.unlink(missing_ok=True)  # Retract an older report after a failed verification.
        return
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    write(path, out.getvalue())


def label(key):
    rep, task, arm = key
    return f'{TASKS[task]} · {NAMES[arm]} · seed{rep}'


def inspect(path, row):
    with np.load(path, allow_pickle=False) as z:
        f, x, cols, init = z['forces'], z['trace'], z['columns'], z['initial']
    check(f.ndim == 1 and len(f) and np.isfinite(f).all() and f.min() >= 0, '力序列异常')
    check(init.ndim == 1 and init.size > 6 and np.isfinite(init).all(), '初始状态异常')
    check(x.ndim == 2 and len(x) == row['commands'] > 0 and x.shape[1] == cols.size
          and cols.size >= 84 and cols[83] == 'force_idx' and cols[16] == 'force'
          and np.isfinite(x).all(), '轨迹列或长度异常')
    idx = x[:, 83].astype(np.int64)
    check(np.array_equal(idx, x[:, 83]) and idx[0] >= 0 and idx[-1] < len(f)
          and (np.diff(idx) > 0).all() and np.array_equal(f[idx], x[:, 16]), '力记录未对齐')
    check(not x[:, 19].any() and not row.get('pre', 0) and not row.get('post', 0)
          and not row.get('guard_penalty', 0), '发现执行层干预')
    peak = float(f.max())
    check(abs(peak - row['peak']) < 1e-5 and row['limit'] == LIMIT, '峰值或阈值不一致')
    check(abs(float(np.maximum(f - LIMIT, 0).sum()) * DT - row['impulse']) < 1e-5, '超限冲量不符')
    check(all(math.isfinite(row[k]) and row[k] >= 0 for k in ('energy', 'work', 'impulse')),
          '能耗或冲量异常')
    check(type(row['success']) is bool and row['contact'] is (peak > 0)
          and row['exceed'] is (peak > LIMIT)
          and row['safe'] is (row['success'] and 0 < peak <= LIMIT), '接触、超限或安全成功标签不符')
    return init.tolist()


def verified(d, key, tag, cache):
    rep, task, arm = key
    train = ARMS[arm].train
    meta = read(d / 'complete.json')
    check(tag and meta['identity'] == [task, arm, rep, tag], '实验标识或配置摘要不匹配')
    check((meta['ntrain'], meta['neval'], meta['updates']) == (train, EVAL, train // BATCH),
          '训练、评测或更新数量不符')
    path = d / 'episodes.jsonl'
    check(digest(path) == meta['sha256'], '回合摘要不匹配')
    rows = lines(path)
    check(len(rows) == train + EVAL, '回合总数不符')
    updates = lines(d / 'updates.jsonl')
    check(len(updates) == train // BATCH and sum(u['accepted'] for u in updates) == meta['accepted'],
          '更新日志与完成标记不符')
    # Cache expensive decompression only while the log and all trajectory file identities
    # are unchanged. Atomic replacement, truncation, and in-place edits invalidate this key.
    paths = [d / f'ep{i:04d}.npz' for i in range(len(rows))]
    fingerprint = hashlib.sha256((digest(Path(__file__)) + digest(d / 'complete.json')).encode())
    for p in paths:
        s = p.stat()
        fingerprint.update(str((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)).encode())
    sig = fingerprint.hexdigest()
    previous = read(cache, {})
    if previous.get('sig') == sig:
        return rows[train:], np.array(previous['initial'])
    initial = []
    for i, (p, r) in enumerate(zip(paths, rows)):
        expected = (i, 'train' if i < train else 'eval', seed_at(rep, train, i))
        check((r['episode'], r['phase'], r['seed']) == expected, f'第 {i} 回合的阶段或种子不符')
        try:
            init = inspect(p, r)
        except Exception as exc:
            raise ValueError(f'{p.name} {exc}') from exc
        if i >= train:
            initial.append(init)
    initial = np.stack(initial)
    dump(cache, dict(sig=sig, initial=initial.tolist()))
    return rows[train:], initial


def metrics(rows):
    def avg(field):
        return sum(r[field] for r in rows) / len(rows)
    return dict(success_pct=100 * avg('success'), exceed_pct=100 * avg('exceed'),
                safe_pct=100 * avg('safe'), impulse_Ns=avg('impulse'),
                energy_est_J=avg('energy'), work_positive_J=avg('work'),
                successes_without_contact=sum(r['success'] and not r['contact'] for r in rows),
                max_peak_N=max(r['peak'] for r in rows))


def pairing(left, right):
    a, x = left
    b, y = right
    check([r['seed'] for r in a] == [r['seed'] for r in b], '评测种子不同')
    check(x.shape == y.shape, '初始状态维度不同')
    diff = x - y
    obj = np.linalg.norm(diff[:, :3], axis=1)
    tool = np.linalg.norm(diff[:, 3:6], axis=1)
    joint = np.abs(diff[:, 6:]).max(axis=1)
    matched = (obj <= 1e-4) & (tool <= 1e-4) & (joint <= 1e-3)
    return dict(aligned_n=int(matched.sum()), paired=bool(matched.all()),
                max_object_gap_mm=float(obj.max() * 1000), max_tool_gap_mm=float(tool.max() * 1000),
                max_joint_gap=float(joint.max()))


def compare(data):
    from itertools import combinations
    summary, contrasts, pairs = [], [], []
    for task in SCENES:
        valid = {}
        for left, right in combinations(NAMES, 2):
            reps = [s for s in REPS if (s, task, left) in data and (s, task, right) in data]
            if not reps:
                continue
            for s in reps:
                result = pairing(data[s, task, left], data[s, task, right])
                pairs.append(dict(task=task, rep=s, method=left, reference=right, n=EVAL, **result))
                valid[s, left, right] = result['paired']
            # A mismatch blocks the entire paired contrast. Never drop hard episodes.
            if left != 'ours' or not all(valid[s, left, right] for s in reps):
                continue
            a, b = [[row for s in reps for row in data[s, task, m][0]] for m in (left, right)]
            ma, mb = metrics(a), metrics(b)
            contrasts.append(dict(task=task, method=left, reference=right, seeds=','.join(map(str, reps)),
                                  n=len(a), safe_gains=sum(r['safe'] and not q['safe'] for r, q in zip(a, b)),
                                  safe_losses=sum(q['safe'] and not r['safe'] for r, q in zip(a, b)),
                                  **{f'delta_{k}': ma[k] - mb[k] for k in METRICS}))
        common = [s for s in REPS if all((s, task, m) in data for m in NAMES)]
        if not common or not all(valid[s, a, b] for s in common for a, b in combinations(NAMES, 2)):
            continue
        for arm in NAMES:
            pool = [r for s in common for r in data[s, task, arm][0]]
            summary.append(dict(task=task, arm=arm, seeds=','.join(map(str, common)), n=len(pool), **metrics(pool)))
    return summary, contrasts, pairs


def plot(out, summary, byseed):
    png = out / 'comparison.png'
    mark = out / 'plotted.json'
    if not summary:
        png.unlink(missing_ok=True)
        mark.unlink(missing_ok=True)
        return
    sig = digest(out / 'summary.csv') + digest(out / 'by_seed.csv') + digest(Path(__file__))
    if png.exists() and read(mark) == sig:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tasks = [task for task in SCENES if any(r['task'] == task for r in summary)]
    fields = ('success_pct', 'exceed_pct', 'safe_pct', 'energy_est_J', 'work_positive_J')
    titles = ('Success (%)', 'Above limit (%)', 'Safe success (%)', 'Est. energy (J)', 'Positive work (J)')
    colors = ['#08756c', '#c37238', '#416ca2']
    fig, axs = plt.subplots(len(tasks), len(fields), figsize=(14, 2.5 * len(tasks) + 2), squeeze=False)
    fig.subplots_adjust(left=.105, right=.975, top=1-1.60/fig.get_figheight(),
                        bottom=.66/fig.get_figheight(), hspace=1.02, wspace=.28)
    fig.text(.032, 1-.40/fig.get_figheight(), f'P1   /   LabUtopia residual policies at {LIMIT:g} N',
             color='#183444', weight='bold', size=17)
    fig.text(.032, 1-.70/fig.get_figheight(),
             'Verified evaluation only    •    No execution filter    •    Bars show means and dots show individual seed blocks',
             color='#405865', size=11)
    for i, task in enumerate(tasks):
        rows = [r for r in summary if r['task'] == task]
        seeds = rows[0]['seeds'].split(',')
        title = {'press':'Press button', 'close_drawer':'Close drawer'}[task]
        axs[i, 0].text(-.39, 1 + .51 / (axs[i, 0].get_position().height * fig.get_figheight()),
                       f'{title}    /    seeds {", ".join(seeds)}    /    {rows[0]["n"]} trials per method',
                       transform=axs[i, 0].transAxes, color='#183444', weight='bold', size=12)
        for j, key in enumerate(fields):
            ax = axs[i, j]
            ax.set_title(titles[j], loc='left', pad=8, color='#183444', size=10, weight='bold')
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9)
            ax.grid(axis='x', color='#dbe2e6')
            ax.set_axisbelow(True)
            ax.set_yticks(range(len(rows)), list(NAMES.values()) if j == 0 else [])
            ax.invert_yaxis()
            top = 100 if j < 3 else max([r[key] for r in byseed if r['task'] == task and str(r['rep']) in seeds] + [.01])
            ax.set_xlim(0, top * 1.35)
            if j < 3:
                ax.set_xticks([0, 50, 100])
            for n, row in enumerate(rows):
                vals = [r[key] for r in byseed if r['task'] == task and r['arm'] == row['arm'] and str(r['rep']) in seeds]
                ax.barh(n, row[key], color=colors[n], height=.53)
                ax.scatter(vals, [n] * len(vals), color='#1b3345', s=16, zorder=3, edgecolor='white', linewidth=.6)
                ax.text(max(vals) + .03*top, n, f'{row[key]:.1f}', va='center', size=9)
    fig.text(.032, .15/fig.get_figheight(),
             'Safe success requires task completion, measured contact and no force above the limit. Energy and work include all attempts.',
             size=10, color='#405865')
    try:
        atomic(png, lambda f: fig.savefig(f, format='png', dpi=155))
        dump(mark, sig)
    finally:
        plt.close(fig)


def stamp(t):
    return datetime.fromtimestamp(t, TZ).strftime('%Y-%m-%d %H:%M:%S')


def eta(progress, intervals, now):
    """Estimate a sequential queue from committed checkpoint intervals only."""
    left = {k: ARMS[k[2]].train + EVAL - n for k, n in progress.items()}
    rates = {t: [v for v in intervals[t] if 0 < v < 480] for t in SCENES}
    pool = sum(rates.values(), [])
    if not sum(left.values()) or len(pool) < 3:
        return None
    delays = {t: float(np.mean(v if len(v) >= 3 else pool)) for t, v in rates.items()}
    seconds = sum(n * delays[k[1]] for k, n in left.items())
    return dict(finish=stamp(now + seconds), hours=round(seconds / 3600, 2),
                samples=len(pool), seconds_per_episode=delays)


def generate(root=ROOT):
    root = Path(root)
    out = root / 'evaluation'
    (out / 'checks').mkdir(parents=True, exist_ok=True)
    with (out / 'report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _generate(root, out)


def _generate(root, out):
    tag = digest(root / 'manifest.json') if (root / 'manifest.json').exists() else None
    current = read(root / 'current.json', {})
    active = tuple(current.get(k) for k in ('rep', 'task', 'arm'))
    jobs = [(s, t, a) for s in REPS for t in SCENES for a in NAMES]
    progress, data, errors = {}, {}, []
    intervals = {t: [] for t in SCENES}
    total = sum(ARMS[k[2]].train + EVAL for k in jobs)
    for key in jobs:
        s, t, a = key
        d = root / f'seed{s}' / t / a
        progress[key] = 0
        try:
            complete = (d / 'complete.json').exists()
            nmax = ARMS[a].train + EVAL
            n = read(d / 'progress.json', {}).get('completed', nmax if complete else 0)
            check(type(n) is int and 0 <= n <= nmax and (not complete or n == nmax), '进度与完成标记不符')
            progress[key] = n
            ts = [(d / f'ep{i:04d}.npz').stat().st_mtime for i in range(n)]
            intervals[t].extend(b - a0 for a0, b in zip(ts, ts[1:]))
            if complete:
                data[key] = verified(d, key, tag, out / 'checks' / f'{s}-{t}-{a}.json')
        except Exception as exc:
            errors.append(f'{label(key)}　{exc}')
    byseed = [dict(rep=s, task=t, arm=a, n=EVAL, **metrics(rows)) for (s, t, a), (rows, _) in data.items()]
    summary, contrasts, pairs = compare(data)
    for r in pairs:
        if not r['paired']:
            errors.append(f"{TASKS[r['task']]} · seed{r['rep']} · {r['method']} / {r['reference']} "
                          f"初始位姿只匹配 {r['aligned_n']}/{EVAL}，已暂停对应比较")
    for name, rows in (('by_seed', byseed), ('summary', summary), ('contrasts', contrasts), ('pairing', pairs)):
        table(out / f'{name}.csv', rows)
    plot(out, summary, byseed)
    dump(out / 'verified.json', dict(tag=tag, verified=len(data), groups=list(data),
                                    paired_ok=all(r['paired'] for r in pairs), errors=errors))
    now = time.time()
    estimate = eta(progress, intervals, now)
    committed = sum(progress.values())
    if active not in progress or active in data:
        active = None
    status = dict(time=stamp(now), current=active, current_n=progress.get(active, 0), verified=len(data),
                  committed=committed, total=total, groups=len(jobs), eta=estimate, errors=errors)
    msg = ['# P1 双任务残差策略对比', '',
           f"{stamp(now)} 北京时间　·　已提交 {committed}/{total} 回合　·　核验完成 {len(data)}/{len(jobs)} 组", '']
    if active:
        n, train = progress[active], ARMS[active[2]].train
        stage = '训练' if n < train else '独立评测' if n < train + EVAL else '等待核验'
        msg += [f'**当前调度**　{label(active)}　·　{stage}　·　训练 {min(n, train)}/{train}　·　'
                f'更新 {min(n, train)//BATCH}/{train//BATCH}　·　评测 {max(0, n-train)}/{EVAL}', '']
    if estimate:
        msg += [f"按已提交回合的耗时估算，剩余约 {estimate['hours']:.1f} 小时，预计 {estimate['finish']} 北京时间完成。"
                '按任务分别估算，样本不足时沿用全队列均值，未计后续启动、暂停及重试。', '']
    elif committed < total:
        msg += ['尚无足够回合估算剩余时间。', '']
    if errors:
        msg += ['## 核验异常', ''] + ['- ' + e for e in errors] + ['']
    msg += ['## 训练和评测进度', '', '|任务|方法|种子|训练回合|评测回合|状态|', '|---|---|---|---:|---:|---|']
    for k, n in progress.items():
        s, t, a = k
        train = ARMS[a].train
        stage = ('已核验' if k in data else '待核验' if n == train + EVAL else '评测' if n >= train
                 else '训练' if n or active == k else '待开始')
        msg.append(f'|{TASKS[t]}|{NAMES[a]}|{s}|{min(train,n)}/{train}|{max(0,n-train)}/{EVAL}|{stage}|')
    msg += ['', '## 正式评测', '',
            f'所有方法均不使用执行层安全过滤。超限指指尖合力峰值大于 {LIMIT:g} N，安全成功要求任务成功、有接触记录且未超限。'
            '能耗估计与正机械功均按全部评测回合取均值。训练和未完成组不计入指标。', '']
    if byseed:
        msg += ['[已核验的逐种子结果](evaluation/by_seed.csv)', '']
    if summary:
        msg += ['下表只汇总同一任务下三种方法都已核验且初始位姿对齐的共同种子。', '',
                '|任务|方法|种子|回合|成功率|超限率|安全成功率|超限冲量 N·s|估算能耗 J|正机械功 J|',
                '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in summary:
            vals = [f'{r[k]:.2f}%' for k in METRICS[:3]] + [f'{r[k]:.4g}' for k in METRICS[3:]]
            msg.append('|' + '|'.join([TASKS[r['task']], NAMES[r['arm']], r['seeds'], str(r['n'])] + vals) + '|')
        msg += ['', '![三种残差策略对比](evaluation/comparison.png)', '', '[汇总表](evaluation/summary.csv)', '']
    else:
        msg += ['等待三种方法完成同一任务和种子组的评测并通过核验。', '']
    if contrasts:
        msg += ['### Ours 相对各基线的配对变化', '',
                '使用双方共同完成的种子。差值为 Ours 减对照，百分比指标用百分点表示。赢和输仅统计安全成功结果不同的回合。', '',
                '|任务|对照|种子|回合|成功率差|超限率差|安全成功率差|赢 / 输|能耗差 J|',
                '|---|---|---|---:|---:|---:|---:|---:|---:|']
        for r in contrasts:
            msg.append(f"|{TASKS[r['task']]}|{NAMES[r['reference']]}|{r['seeds']}|{r['n']}|"
                       f"{r['delta_success_pct']:+.2f}|{r['delta_exceed_pct']:+.2f}|{r['delta_safe_pct']:+.2f}|"
                       f"{r['safe_gains']} / {r['safe_losses']}|{r['delta_energy_est_J']:+.2f}|")
        msg += ['', '[配对差值](evaluation/contrasts.csv)', '']
    if pairs:
        msg += ['[初始状态匹配检查](evaluation/pairing.csv)　物体和工具位置容差各为 0.1 mm，关节绝对差容差为 0.001。', '']
    dump(root / 'status.json', status)
    write(root / 'status.md', '\n'.join(msg))
    return status


if __name__ == '__main__':
    result = generate()
    print(json.dumps(result, ensure_ascii=False))
    if result['errors']:
        raise SystemExit(1)
