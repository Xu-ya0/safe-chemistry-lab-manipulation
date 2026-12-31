"""Bounded sequential runner for P10 RL pilot with safe resume."""
import fcntl
import os
import subprocess
import sys
import time
from contextlib import ExitStack
import torch

from p10.live.setup import U, digest, dump, fixed, weights
from p10.rl_pilot.setup import D, build, directory
from p3.schedule import stop_group, track
from p8.protocol import BATCH


def job_dir(d, t, rep, arm):
    return d / t / f'seed{rep}' / arm


def completed(out, identity, ntrain, arm):
    snap = out / 'resume.pt'
    if not snap.exists():
        return 0
    ck = torch.load(snap, weights_only=True, map_location='cpu')
    assert ck['identity'] == identity
    rows = ck['rows']
    if arm in ('guide', 'raw_dp'):
        assert not ck['updates'] and not ck['pending'] and ck['policy']['n_updates'] == 0
    else:
        assert len(ck['updates']) == ck['policy']['n_updates'] == min(len(rows), ntrain) // BATCH
        assert len(ck['pending']) == min(len(rows), ntrain) % BATCH
    assert all(row['episode'] == i and (out / f'ep{i:04d}.npz').is_file() for i, row in enumerate(rows))
    return len(rows)


def run_job(job, idx, meta, d, tag):
    t, rep, arm, n = [job[k] for k in ('task', 'rep', 'arm', 'n')]
    ntrain = 0 if arm in ('guide', 'raw_dp') else meta['design']['ntrain']
    out = job_dir(d, t, rep, arm)
    out.mkdir(exist_ok=True, parents=True)
    identity = (t, arm, rep, tag)
    count = completed(out, identity, ntrain, arm)
    assert 0 <= count <= n
    if count == n:
        print(time.strftime('%F %T'), idx, t, rep, arm, 'already complete', n, flush=True)
        return
    start_seed = meta['layouts'][t][rep][meta['design']['ntrain'] if arm in ('guide', 'raw_dp') else 0]['seed']
    log = out / f'attempt-{time.time_ns()}.log'
    env = dict(
        os.environ,
        STUDY=d.name,
        P9_TEST='rl_pilot',
        OUT=str(out),
        NUM=str(n),
        TAG=tag,
        SCENE=t,
        ARM=arm,
        REP=str(rep),
        START_AT=str(count),
        RUN_SEED=str(start_seed),
        WEIGHTS=str(weights(t)),
    )
    print(time.strftime('%F %T'), idx, t, rep, arm, 'resume', count, 'of', n, log, flush=True)
    with log.open('xb') as f:
        proc = subprocess.Popen(
            ['/bin/bash', str(D / 'worker.sh')],
            cwd=U,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        dump(d / 'current.json', dict(
            **job, out=str(out), pid=proc.pid, log=str(log),
            start=count, index=idx, total=len(meta['jobs']),
        ))
        try:
            rc = track(proc, out)
        finally:
            stop_group(proc)
    assert rc == 'exit:0' and completed(out, identity, ntrain, arm) == n, (t, rep, arm, log, rc)
    assert digest(d / 'frozen.json') == tag
    print(time.strftime('%F %T'), idx, t, rep, arm, 'committed', n, flush=True)


def main(d):
    torch.set_num_threads(2)
    with ExitStack() as stack:
        lock = stack.enter_context((d / 'run.lock').open('a'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (U / 'extra').mkdir(exist_ok=True, parents=True)
        gpu = stack.enter_context((U / 'extra' / 'gpu.lock').open('a'))
        fcntl.flock(gpu, fcntl.LOCK_EX)
        meta = build(d)
        tag = digest(d / 'frozen.json')
        for idx, job in enumerate(meta['jobs'], 1):
            run_job(job, idx, meta, d, tag)
        total = sum(j['n'] for j in meta['jobs'])
        fixed(d / 'done.json', dict(completed=True, episodes=total, tag=tag), True)
        print(time.strftime('%F %T'), 'All', total, 'committed, audit separately.', flush=True)


if __name__ == '__main__':
    if not __debug__:
        raise ValueError('Assertions required')
    main(directory(sys.argv[1]))
