"""Fixed-horizon W192 Bayesian search. Run from the repository root."""
import argparse
import fcntl
import json
import math
from pathlib import Path
import shlex
import shutil
import os
import re
import subprocess
import sys
import time

import numpy as np
if __package__:
    from . import jit_regression as jobs
else:
    import jit_regression as jobs

PER = 1251
MIN_LR = .00005  # all proposal coordinates are JiT-B equivalents
LENGTHS = (.35, .45, 1.5)
MILESTONES = (35, 65, 100)


def features(point):
    lr, tau = point
    return [math.log(lr/MIN_LR, 64), math.log((tau or 500)/5, 100), float(tau is None)]


# First trial is the JiT-B reference. Repeat the same LR levels at tau=25.
INITIAL = [(lr, tau) for tau in (None, 25.) for lr in (.0002, .00005, .0008)]


def kernel(x, y):
    # Matérn 5/2 on log LR and log epochs, separate indicator for zero decay.
    r = np.linalg.norm((x[:, None] - y) / LENGTHS, axis=2) * math.sqrt(5)
    return (1 + r + r*r/3) * np.exp(-r)


def suggest(points, scores, failed=0):
    index = len(points) + failed
    if index < len(INITIAL):
        return INITIAL[index]
    rng = np.random.default_rng(192 + index)
    if len(points) < 2:
        return float(MIN_LR*64**rng.random()), float(5*100**rng.random())
    pool = [(float(MIN_LR*64**u), float(5*100**v) if i % 6 else None)
            for i, (u, v) in enumerate(rng.random((8192, 2)))]
    x = np.array(list(map(features, points)))
    z = np.array(list(map(features, pool)))
    y = np.log(scores)
    y = (y-y.mean()) / max(y.std(), .02)
    L = np.linalg.cholesky(kernel(x, x) + .05**2*np.eye(len(x)))
    v = np.linalg.solve(L, kernel(x, z))
    mean = np.linalg.solve(L, y) @ v
    sd = np.sqrt(np.maximum(1 - (v*v).sum(axis=0), 1e-12))
    t = (y.min()-mean)/sd
    cdf = np.array([.5*math.erfc(-a/math.sqrt(2)) for a in t])
    ei = sd * (t*cdf + np.exp(-.5*t*t)/math.sqrt(2*math.pi))
    return pool[int(np.argmax(np.log(np.maximum(ei, 1e-300))))]


def command(run, data, point, branch=None):
    lr, tau = point
    base = jobs.train_args('hybrid_kv', data, run)
    opts = dict(arg[2:].split('=', 1) for arg in base[2:])
    opts.update(hidden_size=192, num_heads=3, batch_size=1024, gradient_accumulation_steps=1,
                epochs=100, blr=lr, aux_lr_mult=1., weight_decay=0. if tau is None else 1/(PER*lr*tau),
                mup_base_width=768, jit_width_transfer=True,
                warmup_updates=-1, warmup_epochs=5, grad_clip=1., replay_inputs=True, ema_warmup=False, fixed_eval_epochs='',
                eval_every_epochs=10, budget_keep='35/100,65/100', max_updates=100*PER,
                phema_every_epochs=5, data_workers=16)
    if branch:
        opts.update(branch_src=branch, branch_std=.02, branch_step=90*PER,
                    cooldown_from=90*PER, cooldown_updates=10*PER, budget_keep='')
    return base[:2] + jobs.flags(**opts)


def train(run, data, point, branch=None):
    cmd = command(run, data, point, branch)
    jobs.claim(run, cmd)
    done = run/'trained'
    if not done.exists():
        if shutil.disk_usage(run).free < 5*2**30:
            raise RuntimeError('Less than 5 GiB free, resume after freeing space')
        resume = (run/'ckpt.pt').exists()
        if not resume and list(run.glob('ckpt_*.pt')):
            raise RuntimeError(f'Missing resume checkpoint in {run}')
        jobs.run_job(cmd + jobs.flags(init_from='resume' if resume else 'scratch'), run/'train.log')
        conf = json.loads((run/'config.json').read_text())['resolved']
        if conf['max_iters'] != PER*100 or conf['effective_batch_size'] != 1024:
            raise RuntimeError('Unexpected training budget')
        report = json.loads((run/'width_groups.json').read_text())
        if report['width'] != 192 or report['reference_lr'] != point[0] or not report['groups']:
            raise RuntimeError('Unexpected width transfer report')
        for epoch in ((100,) if branch else MILESTONES):
            if not (run/f'ckpt_{epoch*PER}.pt').is_file():
                raise RuntimeError(f'Missing epoch {epoch} in {run}')
        jobs.atomic(done, '100\n')


def score(run, data, epoch):
    cfg, _, fid = jobs.evaluate(run, data, epoch, epoch*PER, 'power02', True)
    if not math.isfinite(fid) or fid <= 0:
        raise ValueError('Invalid FID')
    return dict(cfg=cfg, fid=fid)


def run_slot(slot, data, point, cooldown):
    """Train and score one trial. Returns 'diverged' or the milestone scores (also written to result.json)."""
    result, divergence = slot/'result.json', slot/'diverged'
    run = slot/'constant'
    try:
        train(run, data, point)
    except subprocess.CalledProcessError:
        with (run/'train.log').open('rb') as log:
            log.seek(max(0, log.seek(0, 2)-4096))
            tail = log.read().decode(errors='replace')
        match = re.search(r'RuntimeError: loss is (?:nan|-?inf) at iter [0-9]+, stopping\s*$', tail)
        if not match:
            raise
        jobs.atomic(divergence, match.group())
        return 'diverged'
    values = {str(e): score(run, data, e) for e in MILESTONES}
    if cooldown:
        train(slot/'cooldown', data, point, run)
        values['cooldown'] = score(slot/'cooldown', data, 100)
    jobs.atomic(result, json.dumps(values, indent=2))
    return values


def dispatch(root, data, cap, cooldown, workers, poll=30):
    """Run up to `workers` trials at once on the same GPU. The protocol is unchanged: initial
    trials are fixed in advance, and each GP proposal waits until every earlier trial is complete,
    exactly as in the sequential loop. Finishes with search() for the ranking."""
    jobs.claim(root, ['w192-v5', str(data), cooldown])
    if any(int(t.name.split('_')[1]) > cap for t in root.glob('trial_[0-9]*')):
        raise ValueError('Cap smaller than existing trial count')
    def complete(i):
        slot = root/f'trial_{i:03d}'
        return (slot/'result.json').exists() or (slot/'diverged').exists()
    def propose(i):
        slot = root/f'trial_{i:03d}'
        slot.mkdir(exist_ok=True)
        if (slot/'point.json').exists():
            return True
        if i <= len(INITIAL):
            # Fixed design: the sequential loop's suggest() returns INITIAL[i-1] here, whatever came before.
            jobs.atomic(slot/'point.json', json.dumps(INITIAL[i-1]))
            return True
        if not all(complete(j) for j in range(1, i)):
            return False
        points, scores, failed = [], [], 0
        for j in range(1, i):
            prior = root/f'trial_{j:03d}'
            if (prior/'diverged').exists():
                failed += 1
            else:
                points.append(json.loads((prior/'point.json').read_text()))
                scores.append(json.loads((prior/'result.json').read_text())['100']['fid'])
        jobs.atomic(slot/'point.json', json.dumps(suggest(points, scores, failed)))
        return True
    running, error = {}, None
    while True:
        for i, proc in list(running.items()):
            if proc.poll() is not None:
                del running[i]
                print(f'Trial {i} worker exited with {proc.returncode}', flush=True)
                if proc.returncode:
                    error = error or f'trial {i} failed, see {root}/trial_{i:03d}/worker.log'
        if error is None:
            for i in range(1, cap+1):
                if len(running) >= workers:
                    break
                if i in running or complete(i):
                    continue
                if not propose(i):
                    break
                log = (root/f'trial_{i:03d}'/'worker.log').open('a')
                running[i] = subprocess.Popen([sys.executable, __file__, '--slot', str(i), '--root', str(root),
                                               '--data', str(data), *(['--cooldown'] if cooldown else []), '--execute'],
                                              stdout=log, stderr=subprocess.STDOUT, cwd=jobs.ROOT)
                print(f'Trial {i} started: {json.loads((root/f"trial_{i:03d}"/"point.json").read_text())}', flush=True)
        if not running:
            if error:
                raise RuntimeError(error)
            if all(complete(i) for i in range(1, cap+1)):
                break
        time.sleep(poll)
    search(root, data, cap, cooldown)


def search(root, data, cap, cooldown):
    jobs.claim(root, ['w192-v5', str(data), cooldown])
    points, scores, rows = [], [], []
    failed = 0
    if any(int(t.name.split('_')[1]) > cap for t in root.glob('trial_[0-9]*')):
        raise ValueError('Cap smaller than existing trial count')
    for i in range(1, cap+1):
        slot = root/f'trial_{i:03d}'
        slot.mkdir(exist_ok=True)
        proposal = slot/'point.json'
        if not proposal.exists():
            jobs.atomic(proposal, json.dumps(suggest(points, scores, failed)))
        point = json.loads(proposal.read_text())
        result = slot/'result.json'
        divergence = slot/'diverged'
        if divergence.exists():
            failed += 1
            continue
        if not result.exists():
            if run_slot(slot, data, point, cooldown) == 'diverged':
                failed += 1
                print(f'Trial {i} diverged and counts against cap', flush=True)
                continue
        values = json.loads(result.read_text())
        points.append(point)
        scores.append(values['100']['fid'])
        lr, tau = point
        rows.append(dict(trial=i, reference_lr=lr, tau_epochs=tau, reference_wd=0 if tau is None else 1/(PER*lr*tau),
                         scores=values))
        print(json.dumps(rows[-1]), flush=True)
        if i < cap and (root/f'trial_{i+1:03d}'/'result.json').exists():
            continue
        jobs.atomic(root/'ranking.json', json.dumps(sorted(rows, key=lambda r:r['scores']['100']['fid']), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trials', type=int, default=12, help='total cap including completed trials')
    p.add_argument('--root', type=Path, default=Path('runs/muon_search_v5'))
    p.add_argument('--data', type=Path, default=Path('/data/in1k_128'))
    p.add_argument('--cooldown', action='store_true')
    p.add_argument('--execute', action='store_true')
    p.add_argument('--workers', type=int, default=1, help='trials trained at once on the same GPU')
    p.add_argument('--slot', type=int, default=0, help=argparse.SUPPRESS)  # internal: one trial, launched by dispatch()
    a = p.parse_args()
    root, data = a.root.resolve(), a.data.resolve()
    if a.trials < 1:
        p.error('positive cap required')
    n = a.trials * (110 if a.cooldown else 100)
    print(f'{a.trials} trials, {n} training epochs, {n*.807788544/11.866:.2f} B epochs excluding eval')
    if not a.execute:
        for i, point in enumerate(INITIAL[:a.trials], 1):
            print(f'{i}: B LR {point[0]:g}, tau {point[1] or "infinite"}, W192 Muon {2*point[0]:g}, '
                  f'AdamW hidden {4*point[0]:g}, fixed {point[0]:g}')
        run = root/'trial_001'/'constant'
        print(shlex.join(command(run, data, INITIAL[0])+jobs.flags(init_from='scratch')))
        jobs.evaluate(run, data, 100, 100*PER, 'power02', False)
        return
    meta = json.loads((data/'meta.json').read_text())
    if (meta['img_size'], meta['num_classes'], meta['n']//1024) != (128,1000,PER) or not (data/'val/meta.json').is_file():
        p.error('expected full ImageNet-1k 128px and validation data')
    if a.slot:
        slot = root/f'trial_{a.slot:03d}'
        print(run_slot(slot, data, json.loads((slot/'point.json').read_text()), a.cooldown), flush=True)
        return
    root.mkdir(parents=True, exist_ok=True)
    lock = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.workers > 1:
            dispatch(root, data, a.trials, a.cooldown, a.workers)
        else:
            search(root, data, a.trials, a.cooldown)
    finally:
        os.close(lock)


if __name__ == '__main__':
    main()
