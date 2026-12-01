"""
Which tokenizer checkpoint the next rFID -> generation link run should use (queues/study.sh, stage 5c), chosen sequentially so
the fewest runs pin down the frontier's tokenizer term (latent F = E + c r + ...).

Points: W192 latent runs (the tuned latent recipe) on study tokenizer checkpoints, each = (its tokenizer's rFID-2K, its predicted
converged guided FID-2K). The extremes come free (each tokenizer size's last checkpoint is a grid cell); between them:
  1. no intermediate point yet -> propose the kept checkpoint (any study tokenizer) whose in-loop rFID-2K is nearest the
     geometric middle of the widest gap in log rFID between existing points
  2. after each intermediate point, the line fitted without it predicts it; within --tol -> 'done' (the term is linear over the
     range), else propose the middle of the widest remaining gap; at most --max intermediate points
A pending run (listed, no prediction yet) is proposed again so an interrupted queue resumes it. Deterministic given results.

$ python link_plan.py next --study=runs/study --cap=100 --tokenizers=runs/study/runs/tok_Sv2_frac1_lr0.0001,... \
      --ends=tune_lat_wd4,m_B_w192_frac1 --probes=p_tok_Sv2_frac1_lr0.0001_25000
prints a checkpoint path, or 'done'
"""

import os
import json
import argparse

import numpy as np

import predict_fid

p = argparse.ArgumentParser()
p.add_argument('action', choices=('next',))
p.add_argument('--study', default='runs/study')
p.add_argument('--cap', type=float, default=100)
p.add_argument('--tokenizers', required=True, help='comma-separated study tokenizer run dirs (full data)')
p.add_argument('--ends', required=True, help='comma-separated run ids of the free end points (each size\'s last checkpoint, W192)')
p.add_argument('--probes', default='', help='comma-separated run ids of the intermediate link runs so far, in order')
p.add_argument('--tol', type=float, default=0.05)
p.add_argument('--max', type=int, default=2)
a = p.parse_args()


def point(i):
    # (rFID-2K of the run's tokenizer checkpoint, predicted converged guided FID-2K, checkpoint) or None while pending
    d = os.path.join(a.study, 'runs', i)
    try:
        res = json.load(open(os.path.join(d, 'config.json')))['resolved']
        r = json.load(open(os.path.join(res['latent_dir'], 'rfid_2k.json')))['rfid']
    except (OSError, KeyError):
        return None
    if not os.path.exists(os.path.join(d, 'settled.json')) and not os.path.exists(os.path.join(a.study, 'runs', i, 'final_at.txt')):
        return None
    f = predict_fid.predict(predict_fid.history(d, 'val/guided_fid'), a.cap, predict_fid.floor_of(d))
    return (float(r), f, res.get('vae', '')) if f is not None else None


ends = [x for x in a.ends.split(',') if x]
probes = [x for x in a.probes.split(',') if x]
pts_end = [point(i) for i in ends]
if any(v is None for v in pts_end):
    raise SystemExit(f'end points not finished: {[i for i, v in zip(ends, pts_end) if v is None]}')
pts_probe = [point(i) for i in probes]
if pts_probe and pts_probe[-1] is None: # the last proposal is pending: resume it
    pending = probes[-1]
    print(json.load(open(os.path.join(a.study, 'runs', pending, 'proposal.json')))['ckpt']
          if os.path.exists(os.path.join(a.study, 'runs', pending, 'proposal.json')) else 'pending')
    raise SystemExit
pts = pts_end + [v for v in pts_probe if v is not None]

if pts_probe: # the newest intermediate point against the line fitted on the others
    r_new, f_new, _ = pts_probe[-1]
    others = [q for q in pts if q is not pts_probe[-1]]
    c, b = np.polyfit([q[0] for q in others], [q[1] for q in others], 1) if len(others) >= 2 else (0.0, others[0][1])
    err = (b + c * r_new) / f_new - 1
    print(f'link check: the line through the other {len(others)} points predicts {b + c * r_new:.2f} at rFID {r_new:.1f}, '
          f'measured {f_new:.2f} ({err:+.1%}; tol {a.tol:.0%})', file=os.sys.stderr)
    if abs(err) <= a.tol or len(pts_probe) >= a.max:
        print('done')
        raise SystemExit
elif a.max <= 0:
    print('done')
    raise SystemExit

# candidates: every kept checkpoint of the study tokenizers with its in-loop rFID-2K
used = {q[2].replace('dito:', '') for q in pts}
cands = []
for t in a.tokenizers.split(','):
    log = os.path.join(t, 'eval_log.jsonl')
    if not os.path.exists(log):
        continue
    for row in map(json.loads, open(log)):
        ck = os.path.join(t, f"ckpt_{row['iter']}.pt")
        if os.path.exists(ck) and ck not in used and os.path.abspath(ck) not in {os.path.abspath(u) for u in used}:
            cands.append((float(row['rfid']), ck))
rs = sorted(q[0] for q in pts)
gaps = sorted(((np.log(hi) - np.log(lo), np.sqrt(lo * hi)) for lo, hi in zip(rs, rs[1:])), reverse=True)
for _, target in gaps: # the widest gap with a checkpoint inside it
    inside = [c for c in cands if min(rs) < c[0] < max(rs) and abs(np.log(c[0] / target)) < 0.5 * gaps[0][0] + 1e-9]
    if inside:
        best = min(inside, key=lambda c: abs(np.log(c[0] / target)))
        print(f'link plan: widest gap around rFID {target:.1f}; checkpoint {best[1]} (in-loop rFID-2K {best[0]:.1f})', file=os.sys.stderr)
        print(best[1])
        raise SystemExit
print('done') # no checkpoint inside the measured range
