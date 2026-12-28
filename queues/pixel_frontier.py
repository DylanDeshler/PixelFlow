"""Pixel cells for the restarted compute-allocation frontier (user, 2026-12-27): the v5 recipe at the setting the S validation
chose (B-ref lr 2e-4, tau 25 = W192 search trial 4), at each width, with the identical protocol (B-anchored width rules,
100 epochs at batch 1024, power02 FID-10K at epochs 35/65/100 with the 2K CFG search).

W192 and S already exist (search trial 4 and its S validation run) and are only recorded. New widths train here; heads stay 64
wide. Widths to train come from argv (default 256); B (768) runs as `pixel_frontier.py 768` (queues/pixel_b.sh), its forecast
frozen before any of its evals is read. Resumable. Writes runs/pixel_frontier/cells.json.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muon_search as ms
import muon_validate_s as v

jobs = ms.jobs
ROOT = jobs.ROOT/'runs/pixel_frontier'
TRIAL = 4                                  # the setting: B-ref lr 2e-4, tau 25
EXISTING = {192: v.SEARCH/f'trial_{TRIAL:03d}/constant', 384: v.ROOT/f'trial{TRIAL:03d}_low_lr'}
NEW = [int(a) for a in sys.argv[1:]] or [256]  # widths to train now


def command(run, point, width):
    cmd = ms.command(run, v.DATA, point)
    swap = {'--hidden_size=192': f'--hidden_size={width}', '--num_heads=3': f'--num_heads={width // 64}'}
    assert all(k in cmd for k in swap) and width % 64 == 0
    return [swap.get(a, a) for a in cmd]


def train(run, point, width):
    cmd = command(run, point, width)
    jobs.claim(run, cmd)
    if (run/'trained').exists():
        return
    resume = (run/'ckpt.pt').exists()
    jobs.run_job(cmd + jobs.flags(init_from='resume' if resume else 'scratch'), run/'train.log')
    conf = json.loads((run/'config.json').read_text())['resolved']
    report = json.loads((run/'width_groups.json').read_text())
    if conf['max_iters'] != ms.PER*100 or report['width'] != width or report['reference_lr'] != point[0]:
        raise RuntimeError(f'unexpected budget or width report in {run}')
    for e in ms.MILESTONES:
        if not (run/f'ckpt_{e*ms.PER}.pt').is_file():
            raise RuntimeError(f'missing epoch {e} in {run}')
    jobs.atomic(run/'trained', '100\n')


def scores(run):
    """Milestone scores of an existing cell, from its result.json (search and validation write one)."""
    for p in (run/'result.json', run.parent/'result.json'):
        if p.exists():
            r = json.loads(p.read_text())
            if all(str(e) in r for e in ms.MILESTONES):
                return {str(e): r[str(e)] for e in ms.MILESTONES}
    raise FileNotFoundError(f'no milestone scores for {run}')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    row = {r['trial']: r for r in json.loads((v.SEARCH/'ranking.json').read_text())}[TRIAL]
    point = [row['reference_lr'], row['tau_epochs']]
    cells = [dict(width=w, run=str(run), point=point, source='existing', scores=scores(run)) for w, run in EXISTING.items()]
    for w in sorted({256, *NEW} - set(NEW)): # earlier new cells already scored here
        if (ROOT/f'w{w}/result.json').exists():
            cells.append(dict(width=w, run=str(ROOT/f'w{w}'), point=point, source='new', scores=json.loads((ROOT/f'w{w}/result.json').read_text())))
    for w in NEW:
        run = ROOT/f'w{w}'
        result = run/'result.json'
        print(f'pixel frontier: width {w}, point {point}', flush=True)
        if not result.exists():
            try:
                train(run, point, w)
            except subprocess.CalledProcessError:
                tail = (run/'train.log').read_text(errors='replace')[-4096:]
                if not re.search(r'RuntimeError: loss is (?:nan|-?inf) at iter [0-9]+, stopping\s*$', tail):
                    raise
                jobs.atomic(result, json.dumps({'diverged': True}))
            else:
                jobs.atomic(result, json.dumps({str(e): ms.score(run, v.DATA, e) for e in ms.MILESTONES}, indent=2))
        cells.append(dict(width=w, run=str(run), point=point, source='new', scores=json.loads(result.read_text())))
        jobs.atomic(ROOT/'cells.json', json.dumps(sorted(cells, key=lambda c: c['width']), indent=2))
    jobs.atomic(ROOT/'cells.json', json.dumps(sorted(cells, key=lambda c: c['width']), indent=2))
    print(json.dumps(sorted(cells, key=lambda c: c['width'])), flush=True)


if __name__ == '__main__':
    main()
