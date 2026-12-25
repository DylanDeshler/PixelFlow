"""S-width (384, 6 heads) validation of the W192 Muon search v5 (user, 2026-12-25): rerun a few settings
that cover the W192 basin at S with the identical protocol (B-reference units, B-anchored width rules,
100 epochs, power02 FID-10K at 35/65/100), then carry the S winner to B with no further tuning.
Candidates are chosen by a rule fixed before the search finished (coverage, not top-k):
  1 best overall; 2 best with B-ref lr >= 2e-3; 3 best with decay timescale <= 10 epochs; 4 best with lr <= 3e-4.
Resumable."""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muon_search as ms

jobs = ms.jobs
SEARCH = jobs.ROOT/'runs/muon_search_v5'
ROOT = jobs.ROOT/'runs/muon_validate_s'
DATA = Path('/data/in1k_128').resolve()
RULES = [('best', lambda lr, tau: True),
         ('high_lr', lambda lr, tau: lr >= 2e-3),
         ('strong_decay', lambda lr, tau: tau is not None and tau <= 10),
         ('low_lr', lambda lr, tau: lr <= 3e-4)]


def select(rows):
    """rows: ranking.json entries (sorted by epoch-100 FID). Returns [(rule, row)], one per trial."""
    rows = sorted(rows, key=lambda r: r['scores']['100']['fid'])
    out, used = [], set()
    for name, ok in RULES:
        for r in rows:
            if ok(r['reference_lr'], r['tau_epochs']):
                if r['trial'] not in used:
                    out.append((name, r))
                    used.add(r['trial'])
                break
    return out


def command(run, point):
    cmd = ms.command(run, DATA, point)
    swap = {'--hidden_size=192': '--hidden_size=384', '--num_heads=3': '--num_heads=6'}
    assert all(k in cmd for k in swap)
    return [swap.get(a, a) for a in cmd]


def train(run, point):
    cmd = command(run, point)
    jobs.claim(run, cmd)
    if (run/'trained').exists():
        return
    resume = (run/'ckpt.pt').exists()
    jobs.run_job(cmd + jobs.flags(init_from='resume' if resume else 'scratch'), run/'train.log')
    conf = json.loads((run/'config.json').read_text())['resolved']
    report = json.loads((run/'width_groups.json').read_text())
    if conf['max_iters'] != ms.PER*100 or report['width'] != 384 or report['reference_lr'] != point[0]:
        raise RuntimeError(f'unexpected budget or width report in {run}')
    for e in ms.MILESTONES:
        if not (run/f'ckpt_{e*ms.PER}.pt').is_file():
            raise RuntimeError(f'missing epoch {e} in {run}')
    jobs.atomic(run/'trained', '100\n')


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    chosen = ROOT/'candidates.json'
    if not chosen.exists():
        rows = json.loads((SEARCH/'ranking.json').read_text())
        if len(rows) + len(list(SEARCH.glob('trial_*/diverged'))) < 12:
            raise RuntimeError('the W192 search has not finished')
        picks = [dict(rule=n, trial=r['trial'], point=[r['reference_lr'], r['tau_epochs']],
                      w192=r['scores']) for n, r in select(rows)]
        jobs.atomic(chosen, json.dumps(picks, indent=2))
    picks = json.loads(chosen.read_text())
    print('S candidates:', [(p['rule'], p['trial'], p['point']) for p in picks], flush=True)
    summary = []
    for p in picks:
        run = ROOT/f"trial{p['trial']:03d}_{p['rule']}"
        result = run/'result.json'
        if not result.exists():
            try:
                train(run, p['point'])
            except subprocess.CalledProcessError:
                tail = (run/'train.log').read_text(errors='replace')[-4096:]
                if not re.search(r'RuntimeError: loss is (?:nan|-?inf) at iter [0-9]+, stopping\s*$', tail):
                    raise
                jobs.atomic(result, json.dumps({'diverged': True}))
            else:
                jobs.atomic(result, json.dumps({str(e): ms.score(run, DATA, e) for e in ms.MILESTONES}, indent=2))
        summary.append(dict(p, s384=json.loads(result.read_text())))
        jobs.atomic(ROOT/'summary.json', json.dumps(summary, indent=2))
        print(json.dumps(summary[-1]), flush=True)
    jobs.atomic(jobs.ROOT/'runs/queue_logs/muon_validate_s.finished', 'ok\n')


if __name__ == '__main__':
    main()
