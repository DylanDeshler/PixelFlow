"""Extra S-width point under the exact muon_validate_s protocol (user, 2026-12-27).

The S validation ranked trial 4 (B-ref lr 2e-4, tau 25) first, though it sat outside the W192 near-flat top. muP checks
(applied lrs, block and non-block weight norms) passed. Trial 6's setting (8e-4, tau 25: W192 second best, same tau as trial 4)
tests whether the W192 basin transfers to S, as muP predicts. It also brackets trial 4 from above at fixed tau.
Resumable; results go next to the validation runs, and runs/muon_validate_s/extras.json holds the summary.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muon_validate_s as v

ms, jobs = v.ms, v.jobs
EXTRAS = [6]  # W192 search trial numbers to rerun at S


def main():
    rows = {r['trial']: r for r in json.loads((v.SEARCH/'ranking.json').read_text())}
    summary = []
    for t in EXTRAS:
        r = rows[t]
        point = [r['reference_lr'], r['tau_epochs']]
        run = v.ROOT/f'trial{t:03d}_extra'
        result = run/'result.json'
        print(f'S extra: trial {t}, point {point}', flush=True)
        if not result.exists():
            try:
                v.train(run, point)
            except subprocess.CalledProcessError:
                tail = (run/'train.log').read_text(errors='replace')[-4096:]
                if not re.search(r'RuntimeError: loss is (?:nan|-?inf) at iter [0-9]+, stopping\s*$', tail):
                    raise
                jobs.atomic(result, json.dumps({'diverged': True}))
            else:
                jobs.atomic(result, json.dumps({str(e): ms.score(run, v.DATA, e) for e in ms.MILESTONES}, indent=2))
        summary.append(dict(rule='extra', trial=t, point=point, w192=r['scores'], s384=json.loads(result.read_text())))
        jobs.atomic(v.ROOT/'extras.json', json.dumps(summary, indent=2))
        print(json.dumps(summary[-1]), flush=True)


if __name__ == '__main__':
    main()
