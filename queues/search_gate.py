"""Gate for the W192 Muon search (user, 2026-12-22): start it only if adam_kv's FID kept improving from
epoch 65 to 80, and use two workers only if the benchmark shows two trials at once beat one.
Prints the worker count on success; exits 3 (with runs/queue_logs/search_gate.json) to skip the search."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/'runs/jit_regression/adam_kv/scores'
NEW = ROOT/'runs/jit_regression_ext/adam_kv80/scores'


def scores(folder, epoch):
    out = {}
    for p in sorted(folder.glob(f'e{epoch}_*_k*/score.json')):
        cfg, small, fid, interior = json.loads(p.read_text())
        if interior:
            out.setdefault(p.parent.name.split('_')[1], fid)
    return out


e65, e80 = scores(OLD, 65), scores(NEW, 80)
bench = json.loads((ROOT/'runs/muon_bench/result.json').read_text())
same = 'power02' in e65 and 'power02' in e80 and e80['power02'] < e65['power02']
best = bool(e65) and bool(e80) and min(e80.values()) < min(e65.values())
workers = 2 if bench['speedup'] >= 1.15 and bench['pair']['peak_mem_mib'] < 44000 else 1
verdict = dict(e65=e65, e80=e80, improved_same_ema=same, improved_best_ema=best,
               speedup=bench['speedup'], workers=workers, start=same or best)
(ROOT/'runs/queue_logs/search_gate.json').write_text(json.dumps(verdict, indent=2))
print(json.dumps(verdict), file=sys.stderr)
if not verdict['start']:
    sys.exit(3)
print(workers)
