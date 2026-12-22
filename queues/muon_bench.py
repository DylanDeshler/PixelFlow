"""Does training two W192 search trials at once on one GPU beat one at a time?
Runs the exact trial-1 command alone, then two copies together, for a fixed wall time each, and compares
total training throughput (images per second, after compilation). Writes runs/muon_bench/result.json."""
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import muon_search as ms

ROOT = ms.jobs.ROOT
OUT = ROOT/'runs/muon_bench'
DATA = Path('/data/in1k_128').resolve()
LINE = re.compile(r'^iter (\d+) .* (\d+) img/s')


def gpu():
    q = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True).stdout.split(',')
    return int(q[0]), int(q[1])


def phase(names, seconds):
    procs = []
    for name in names:
        run = OUT/name
        run.mkdir(parents=True, exist_ok=True)
        cmd = ms.command(run, DATA, ms.INITIAL[0]) + ms.jobs.flags(init_from='scratch')
        log = (run/'train.log').open('w')
        procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
    samples, start = [], time.time()
    while time.time() - start < seconds:
        time.sleep(15)
        if any(p.poll() is not None for p in procs):
            break
        samples.append(gpu())
        print(f'{names} {time.time()-start:.0f}s: GPU memory {samples[-1][0]} MiB, util {samples[-1][1]}%', flush=True)
    for p in procs:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
        p.wait()
    rates = {}
    for name in names:
        rows = [tuple(map(int, m.groups())) for m in map(LINE.match, (OUT/name/'train.log').read_text().splitlines()) if m]
        steady = [r for i, r in rows[len(rows)//2:]]  # second half: well past compilation and warm caches
        if len(steady) < 3:
            raise RuntimeError(f'too few throughput lines in {OUT/name}/train.log')
        rates[name] = statistics.median(steady)
    late = samples[len(samples)//2:]
    return dict(img_per_s=rates, total=sum(rates.values()), peak_mem_mib=max(m for m, _ in samples),
                util=statistics.median(u for _, u in late))


def main():
    import fcntl
    os.chdir(ROOT)
    lock = (ROOT/'runs/queue_logs/gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    done = OUT/'result.json'
    if done.exists():
        print(done.read_text())
        return
    one = phase(['single'], 600)
    two = phase(['pair_a', 'pair_b'], 720)
    result = dict(single=one, pair=two, speedup=two['total']/one['total'])
    ms.jobs.atomic(done, json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
