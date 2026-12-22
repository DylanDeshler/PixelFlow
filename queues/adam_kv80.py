"""adam_kv extended 65 -> 80 epochs (2026-12-22): same recipe, resumed from its
epoch-65 checkpoint in a separate folder, then epoch-80 EMA-searched scores.
Resumable: rerun after a box stop and it continues where it left off."""
import fcntl
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jit_regression as jr

ROOT = jr.ROOT
SRC = ROOT/'runs/jit_regression/adam_kv'
RUN = ROOT/'runs/jit_regression_ext/adam_kv80'
DATA = Path(os.environ.get('JIT_DATA_ROOT', '/data')).resolve()/'in1k_128'
PER = 1251
EPOCH = 80
# power02 first (the number compared so far), then the longer EMAs.
EMAS = ('power02', 'power05')  # rest dropped 2026-12-22: power05 was already worse than power02 at e80


def main():
    os.chdir(ROOT)
    logs = ROOT/'runs/queue_logs'
    logs.mkdir(parents=True, exist_ok=True)
    print('Waiting for study GPU lock', flush=True)
    lock = (logs/'gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    cmd = jr.train_args('adam_kv', DATA, RUN)
    cmd = [a.replace('--epochs=65', f'--epochs={EPOCH}')
            .replace('--fixed_eval_epochs=20,35,50,65', f'--fixed_eval_epochs=20,35,50,65,{EPOCH}')
           for a in cmd]
    assert f'--epochs={EPOCH}' in cmd and any(a.endswith(f',{EPOCH}') for a in cmd)
    RUN.mkdir(parents=True, exist_ok=True)
    if not (RUN/'ckpt.pt').exists():
        if not (SRC/'trained').exists():
            raise RuntimeError(f'{SRC} has not finished its 65 epochs')
        # Hard links: saves use os.replace, so the source files are never modified.
        os.link(SRC/'ckpt.pt', RUN/'ckpt.pt')
        shutil.copytree(SRC/'phema', RUN/'phema', copy_function=os.link)
        for name in ('train_log.jsonl',):
            shutil.copy2(SRC/name, RUN/name)
        if (SRC/'diagnostics').is_dir():
            shutil.copytree(SRC/'diagnostics', RUN/'diagnostics')
    if not (RUN/'trained').exists():
        jr.run_job(cmd+jr.flags(init_from='resume'), RUN/'train.log')
        conf = json.loads((RUN/'config.json').read_text())['resolved']
        if conf['max_iters'] != EPOCH*PER or conf['effective_batch_size'] != 1024:
            raise RuntimeError('incorrect training budget')
        for stem in ('ckpt', 'fixed_9996', 'fixed_9998'):
            if not (RUN/f'{stem}_{EPOCH*PER}.pt').is_file():
                raise RuntimeError(f'missing {stem} at epoch {EPOCH}')
        jr.atomic(RUN/'trained', 'ok\n')
    for ema in EMAS:
        print(ema, jr.evaluate(RUN, DATA, EPOCH, EPOCH*PER, ema, True), flush=True)
    jr.atomic(logs/'adam_kv80.finished', str(RUN)+'\n')


if __name__ == '__main__':
    main()
