"""Resumable JiT differential test, 65-epoch reference runs and matched evaluation."""
import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

EPOCHS = (20, 35, 50, 65)
EMAS = ('power02', 'fixed9996', 'fixed9998', 'fixed9999', 'power05', 'power10')
# resolution, patch, prefix, optimizer, microbatch
ARMS = {
    'adam_kv': (128, 16, True, 'adamw', 512),
    'adam_ic': (128, 16, False, 'adamw', 512),
    'hybrid_kv': (128, 16, True, 'muon', 512),
    'adam_ic_p8': (128, 8, False, 'adamw', 128),
    'adam_ic_256': (256, 16, False, 'adamw', 128),
}
ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def flags(**kw):
    return [f'--{k}={v}' for k, v in kw.items()]


def train_args(arm, data, run):
    size, patch, kv, opt, batch = ARMS[arm]
    # At B, 0.0016 * sqrt(192/768) = .0008 on Muon. Disable all fan-in
    # scaling here to give the AdamW side groups exactly .0002, as in adam_kv.
    return [PY, 'train_jit.py', *flags(
        dataset=f'in1k_{size}', data_dir=data, out_dir=run, model='JiT-B/16',
        patch_size=patch, bottleneck_dim=128, in_context_len=0 if kv else 32,
        in_context_start=4, kv_prefix_len=32 if kv else 0, kv_prefix_class_tokens=kv,
        batch_size=batch, gradient_accumulation_steps=1024//batch, epochs=65,
        optimizer_type=opt, blr=.0008 if opt=='muon' else .0002,
        aux_lr_mult=.25 if opt=='muon' else 1., mup_base_width=0, mup_base_bottleneck=0,
        muon_adaln=True, muon_split_fused=True, muon_adjust_lr='match_rms_adamw',
        weight_decay=0., warmup_epochs=5, warmup_updates=-1, grad_clip=0.,
        beta1=.9, beta2=.95, lr_schedule='constant', noise_scale=1., P_mean=-.8, P_std=.8,
        label_drop_prob=.1, t_eps=.05, attn_dropout=0., proj_dropout=0., seed=0,
        attn_impl='sdpa', compile=True, compile_mode='model', dtype='bfloat16',
        ema_decay1=.9999, ema_decay2=.9996, ema_warmup=False,
        fixed_eval_epochs=','.join(map(str,EPOCHS)), phema_stds='0.02,0.05,0.10',
        phema_dtype='bfloat16', phema_every_epochs=5, guided_eval=True,
        guided_eval_images=2000, guided_eval_std=.10, fid_num_images=10000,
        fid_interval_min=.1, fid_interval_max=1., gen_batch_size=128 if patch==8 or size==256 else 256,
        eval_every_epochs=5, save_every_epochs=1, keep_ckpt_at_eval=True,
        converge_tol=0., settle_tol=0., diag=False, diag_opt_stats=True,
        progress_gif=False, trend_plots=False, wandb_log=False)]


def eval_args(run, data, step, ema, out, budget=6):
    ckpt = run/f'ckpt_{step}.pt'
    if ema in ('fixed9996', 'fixed9998'):
        ckpt = run/f'fixed_{ema[-4:]}_{step}.pt'
    std = int(ema[-2:])/100 if ema.startswith('power') else 0.
    return [PY, 'eval_jit.py', *flags(ckpt=ckpt, data_dir=data, out_dir=out, ema=1,
        phema_std=std, interval_min=.1, interval_max=1., cfg_search=budget,
        final_num_images=10000, sweep_num_images=2000, fid_tolerance=0.,
        seed=0, plot=False, gen_batch_size=128 if run.name in ('adam_ic_p8','adam_ic_256') else 256)]


def atomic(path, text):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def run_job(cmd, log, cwd=ROOT):
    # NPROC > 1 (env): launch the trainers on that many local GPUs with torchrun (DDP). The recorded command (claim) keeps
    # the plain launcher, so a run can move between single- and multi-GPU hosts and resume.
    n = int(os.environ.get('NPROC', '1'))
    if n > 1 and len(cmd) > 1 and cmd[1] in ('train_jit.py', 'train_latent.py'):
        cmd = [str(Path(cmd[0]).parent/'torchrun'), '--standalone', f'--nproc-per-node={n}', *cmd[1:]]
    print('+', shlex.join(cmd), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as stream:
        print('+', shlex.join(cmd), file=stream, flush=True)
        subprocess.run(cmd, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT, check=True)


def claim(folder, cmd):
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder/'command.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != cmd:
            raise RuntimeError(f'command changed for {folder}, choose a new output root')
    elif any(folder.iterdir()):
        raise RuntimeError(f'refusing to mix existing files in {folder}')
    else:
        atomic(manifest, json.dumps(cmd, indent=2))


def read_score(out):
    path, = out.glob('eval_*.json')
    d = json.loads(path.read_text())
    grid = {float(k):v for k,v in d['fid'].items()}
    best = float(d['best_fid_cfg'])
    fid = d['final'][str(best)]['fid']
    if (d['final']['num_images'] != 10000 or d['final']['seed'] != 1
            or not math.isfinite(fid) or fid <= 0):
        raise ValueError(f'invalid rescore in {path}')
    return best, grid[best], fid, min(grid) < best < max(grid)


def evaluate(run, data, epoch, step, ema, execute):
    for budget in (6, 10):
        out = run/'scores'/f'e{epoch}_{ema}_k{budget}'
        cmd = eval_args(run, data, step, ema, out, budget)
        if not execute:
            print(shlex.join(cmd))
            return
        claim(out, cmd)
        done = out/'score.json'
        if done.exists():
            result = json.loads(done.read_text())
        else:
            run_job(cmd, out/'eval.log')
            result = read_score(out)
            atomic(done, json.dumps(result))
        if result[3]:
            return result[:3]
    raise RuntimeError(f'CFG optimum still on an edge after widening at {out}')


def summarize(run):
    config = json.loads((run/'config.json').read_text())['resolved']
    per = config['iters_per_epoch']
    points = {}
    for epoch in EPOCHS:
        for ema in EMAS:
            paths = sorted((run/'scores').glob(f'e{epoch}_{ema}_k*/score.json'))
            if not paths:
                continue
            scores = [json.loads(p.read_text()) for p in paths]
            valid = [x for x in scores if x[3]]
            if valid:
                points[epoch,ema] = valid[0][:3]
    tmp = run/'scaling.csv.tmp'
    with tmp.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch','train_pf','ema','cfg','selection_fid2k','fid10k','alpha_previous',
                    'alpha_above_floor','alpha_since_20','alpha_since_20_above_floor'])
        for (e,ema),(cfg,small,fid) in points.items():
            pf = e*per*config['effective_batch_size']*3*config['fwd_gflops']/1e6
            prev = EPOCHS[EPOCHS.index(e)-1] if e>20 else None
            def alpha(start, floor):
                if (start,ema) not in points or start==e or floor is None:
                    return ''
                a,b = points[start,ema][2]-floor, fid-floor
                return math.log(a/b)/math.log(e/start) if min(a,b)>0 else ''
            floor = 3.98 if config['img_size']==128 else None
            w.writerow([e,pf,ema,cfg,small,fid,alpha(prev,0),alpha(prev,floor),alpha(20,0),alpha(20,floor)])
    tmp.replace(run/'scaling.csv')


def parity(root, execute):
    for stage in ('fp32','bf16','sdpa','compiled'):
        out = root/'parity'/stage
        cmd = [PY,'jit_parity.py','--stage',stage,'--report',str(out/'metrics.csv'),
               '--steps','100' if stage=='fp32' else '3']
        if stage == 'fp32':
            cmd.append('--inception')
        if not execute:
            print(shlex.join(cmd))
            continue
        claim(out,cmd)
        if not (out/'passed').exists():
            run_job(cmd, out/'check.log')
            atomic(out/'passed','ok\n')


def arm_jobs(arm, args):
    size = ARMS[arm][0]
    run = args.root/arm
    data = args.data_root/f'in1k_{size}'
    cmd = train_args(arm,data,run)
    per = 1251
    if args.execute:
        meta = json.loads((data/'meta.json').read_text())
        if meta['img_size']!=size or meta['num_classes']!=1000 or meta['n']//1024!=per:
            raise ValueError(f'expected full ImageNet-1k at {size}px in {data}')
        if not (data/'val/meta.json').is_file():
            raise ValueError(f'missing held-out split in {data}')
        claim(run,cmd)
        if not (run/'trained').exists():
            # Budget for the remaining snapshots and overlapping full checkpoint writes.
            free = shutil.disk_usage(run).free/2**30
            used = sum(x.stat().st_size for x in run.rglob('*.pt'))/2**30
            if free < max(14, 46-used):
                raise RuntimeError(f'{free:.1f} GiB free at {run}. Need room for milestones and two full checkpoints.')
            resume = (run/'ckpt.pt').exists()
            if not resume and list(run.glob('ckpt_*.pt')):
                raise RuntimeError(f'missing resume checkpoint in {run}')
            run_job(cmd+flags(init_from='resume' if resume else 'scratch'), run/'train.log')
            conf = json.loads((run/'config.json').read_text())['resolved']
            if conf['max_iters']!=65*per or conf['effective_batch_size']!=1024:
                raise RuntimeError('incorrect training budget')
            for e in EPOCHS:
                for stem in ('ckpt','fixed_9996','fixed_9998'):
                    if not (run/f'{stem}_{e*per}.pt').is_file():
                        raise RuntimeError(f'missing {stem} at epoch {e}')
            atomic(run/'trained','ok\n')
    else:
        print(shlex.join(cmd+flags(init_from='scratch')))
    # Finish a complete scaling curve for each fixed protocol before starting the next one.
    for ema in EMAS:
        for e in EPOCHS:
            evaluate(run,data,e,e*per,ema,args.execute)
            if args.execute:
                summarize(run)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=['adam_kv'])
    parser.add_argument('--parity-only', action='store_true')
    parser.add_argument('--root', type=Path, default=Path('runs/jit_regression'))
    parser.add_argument('--data-root', type=Path, default=Path(os.environ.get('JIT_DATA_ROOT','/data')))
    parser.add_argument('--execute', action='store_true', help='default prints the plan without writing files')
    args=parser.parse_args()
    os.chdir(ROOT)
    args.root = args.root.resolve()
    args.data_root = args.data_root.resolve()
    logs=ROOT/'runs/queue_logs'
    if args.execute:
        logs.mkdir(parents=True,exist_ok=True)
        print('Waiting for study GPU lock', flush=True)
        lock=(logs/'gpu.lock').open('a')
        fcntl.flock(lock,fcntl.LOCK_EX)
    parity(args.root,args.execute)
    if not args.parity_only:
        for arm in args.arms:
            arm_jobs(arm,args)
    if args.execute:
        name='parity' if args.parity_only else '_'.join(args.arms)
        atomic(logs/f'jit_regression_{name}.finished',str(args.root)+'\n')


if __name__=='__main__':
    main()
