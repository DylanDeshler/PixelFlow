"""Paired tokenizer / latent DiT pipeline. Preview by default, repeat --execute to resume."""
import argparse
import csv
import fcntl
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def command(script, **kwargs):
    return [sys.executable, script, *[f'--{k}={v}' for k,v in kwargs.items()]]


def plan(root, data, size, updates, epochs, batch):
    # Class arm first, end to end (tokenizer, cache, DiT), so its result lands before the baseline's.
    for arm in ('class','baseline'):
        path = root/arm/'tokenizer'
        yield arm,'tokenizer',command('train_dito.py', data_dir=data, out_dir=path,
            size=size, class_cond=arm=='class', class_drop_prob=.1, seed=0, batch_size=64,
            optimizer_type='adamw',lr=.0001,beta1=.9,beta2=.999,weight_decay=.01,warmup_updates=0,
            max_updates=updates,eval_every=100000,eval_images=2000,decode_steps=50,
            data_workers=8, phema_stds='0.05',resume_every=1000,
            settle_tol=0.,converge_tol=0.),path/f'ckpt_{updates}.pt'
        run = root/arm
        vae = 'dito:'+str(path/f'ckpt_{updates}.pt')
        yield arm,'cache',command('prepare_latents.py', data_dir=data,vae=vae,
            out_dir=run/'cache',batch_size=128),run/'cache'/'meta.json'
        yield arm,'dit',command('train_latent.py',data_dir=data,latent_dir=run/'cache',vae=vae,
            out_dir=run/'dit',recipe='sit',optimizer_type='adamw',blr=.0004,  # scaled by 256/1024 to LR 1e-4
            warmup_updates=0,mup_base_width=0,batch_size=256,weight_decay=0.0,beta1=.9,beta2=.999,
            seed=0,depth=12,hidden_size=384,num_heads=6,patch_size=2,
            kv_prefix_len=32,kv_prefix_class_tokens=True,paired_latent=True,epochs=epochs,
            eval_every_epochs=5,probe_blocks='',fid_num_images=2000,gen_batch_size=batch,
            phema_stds='0.02',phema_every_epochs=5,save_every_epochs=1,keep_ckpt_at_eval=True,
            settle_tol=0.,converge_tol=0.),run/'dit'/'ckpt.pt'
    yield 'shared','scores',command('dito_benchmark.py',root=root,data=data,out=root/'scores',
                                   updates=updates,batch=batch),root/'scores'/'REPORT.md'


def atomic(path,obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


def execute(root, jobs):
    manifest = root/'plan.json'
    commands = [cmd for _,_,cmd,_ in jobs]
    if manifest.exists():
        if json.loads(manifest.read_text()) != commands:
            raise ValueError('Queue differs from saved plan. Use a separate output root.')
    elif any(p.name!='.lock' for p in root.iterdir()):
        raise ValueError('Refusing to mix existing runs')
    else:
        atomic(manifest,commands)
    for arm,stage,cmd,target in jobs:
        name = arm+'_'+stage
        done = root/(name+'.done')
        if done.exists():
            if not target.is_file():
                raise FileNotFoundError(target)
            continue
        if stage in ('tokenizer','dit'):
            if (target.parent/'ckpt.pt').exists():
                cmd = [*cmd,'--init_from=resume']
            elif list(target.parent.glob('ckpt_*.pt')):
                raise RuntimeError('Missing resume checkpoint in '+str(target.parent))
        print(shlex.join(cmd),flush=True)
        started = time.monotonic()
        with (root/(name+'.log')).open('a') as log:
            task = subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            elapsed = root/f'{name}_{time.time_ns()}.elapsed'
            # Heartbeat retains elapsed process time even after machine loss.
            while True:
                try:
                    rc = task.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    rc = None
                atomic(elapsed,dict(arm=arm,stage=stage,seconds=time.monotonic()-started,status=rc))
                if rc is not None:
                    break
        if rc:
            raise subprocess.CalledProcessError(rc,cmd)
        if not target.is_file():
            raise FileNotFoundError(target)
        atomic(done,dict(path=str(target)))
    with (root/'wall.csv').open('w') as stream:
        w = csv.writer(stream)
        w.writerow(['arm','stage','process_seconds','attempts'])
        for arm,stage,_,_ in jobs:
            attempts = [json.loads(f.read_text()) for f in root.glob(f'{arm}_{stage}_*.elapsed')]
            w.writerow([arm,stage,sum(a['seconds'] for a in attempts),len(attempts)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('runs/dito_class_s'))
    p.add_argument('--data',type=Path,default=Path('/data/in1k_128'))
    p.add_argument('--size',choices=['S','B'],default='S')
    budget = p.add_mutually_exclusive_group()
    budget.add_argument('--updates',type=int,help='explicit tokenizer updates, e.g. 300000 for the paper budget')
    budget.add_argument('--tokenizer-epochs',type=int,default=15)
    p.add_argument('--epochs',type=int,default=80)
    p.add_argument('--batch',type=int,default=50)
    p.add_argument('--execute',action='store_true')
    a = p.parse_args()
    if a.updates is None:
        meta = a.data/'meta.json'
        n = json.loads(meta.read_text())['n'] if meta.exists() else 1281167
        a.updates = a.tokenizer_epochs*(n//64)
    if min(a.epochs,a.updates,a.batch)<1 or 2000%a.batch or a.batch>1000:
        p.error('Use positive budgets and an evaluation batch dividing 2000')
    root, data = a.root.resolve(),a.data.resolve()
    jobs = list(plan(root,data,a.size,a.updates,a.epochs,a.batch))
    if not a.execute:
        for _,_,cmd,_ in jobs:
            print(shlex.join(cmd))
        return
    for folder in (data,data/'val'):
        meta = json.loads((folder/'meta.json').read_text())
        if (meta['img_size'],meta['num_classes']) != (128,1000):
            raise ValueError('Expected ImageNet-1K at 128 pixels')
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(root,jobs)


if __name__=='__main__':
    main()
