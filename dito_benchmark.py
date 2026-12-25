"""Paired reconstruction and generation on independently trained DiTo pipelines."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from data_jit import MemmapImages
from dito_sampling import integrate
from fid import InceptionMetrics, frechet_distance, load_ref_stats, to_uint8
from latent_vae import load_vae


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def balanced(labels, classes, n, offset):
    if n < classes or n % classes or offset % classes:
        raise ValueError('Need whole, balanced classes')
    start = offset // classes
    ids = np.sort(np.concatenate([np.flatnonzero(labels == c)[start:start+n//classes]
                                  for c in range(classes)]))
    if len(ids) != n:
        raise ValueError('Validation split too small for disjoint selection and scoring')
    return ids


def decoder_nfe(steps, cfg):
    return steps * (1 if cfg in (0., 1.) else 2)


def generator_nfe(steps, cfg, interval):
    # Match actual float32 grid, including strict guidance interval boundaries.
    ts = torch.linspace(0., 1., steps+1).tolist()
    calls = ts[:-1] + ts[1:-1]
    lo, hi = interval
    return sum(1 + int(cfg != 1 and t < hi and (lo == 0 or t > lo)) for t in calls)


def load_generator(path, vae_name, device):
    from model_jit import JiT
    ck = torch.load(path, map_location='cpu', weights_only=False)
    c = ck['config']
    r = c['resolved']
    if c['vae'] != vae_name or c['prediction'] != 'v' or ck['iter_num'] != r['max_iters']:
        raise ValueError('Expected the finished v-prediction run for this exact tokenizer')
    keys = ('patch_size','hidden_size','depth','num_heads','bottleneck_dim','in_context_len',
            'in_context_start','attn_res','in_context_class_tokens','adaln_single','attn_gate',
            'kv_prefix_len','kv_prefix_start','kv_prefix_class_tokens')
    net = JiT(input_size=r['img_size']//8, in_channels=4, num_classes=r['num_classes'],
              **{k:c[k] for k in keys})
    params = dict(net.named_parameters())
    ema = ck['phema']
    weights = ema['emas'][ema['stds'].index(.02)]
    if len(weights) != len(params):
        raise ValueError('Incomplete latent EMA')
    net.load_state_dict({**ck['model'], **dict(zip(params,weights))})
    net.attn_res_chunk = c['attn_res_chunk']
    return net.to(device).eval().requires_grad_(False), c, ck['iter_num'], ck['train_seconds']


def variants(conditioned, budget, scales):
    yield 'direct' if conditioned else 'baseline', budget, 1.
    if conditioned:
        yield 'null', budget, 0.
        for scale in scales:
            yield 'guided', budget//2, scale


def choose(rows, fixed):
    # Select within each arm and NFE cap. Never consult the final samples.
    picked = {}
    for row in rows:
        if row['phase'] != 'select':
            continue
        for protocol in ('joint', 'fixed') if row['metric']=='gFID' else ('decoder',):
            if protocol == 'fixed' and row['generator_cfg'] != fixed:
                continue
            key = (row['mode'], protocol)
            if key not in picked or row['fid'] < picked[key]['fid']:
                picked[key] = row
    return picked


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


@torch.inference_mode()
def measure(vae, generator, config, val, metrics, ref, device, batch, n, seed,
            offset, steps, cfg, gen_cfg, mode, phase, wrong=False):
    start = time.perf_counter()
    gen = generator is not None
    cls = val.num_classes
    if n % batch or n % cls or n < 2*batch:
        raise ValueError('Use balanced whole batches, at least two per evaluation')
    if gen:
        from_labels = np.arange(cls).repeat(n//cls)
        interval = config['fid_interval_min'], config['fid_interval_max']
        gsteps = config['num_sampling_steps']
    else:
        indices = balanced(val.labels, cls, n, offset)
        from_labels = val.labels[indices]
    latent_rng = torch.Generator(device=device).manual_seed(seed)
    image_rng = torch.Generator(device=device).manual_seed(seed+1000003)
    features, real, encoder_times, decoder_times = [], [], [], []
    mse = 0.
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    for i in range(0,n,batch):
        y = torch.as_tensor(from_labels[i:i+batch], device=device, dtype=torch.long)
        if not gen:
            x = torch.from_numpy(np.asarray(val.images[indices[i:i+batch]])).to(device).permute(0,3,1,2)
            real.append(metrics.features(x)[0])
            pixels = x.float().div(127.5).sub(1)
        else:
            z0 = torch.randn(batch,*vae.z_shape,device=device,generator=latent_rng)*config['noise_scale']
        noise = torch.randn(batch,3,val.img_size,val.img_size,device=device,generator=image_rng)
        labels = ((y+1)%cls if wrong else y) if vae.dito_classes else None
        sync(device)
        t0 = time.perf_counter()
        with torch.autocast('cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
            z = (integrate(generator, z0, y, cls, gsteps, gen_cfg, interval) if gen else vae.encode(x=pixels))
            sync(device)
            t1 = time.perf_counter()
            out = vae.decode(z, noise=noise, n_steps=steps, labels=labels, class_cfg=cfg)
            sync(device)
            t2 = time.perf_counter()
        if i:  # first full batch warms the kernels and compiled graphs
            encoder_times.append(t1-t0)
            decoder_times.append(t2-t1)
        if not torch.isfinite(out).all():
            raise ValueError('Nonfinite samples')
        u8 = to_uint8(out.float().clamp(-1,1))
        features.append(metrics.features(u8)[0])
        if not gen:
            mse += (u8.float()-x.float()).square().mean().item()*batch
    samples = torch.cat(features)
    row = dict(metric='gFID' if gen else 'rFID', mode=mode, phase=phase, seed=seed, n=n,
               generator_cfg=gen_cfg, decoder_cfg=cfg, steps=steps, decoder_nfe=decoder_nfe(steps,cfg),
               generator_nfe=generator_nfe(gsteps,gen_cfg,interval) if gen else 0,
               fid=frechet_distance(samples,ref,device))
    if not gen:
        real = torch.cat(real)
        row.update(real_fid=frechet_distance(real,ref,device),
                   psnr=10*math.log10(255**2/max(1e-12,mse/n)),
                   paired_cosine=torch.nn.functional.cosine_similarity(real,samples).mean().item())
    r = vae.dito_record
    unet = r.get('unet_gflops', r['decode_gflops']/r['decode_steps'])
    upstream = row['generator_nfe']*config['resolved']['fwd_gflops'] if gen else r['encode_gflops']
    times = np.add(encoder_times,decoder_times)
    row.update(gflops=upstream+unet*row['decoder_nfe'], decoder_gflops=unet*row['decoder_nfe'],
               upstream_ms=1000*statistics.mean(encoder_times)/batch,
               decoder_ms=1000*statistics.mean(decoder_times)/batch,
               ms_per_image=1000*times.mean()/batch, images_per_s=batch/times.mean(),
               p95_batch_ms=1000*np.percentile(times,95), batch=batch,
               peak_gib=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else None,
               eval_seconds=time.perf_counter()-start)
    return row


def run(args):
    device = torch.device(args.device)
    if args.eager or device.type == 'cpu':
        torch._dynamo.config.disable = True
    args.out.mkdir(exist_ok=True,parents=True)
    protocol = {k:str(v) for k,v in vars(args).items()}
    for arm in ('baseline','class'):
        for file in (args.root/arm/'dit'/'ckpt.pt',args.root/arm/'tokenizer'/f'ckpt_{args.updates}.pt'):
            stat = file.stat()
            protocol[str(file)] = [stat.st_size,stat.st_mtime_ns]
    protocol['hardware'] = torch.cuda.get_device_name(device) if device.type=='cuda' else 'cpu'
    protocol['torch'] = str(torch.__version__)
    manifest = args.out/'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text()) != protocol:
        raise ValueError('Evaluation changed, choose a fresh directory')
    write(manifest,protocol)
    val = MemmapImages(args.data/'val')
    ref_file = args.data/'fid_stats_jit.npz'
    ref = load_ref_stats(ref_file if ref_file.exists() else args.data/'fid_stats.npz')
    metrics = InceptionMetrics(device)
    rows = []
    for arm in ('baseline','class'):
        folder = args.root/arm
        name = 'dito:'+str(folder/'tokenizer'/f'ckpt_{args.updates}.pt')
        vae = load_vae(name,device)
        rec = vae.dito_record
        if ((arm=='class') != bool(vae.dito_classes) or rec['img_size']!=val.img_size or
                rec['iter_num']!=args.updates or rec.get('ema_std')!=.05):
            raise ValueError('Mismatched tokenizer or EMA')
        if vae.dito_classes and (vae.dito_classes!=val.num_classes or vae.dito_index!=val.meta.get('imagenet_index')):
            raise ValueError('Wrong class mapping')
        if not args.eager:
            vae.compile_for_inference()
        upstream, config = None, None
        for metric in ('rFID','gFID'):
            dit_pf = cache_pf = dit_s = 0.
            total_pf, train_s = rec['train_pflops'], rec['train_seconds']
            if metric=='gFID':
                upstream,config,it,seconds = load_generator(folder/'dit'/'ckpt.pt',name,device)
                r = config['resolved']
                dit_s = seconds
                dit_pf = 3*r['fwd_gflops']*it*config['batch_size']/1e6
                cache_pf = r['cached_encoding_pflops']
                total_pf = r['train_pflops_offset'] + dit_pf
                train_s += seconds
                if device.type=='cuda' and not args.eager:
                    upstream.compile()
            for budget in args.budgets:
                def score(mode,steps,cfg,g,phase,seed):
                    key = f'{arm}_{metric}_{budget}_{mode}_{steps}_{cfg}_{g}_{phase}_{seed}'
                    file = args.out/(key+'.json')
                    if file.exists():
                        return json.loads(file.read_text())
                    final = phase=='test'
                    row = measure(vae,upstream,config,val,metrics,ref,device,args.batch,
                                  args.final if final else args.select,seed,args.select if final else 0,
                                  steps,cfg,g,mode,phase,wrong=mode=='wrong')
                    row.update(arm=arm,train_pf=total_pf,train_seconds=train_s,
                               tokenizer_pf=rec['train_pflops'],cache_pf=cache_pf,dit_pf=dit_pf,
                               tokenizer_seconds=rec['train_seconds'],dit_seconds=dit_s,budget=budget,
                               params=rec['encoder_params']+rec['decoder_params']+(config['resolved']['params'] if upstream else 0))
                    write(file,row)
                    print(key,round(row['fid'],4),flush=True)
                    return row

                grid = [score(mode,steps,cfg,g,'select',0)
                        for mode,steps,cfg in variants(arm=='class',budget,args.scales)
                        for g in (args.generator_scales if upstream else [None])]
                rows.extend(dict(row,protocol='grid') for row in grid)
                picks = choose(grid,args.fixed)
                for (mode,protocol),pick in picks.items():
                    for seed in args.seeds:
                        row = score(mode,pick['steps'],pick['decoder_cfg'],pick['generator_cfg'],'test',seed)
                        rows.append(dict(row,protocol=protocol))
                        if mode=='guided' and protocol in ('fixed','decoder'):
                            wrong = score('wrong',pick['steps'],pick['decoder_cfg'],pick['generator_cfg'],'test',seed)
                            rows.append(dict(wrong,protocol=protocol))
                write(args.out/'progress.json',rows)
        del upstream, vae
    report(rows,args.out)


def table(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader()
        w.writerows(rows)


def report(rows,out):
    table(out/'scores.csv',rows)
    groups = {}
    for r in rows:
        if r['phase']=='test':
            k = (r['metric'],r['protocol'],r['budget'],r['mode'])
            groups.setdefault(k,[]).append(r)
    means = {}
    for k, group in groups.items():
        first = group[0]
        record = {name:first[name] for name in ('metric','protocol','budget','mode','n','generator_cfg',
                  'decoder_cfg','steps','generator_nfe','decoder_nfe','params','train_pf','train_seconds','gflops')}
        for name in ('fid','psnr','paired_cosine','decoder_ms','upstream_ms','ms_per_image','images_per_s','peak_gib','p95_batch_ms'):
            if first.get(name) is not None:
                record[name] = statistics.mean(r[name] for r in group)
        record['fid_seed_sd'] = statistics.stdev(r['fid'] for r in group) if len(group)>1 else None
        means[k] = record
    comparisons = []
    for k, r in means.items():
        base = means[(*k[:3],'baseline')]
        for other in ('baseline','direct','null'):
            control = means[(*k[:3],other)]
            if other==k[3] or k[3]=='baseline':
                continue
            cost = r['gflops']/control['gflops']
            train = r['train_pf']/control['train_pf']
            paired = {s['seed']:s['fid'] for s in groups[(*k[:3],other)]}
            delta = [s['fid']-paired[s['seed']] for s in groups[k]]
            comparisons.append(dict(metric=k[0],protocol=k[1],budget=k[2],mode=k[3],vs=other,
                    delta_fid=statistics.mean(delta),seed_deltas=json.dumps(delta),
                    train_ratio=train,inference_ratio=cost,
                    both_matched_1pct=abs(cost-1)<=.01 and abs(train-1)<=.01,
                    latency_ratio=r['ms_per_image']/control['ms_per_image'],
                    train_time_ratio=r['train_seconds']/control['train_seconds'],
                    delta_psnr=r['psnr']-control['psnr'] if 'psnr' in r else None))
        r['delta_vs_baseline'] = r['fid']-base['fid']
    # Exact same Euler step count at a different decoder budget. Keep this
    # comparison separate from the equal-FLOP question.
    same_steps = []
    for k,row in means.items():
        if k[3] != 'guided':
            continue
        for mode in ('direct','baseline'):
            control = means.get((k[0],k[1],row['steps'],mode))
            if control:
                same_steps.append(dict(metric=k[0],protocol=k[1],steps=row['steps'],vs=mode,
                    delta_fid=row['fid']-control['fid'],latency_ratio=row['ms_per_image']/control['ms_per_image'],
                    inference_ratio=row['gflops']/control['gflops']))
    if same_steps:
        table(out/'same_steps.csv',same_steps)
    for r in means.values():
        peers = [x for x in means.values() if (x['metric'],x['protocol'])==(r['metric'],r['protocol'])
                 and x['mode']!='wrong']
        r['pareto_latency'] = r['mode']!='wrong' and not any(
            x['ms_per_image']<=r['ms_per_image'] and x['fid']<r['fid'] for x in peers)
    table(out/'summary.csv',list(means.values()))
    table(out/'contrasts.csv',comparisons)
    costs = []
    for arm in ('baseline','class'):
        selected = [r for r in rows if r['arm']==arm]
        g = next(r for r in selected if r['metric']=='gFID')
        # Fixed and joint policies can reuse the exact same evaluation.
        unique = {(r['phase'],r['metric'],r['budget'],r['mode'],r['generator_cfg'],
                   r['decoder_cfg'],r['seed']):r for r in selected}
        costs.append(dict(arm=arm,**{k:g[k] for k in ('tokenizer_pf','cache_pf','dit_pf','train_pf',
                    'tokenizer_seconds','dit_seconds','train_seconds','params')},
                    benchmark_model_pf=sum(r['gflops']*r['n']/1e6 for r in unique.values()),
                    benchmark_seconds=sum(r['eval_seconds'] for r in unique.values())))
    table(out/'costs.csv',costs)
    lines = ['# DiTo class conditioning', '',
             'Means over fresh sampling seeds. Lower FID is better. Negative deltas favor the class arm.',
             'Check contrasts.csv for actual FLOP ratios and paired differences. Latency excludes feature extraction.',
             '', '| Metric | Protocol | Decoder NFE | Mode | Gen CFG | Decoder CFG | FID | Δ vs baseline | PSNR | GF/image | ms/image | Train PF |',
             '|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,r in sorted(means.items()):
        psnr = f"{r['psnr']:.2f}" if 'psnr' in r else '—'
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {r['generator_cfg'] or '—'} | {r['decoder_cfg']} | "
                     f"{r['fid']:.3f} | {r['delta_vs_baseline']:+.3f} | {psnr} | {r['gflops']:.1f} | "
                     f"{r['ms_per_image']:.2f} | {r['train_pf']:.1f} |")
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--updates',type=int,required=True)
    p.add_argument('--select',type=int,default=2000)
    p.add_argument('--final',type=int,default=10000)
    p.add_argument('--batch',type=int,default=50)
    p.add_argument('--seeds',type=int,nargs='+',default=[101,102])
    p.add_argument('--scales',type=float,nargs='+',default=[1.5,2.,3.,5.])
    p.add_argument('--generator-scales',type=float,nargs='+',default=[2.,4.,7.])
    p.add_argument('--fixed',type=float,default=4.)
    p.add_argument('--budgets',type=int,nargs='+',default=[50,100])
    p.add_argument('--device',default='cuda')
    p.add_argument('--eager',action='store_true')
    a = p.parse_args()
    if (a.fixed not in a.generator_scales or min(a.seeds)<=0 or len(set(a.seeds))!=len(a.seeds)
        or any(x<=1 or not math.isfinite(x) for x in a.scales+a.generator_scales)
        or any(b<2 or b%2 for b in a.budgets)):
        p.error('Use positive distinct test seeds, guided scales >1, fixed generator CFG in grid and even budgets')
    run(a)


if __name__=='__main__':
    main()
