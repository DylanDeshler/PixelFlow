"""
Trains a DiTo tokenizer (dito_model.py: the paper's f8c4 diffusion autoencoder, from the official code) on a prepared pixel
dataset, for the pixels-vs-latents allocation study. The objective, prediction target, latent LayerNorm, noise
synchronization and decoder sampler follow the paper. --class_cond=True adds a label to the decoder time embedding,
with independent --class_drop_prob=0.1. The encoder always takes images alone.
  data       the study's 128px center crops with random horizontal flips (data_jit.MemmapImages), optionally a nested class-
             stratified subset (--train_frac, subsets.py), so a tokenizer is trained on exactly its generator's images
  optimizer  Muon (match_rms_adamw) on the hidden conv filters and linear weights of encoder and decoder, AdamW on the rest:
             the first and last conv of each network, the 1x1 latent conv, the time embedding, norms and biases (Muon's
             guidance: input / output layers and gains on AdamW). --lr is the shared peak lr, --aux_lr_mult scales AdamW's.
             The paper: AdamW 1e-4, batch 64, no EMA (kept: batch 64; added: post-hoc EMA, --phema_stds)
  schedule   linear warm-up over --warmup_updates, then constant; run length by --max_updates (or converged by rFID)
Evaluation every --eval_every updates on balanced held-out images: rFID (reconstructions decoded with the paper's 50 Euler
steps, against the training-set reference stats, as latent_rfid.py), PSNR and the decoder's loss; a checkpoint is kept at
every eval (ckpt_{iter}.pt: the tokenizer investment axis) and ckpt.pt is refreshed for resuming. The training compute so far
(updates x batch x 3 x (encoder + UNet forward), measured) is logged and stored in every checkpoint (train_pflops), which
latent pipelines read as the tokenizer's cost.

$ python train_dito.py --data_dir=/data/in1k_128 --size=B                       # full data, DiTo-B
$ python train_dito.py --data_dir=/data/in1k_128 --size=S --train_frac=0.125     # DiTo-S on N/8
"""

import os
import sys
import json
import math
import time
import copy
from contextlib import nullcontext

import numpy as np
import torch
import warnings
warnings.filterwarnings('ignore', message=r'.*upsample_nearest is deprecated.*')

from data_jit import MemmapImages, EpochSampler
from dito_model import DiTo
from muon import Muon, CombinedOptimizer
from fid import InceptionMetrics, load_ref_stats, frechet_distance, to_uint8
from util.progress import bar

sys.stdout.reconfigure(line_buffering=True)

# -----------------------------------------------------------------------------
data_dir = ''
runs_root = 'runs'
out_dir = '' # default {runs_root}/{dataset}/dito-{size}/{changes}
init_from = 'scratch' # or 'resume'
size = 'B' # 'B' (paper), 'L' (paper), 'S' (half of B's UNet channels with the paper's encoder; not in the paper)
class_cond = False
class_drop_prob = 0.1
data_workers = 0  # positive enables the shared pinned prefetcher
data_prefetch = 3
train_frac = 1.0
batch_size = 64 # the paper's
gradient_accumulation_steps = 1
optimizer_type = 'muon' # 'muon' (study) or 'adamw' (the paper's: lr 1e-4, betas (0.9, 0.999), weight decay 0.01)
lr = 1e-4
aux_lr_mult = 1.0
weight_decay = 0.01 # the paper's AdamW weight decay (AdamW groups except norms / biases; Muon's decoupled decay)
beta1 = 0.9
beta2 = 0.999
muon_momentum = 0.95
warmup_updates = 500
max_updates = 100000
zaug_p = 0.1 # noise synchronization probability (the paper's noise-sync configs)
# evaluation
eval_every = 10000 # updates (0 = no evals, e.g. CPU smoke tests; the final checkpoint is still kept)
phema_stds = '0.05,0.10' # post-hoc EMA (EDM2, phema.py), not in the paper: power-function EMAs of all tokenizer weights; each eval
                         # scores every one, the rFID curve takes the best, and the kept ckpt_{iter}.pt holds that EMA's weights
                         # (encoder + decoder, so latents and decoding use it); bf16 snapshots at every eval for other sigma_rel.
                         # '' = off (the paper: no EMA)
resume_every = 1000 # updates between refreshes of the resume checkpoint ckpt.pt (~9 min for DiTo-S at batch 64), so an interruption
                    # loses at most this much; the kept ckpt_{iter}.pt (the investment axis) are still written only at evals
eval_images = 5000 # rFID@5K as the paper (balanced classes; multiple of the class count)
decode_steps = 50 # the paper's Euler steps
converge_tol = 0.0 # > 0: stop when rFID improved by < this over the last third of training (jit_common.converged), as the generators
converge_patience = 2
converge_min_updates = 20000
settle_tol = 0.0 # > 0 (an lr candidate): stop once the predicted rFID at settle_target_updates (predict_fid on the rFID curve)
                 # changed < settle_tol between consecutive evals settle_patience times, after settle_min_updates; or at settle_max_updates
settle_target_updates = 300000
settle_patience = 2
settle_min_updates = 30000
settle_max_updates = 100000
settle_kill = 0.0 # > 0 (an lr candidate): also stop once the predicted rFID at settle_target_updates exceeds this, after
                  # settle_min_updates (the study passes KILL x the best finished candidate's prediction: clearly worse, move on)
log_interval = 100
seed = 0
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float32'
compile = True
# -----------------------------------------------------------------------------
config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
_defaults = {k: globals()[k] for k in config_keys}
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configurator.py')).read())
config = {k: globals()[k] for k in config_keys}
# -----------------------------------------------------------------------------

assert data_dir, 'pass --data_dir'
torch.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = 'cuda' if 'cuda' in device else 'cpu'
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16}[dtype]
ctx = nullcontext() if (device_type == 'cpu' or dtype == 'float32') else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

data = MemmapImages(data_dir)
val = MemmapImages(os.path.join(data_dir, 'val'))
img_size = data.img_size
dataset = os.path.basename(os.path.normpath(data_dir))
if not out_dir:
    keep = ('train_frac', 'optimizer_type', 'lr', 'aux_lr_mult', 'weight_decay', 'warmup_updates', 'zaug_p', 'batch_size', 'class_cond', 'class_drop_prob')
    changed = [f'{k}{config[k]:g}' if isinstance(config[k], float) else f'{k}{config[k]}' for k in keep if config[k] != _defaults[k]]
    out_dir = os.path.join(runs_root, dataset, f'dito-{size}', '_'.join(changed) or 'base')
os.makedirs(out_dir, exist_ok=True)
print(f"data: {data_dir} ({img_size}px)\nrun:  {out_dir}")

train_rows = None
if train_frac < 1:
    from subsets import subset_rows
    train_rows = subset_rows(data_dir, data.labels, train_frac)
    print(f"training subset: {train_frac:g} of the data, {len(train_rows):,} images (nested, class-stratified: {data_dir}/subsets/)")
sampler = EpochSampler(len(data), batch_size, seed=seed, indices=train_rows)

if batch_size > sampler.n or gradient_accumulation_steps <= 0 or batch_size % gradient_accumulation_steps:
    raise ValueError("Need a full batch divisible by gradient_accumulation_steps")
num_classes = data.num_classes if class_cond else 0
if class_cond:
    if num_classes <= 0 or val.num_classes != num_classes:
        raise ValueError("Inconsistent class counts")
    for key in ('imagenet_index', 'classes'):
        if key in data.meta and key in val.meta and data.meta[key] != val.meta[key]:
            raise ValueError(f"Train and validation disagree on {key}")
    for split in (data, val):
        if split.labels.shape != (len(split),) or split.labels.min() < 0 or split.labels.max() >= num_classes:
            raise ValueError("Invalid dataset labels")
conditioning = dict(num_classes=num_classes, class_drop_prob=class_drop_prob)
model = DiTo(size, img_size=img_size, zaug_p=zaug_p, **conditioning).to(device)
if class_cond:
    model.class_generator = torch.Generator(device=device).manual_seed(seed ^ 0xD170)
n_enc = sum(p.numel() for p in model.encoder.parameters())
n_dec = sum(p.numel() for p in model.renderer.parameters())

# measured compute (FLOP counter, one image; FLOPs = 2 x multiply-adds)
from torch.utils.flop_counter import FlopCounterMode
def _flops(fn):
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9
_x = torch.zeros(1, 3, img_size, img_size, device=device)
_z = torch.zeros(1, *model.z_shape, device=device)
enc_gflops = _flops(lambda: model.encode(_x))
_y = torch.zeros(1, device=device, dtype=torch.long) if class_cond else None
unet_gflops = _flops(lambda: model.renderer(_x, t=torch.full((1,), 500.0, device=device), z_dec=_z, labels=_y))
train_gflops = 3 * (enc_gflops + unet_gflops) # per training image (forward + backward ~ 3x forward)
decode_gflops = decode_steps * unet_gflops
print(f"DiTo-{size}: encoder {n_enc / 1e6:.1f}M, decoder UNet {n_dec / 1e6:.1f}M params; latent {model.z_shape}; "
      f"per image: encode {enc_gflops:.1f} GF, UNet forward {unet_gflops:.1f} GF -> training {train_gflops:.0f} GF, "
      f"{decode_steps}-step decode {decode_gflops:.0f} GF")

# optimizer groups
aux_names = ('encoder.0.conv_in.', 'encoder.0.conv_out.', 'encoder.1.', 'renderer.embed_image.', 'renderer.output.', 'renderer.embed_time.', 'renderer.embed_class.')
muon_params, decay, no_decay = [], [], []
for n, p in model.named_parameters():
    if optimizer_type == 'muon' and p.ndim >= 2 and not n.startswith(aux_names):
        muon_params.append(p)
    elif p.ndim == 1 or n.endswith('.bias'):
        no_decay.append(p)
    else:
        decay.append(p)
aux_lr = lr * (aux_lr_mult if optimizer_type == 'muon' else 1.0)
adamw = torch.optim.AdamW([{'params': no_decay, 'weight_decay': 0.0, 'peak_lr': aux_lr, 'lr': aux_lr},
                           {'params': decay, 'weight_decay': weight_decay, 'peak_lr': aux_lr, 'lr': aux_lr}],
                          lr=aux_lr, betas=(beta1, beta2), fused=device_type == 'cuda')
if optimizer_type == 'muon':
    muon = Muon([{'params': muon_params, 'peak_lr': lr}], lr=lr, momentum=muon_momentum, weight_decay=weight_decay, adjust_lr='match_rms_adamw')
    optimizer = CombinedOptimizer([muon, adamw])
    print(f"optimizer: Muon on {len(muon_params)} hidden conv / linear weights ({sum(p.numel() for p in muon_params) / 1e6:.1f}M params, lr {lr:.2e}), "
          f"AdamW on the rest ({sum(p.numel() for p in no_decay + decay) / 1e6:.1f}M params, lr {aux_lr:.2e})")
else:
    optimizer = adamw
    print(f"optimizer: AdamW lr {lr:.2e} (the paper's)")

from phema import PowerEMA
phema = PowerEMA(model.parameters(), [float(x) for x in phema_stds.split(',')]) if phema_stds else None
_pnames = [n for n, _ in model.named_parameters()]
best_std = phema.stds[-1] if phema else None # the EMA the kept checkpoints hold (re-chosen at every eval)
print(f"post-hoc EMA: sigma_rel {phema.stds} (each scored at every eval)" if phema else "post-hoc EMA: off")
print(f"checkpoints: resume point ckpt.pt every {resume_every} updates" + (f"; kept ckpt_<update>.pt + EMA snapshots every {eval_every} (evals)" if eval_every > 0 else ''))

iter_num, train_seconds, fid_hist = 0, 0.0, []
overhead_seconds = 0.0
if init_from == 'resume':
    ck = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device, weights_only=False)
    prior = ck.get('config', {})
    if ck.get('num_classes', 0) != num_classes or (class_cond and ck.get('class_drop_prob') != class_drop_prob):
        raise ValueError("Resume conditioning mismatch")
    for key in ('size', 'optimizer_type', 'batch_size', 'gradient_accumulation_steps', 'seed', 'train_frac', 'zaug_p'):
        if key in prior and prior[key] != config[key]:
            raise ValueError(f"Resume mismatch for {key}")
    if ck.get('train_images', sampler.n) != sampler.n or ck.get('img_size', img_size) != img_size:
        raise ValueError("Resume dataset mismatch")
    if class_cond and (ck.get('imagenet_index') != data.meta.get('imagenet_index') or 'sampler' not in ck):
        raise ValueError("Resume class mapping or sampler mismatch")
    if bool(ck.get('phema')) != bool(phema):
        raise ValueError("Resume EMA mismatch")
    overhead_seconds = ck.get('overhead_seconds', 0.0)
    # A checkpoint cannot include the duration of its own write. Recover that
    # measurement from the matching log entry when the write completed cleanly.
    log_path = os.path.join(out_dir, 'train_log.jsonl')
    if os.path.isfile(log_path):
        with open(log_path) as log:
            for line in log:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue  # interruption during append
                if row.get('iter') == ck['iter_num'] and row.get('train_seconds') == ck.get('train_seconds'):
                    overhead_seconds = row.get('overhead_seconds', overhead_seconds)
    if 'cpu_rng' in ck:
        torch.set_rng_state(ck['cpu_rng'].cpu())
        if device_type == 'cuda':
            torch.cuda.set_rng_state(ck['device_rng'].cpu(), device)
    if class_cond:
        model.class_generator.set_state(ck['class_rng'].cpu())
    model.load_state_dict(ck['model'])
    optimizer.load_state_dict(ck['optimizer'])
    iter_num, train_seconds, fid_hist = ck['iter_num'], ck.get('train_seconds', 0.0), ck.get('fid_hist', [])
    if phema is not None:
        phema.load_state(ck['phema'], device)
        best_std = ck.get('best_std', best_std)
    if 'sampler' in ck: # exact data-order position
        sm = ck['sampler']
        sampler.epoch, sampler.pos, sampler.perm = sm['epoch'], sm['pos'], np.asarray(sm['perm'])
        sampler.rng.bit_generator.state = sm['rng']
    else: # older checkpoints: the epoch count only
        sampler.epoch = iter_num * batch_size // sampler.n
    print(f"resumed at update {iter_num}" + (f" (epoch {sampler.epoch}, position {sampler.pos:,})" if 'sampler' in ck else ''))
    del ck

with open(os.path.join(out_dir, 'config.json'), 'w') as f:
    json.dump({**config, 'resolved': {**conditioning, 'size': size, 'img_size': img_size, 'z_shape': list(model.z_shape), 'encoder_params': n_enc,
                                       'decoder_params': n_dec, 'encode_gflops': enc_gflops, 'unet_gflops': unet_gflops,
                                       'train_gflops_per_image': train_gflops, 'decode_gflops': decode_gflops,
                                       'decode_steps': decode_steps, 'train_images': sampler.n, 'out_dir': out_dir}}, f, indent=2)

if compile and device_type == 'cuda': # in place, so checkpoint keys stay the plain module's
    model.encoder.compile()
    model.renderer.compile()

# held-out evaluation set: balanced classes, the first eval_images / classes images of each
labels = np.asarray(val.labels)
C = int(labels.max()) + 1
per = eval_images // C
eval_idx = np.sort(np.concatenate([np.flatnonzero(labels == c)[:per] for c in range(C)]))
ref_path = os.path.join(data_dir, 'fid_stats_jit.npz')
ref_path = ref_path if os.path.exists(ref_path) else os.path.join(data_dir, 'fid_stats.npz')
ref_stats = load_ref_stats(ref_path) if eval_every > 0 else None
metrics = None # loaded at the first eval

def batch_pixels(images_u8):
    return torch.from_numpy(np.asarray(images_u8)).to(device).permute(0, 3, 1, 2).float().div_(127.5).sub_(1)

def evaluate():
    global metrics
    # Inception initialization and validation loss must not advance training RNGs.
    devices = [_x.device.index] if device_type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        metrics = metrics or InceptionMetrics(device)
        torch.random.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.default_generators[devices[0]].manual_seed(seed)
        return evaluate_once()

@torch.no_grad()
def evaluate_once():
    model.eval()
    feats, mse, losses = [], 0.0, []
    g = torch.Generator(device=device).manual_seed(seed)
    for s in bar(range(0, len(eval_idx), 100), f'rFID-{len(eval_idx) / 1000:g}k: encode + {decode_steps}-step decode'):
        rows = eval_idx[s:s + 100]
        x = batch_pixels(val.images[rows])
        y = torch.as_tensor(labels[rows], device=device) if class_cond else None
        with ctx:
            z = model.encode(x)
            rec = model.decode(z, labels=y, class_cfg=1.0, n_steps=decode_steps, noise=torch.randn(x.shape, generator=g, device=device)).float().clamp(-1, 1)
            losses.append(model.loss(x, y)[1].sum().item())
        mse += ((rec - x) / 2).pow(2).mean(dim=(1, 2, 3)).sum().item()
        feats.append(metrics.features(to_uint8(rec))[0])
    model.train()
    rfid = frechet_distance(torch.cat(feats), ref_stats, device)
    psnr = 10 * math.log10(1 / (mse / len(eval_idx)))
    return {'rfid': rfid, 'psnr': psnr, 'val_loss': sum(losses) / len(eval_idx)}

def ema_state_dict(std):
    # the model's state dict with the parameters of the power EMA at sigma_rel std (buffers: the live model's)
    sd = dict(model.state_dict())
    sd.update(dict(zip(_pnames, phema.emas[phema.stds.index(std)])))
    return sd

def save_snapshots():
    # bf16 power-EMA snapshots (phema.reconstruct rebuilds any sigma_rel at a snapshot step from these)
    d = os.path.join(out_dir, 'phema')
    os.makedirs(d, exist_ok=True)
    for std, ema in zip(phema.stds, phema.emas):
        path = os.path.join(d, f'phema-{iter_num:08d}-{std:.3f}.pt')
        torch.save({**conditioning, 't': iter_num, 'std': std, 'params': _pnames, 'model': {n: e.detach().to('cpu', torch.bfloat16) for n, e in zip(_pnames, ema)}},
                   path + '.tmp')
        os.replace(path + '.tmp', path)

def save(kept):
    state = {**conditioning, 'class_cond': class_cond, 'imagenet_index': data.meta.get('imagenet_index'),
             'overhead_seconds': overhead_seconds, 'unet_gflops': unet_gflops, 'model': model.state_dict(), 'iter_num': iter_num, 'train_seconds': train_seconds, 'fid_hist': fid_hist, 'config': config,
             'size': size, 'img_size': img_size, 'zaug_p': zaug_p, 'decode_steps': decode_steps,
             'train_pflops': iter_num * batch_size * train_gflops / 1e6, 'train_gflops_per_image': train_gflops,
             'encode_gflops': enc_gflops, 'decode_gflops': decode_gflops, 'encoder_params': n_enc, 'decoder_params': n_dec,
             'train_images': sampler.n, 'train_frac': train_frac,
             # the data order's exact position, so a resume continues the epoch instead of replaying the first shuffle
             'sampler': {'epoch': sampler.epoch, 'pos': sampler.pos, 'perm': sampler.perm, 'rng': sampler.rng.bit_generator.state}}
    if kept: # the tokenizer at this investment (no optimizer or sampler state), for prepare_latents / latent_vae ('dito:<path>'):
             # with the post-hoc EMA on, 'model' is the best-rFID EMA's weights
        kst = {k: v for k, v in state.items() if k != 'sampler'}
        if phema is not None:
            kst.update({'model': ema_state_dict(best_std), 'ema_std': best_std})
        path = os.path.join(out_dir, f'ckpt_{iter_num}.pt')
        torch.save(kst, path + '.tmp')
        os.replace(path + '.tmp', path)
    if phema is not None:
        state.update({'phema': phema.state(), 'best_std': best_std})
    state['cpu_rng'] = torch.get_rng_state()
    if device_type == 'cuda':
        state['device_rng'] = torch.cuda.get_rng_state(device)
    if class_cond:
        state['class_rng'] = model.class_generator.get_state()
    torch.save({**state, 'optimizer': optimizer.state_dict()}, os.path.join(out_dir, 'ckpt.pt.tmp'))
    os.replace(os.path.join(out_dir, 'ckpt.pt.tmp'), os.path.join(out_dir, 'ckpt.pt'))

from jit_common import converged
model.train()

def wall_time():
    if device_type == 'cuda':
        torch.cuda.synchronize(device)
    return time.perf_counter()

# Only the foreground sampler records consumption, including across epoch boundaries.
prefetcher = None
if data_workers > 0 and not hasattr(os, 'preadv'):
    print("os.preadv unavailable, using synchronous data reads")
elif data_workers > 0 and iter_num < max_updates:
    from data_jit import Prefetcher
    prefetcher = Prefetcher(data, copy.deepcopy(sampler), device, workers=data_workers, depth=data_prefetch)

last_iter = iter_num
t_last = wall_time()
while iter_num < max_updates:
    scale = min(1.0, iter_num / warmup_updates) if warmup_updates > 0 else 1.0
    for opt in (optimizer.optimizers if optimizer_type == 'muon' else [optimizer]):
        for gr in opt.param_groups:
            gr['lr'] = gr['peak_lr'] * scale
    idx = sampler.next()
    if prefetcher is not None:
        x_all, y_all = prefetcher.next()
    else:
        pixels, targets = data.get(idx)
        x_all = batch_pixels(pixels)
        y_all = torch.as_tensor(targets, device=device) if class_cond else None
        flip = torch.rand(len(x_all), device=device) < 0.5
        x_all = torch.where(flip.view(-1, 1, 1, 1), x_all.flip(-1), x_all)
    tot = 0.0
    micro = batch_size // gradient_accumulation_steps
    for start in range(0, batch_size, micro):
        x = x_all[start:start + micro]
        y = y_all[start:start + micro] if class_cond else None
        with ctx:
            loss = model.loss(x, y)[0]
        (loss / gradient_accumulation_steps).backward()
        tot += loss.detach() / gradient_accumulation_steps
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if phema is not None:
        phema.update(model.parameters(), iter_num + 1) # t = optimizer steps taken, counting this one
    iter_num += 1
    final = iter_num == max_updates
    do_eval = eval_every > 0 and (final or iter_num % eval_every == 0)
    checkpoint = final or do_eval or (resume_every > 0 and iter_num % resume_every == 0)
    if not checkpoint and iter_num % log_interval:
        continue

    boundary = wall_time()
    elapsed = boundary - t_last
    train_seconds += elapsed
    rate = batch_size * (iter_num - last_iter) / elapsed
    last_iter = iter_num
    tot = tot.item()
    if not math.isfinite(tot):
        raise RuntimeError(f'loss is {tot} at update {iter_num}')
    print(f"update {iter_num}: loss {tot:.4f}, {rate:.0f} img/s, lr x{scale:.2f}")
    if do_eval:
        if phema is None:
            r = evaluate()
        else: # every tracked EMA, swapped into the model in turn; the curve takes the best
            raw = [p.detach().clone() for p in model.parameters()]
            by_std = {}
            for std, ema in zip(phema.stds, phema.emas):
                with torch.no_grad():
                    for p_, e in zip(model.parameters(), ema):
                        p_.copy_(e)
                by_std[std] = evaluate()
            with torch.no_grad():
                for p_, w in zip(model.parameters(), raw):
                    p_.copy_(w)
            del raw
            best_std = min(by_std, key=lambda k: by_std[k]['rfid'])
            r = dict(by_std[best_std], ema_std=best_std, rfid_by_ema={f'{k:g}': v['rfid'] for k, v in by_std.items()})
            print("post-hoc EMA rFID: " + ', '.join(f"sigma_rel {k:g} {v['rfid']:.2f}" for k, v in by_std.items()) + f" -> {best_std:g}")
            save_snapshots()
        fid_hist.append((iter_num, r['rfid']))
        pf = iter_num * batch_size * train_gflops / 1e6
        print(f"update {iter_num}: rFID-{len(eval_idx) / 1000:g}k {r['rfid']:.2f}, PSNR {r['psnr']:.2f} dB, val loss {r['val_loss']:.4f}; "
              f"training {pf:,.1f} PFLOPs, {train_seconds / 3600:.2f} h")
        with open(os.path.join(out_dir, 'eval_log.jsonl'), 'a') as f:
            f.write(json.dumps({'iter': iter_num, 'train_pflops': pf, 'train_seconds': train_seconds, 'train_hours': train_seconds / 3600, **r}) + '\n')
        if settle_tol > 0:
            import predict_fid
            # floor: real held-out images' FID at the eval's sample count ({data_dir}/fid_real_{n}k.json, latent_rfid.py --real_only)
            try:
                _fl = float(json.load(open(os.path.join(data_dir, f'fid_real_{len(eval_idx) // 1000}k.json')))['fid_real'])
            except (OSError, KeyError, ValueError):
                _fl = 0.0
            preds = [predict_fid.predict(fid_hist[:i], settle_target_updates, _fl) for i in range(1, len(fid_hist) + 1)]
            why = 'reached settle_max_updates' if iter_num >= settle_max_updates else \
                  ('rFID prediction settled' if iter_num >= settle_min_updates and predict_fid.settled(preds, settle_tol, settle_patience) else
                   (f'killed: predicted rFID {preds[-1]:.2f} > {settle_kill:.2f}' if settle_kill > 0 and iter_num >= settle_min_updates
                    and preds[-1] is not None and preds[-1] > settle_kill else None))
            print(f"settle check: predicted rFID at {settle_target_updates:,} updates: {preds[-1]}" + (f" -> stopping: {why}" if why else ""))
            if why:
                max_updates = iter_num
                with open(os.path.join(out_dir, 'settled.json'), 'w') as f:
                    json.dump({'iter': iter_num, 'reason': why, 'pred_rfid': preds[-1], 'preds': preds}, f, indent=1)
        if converge_tol > 0:
            conv, detail = converged(fid_hist, converge_tol, patience=converge_patience, min_iter=converge_min_updates)
            if detail:
                print(f"convergence check (rFID): {detail}" + (" -> converged, stopping" if conv else ""))
            if conv:
                max_updates = iter_num
    eval_seconds = wall_time() - boundary if do_eval else 0.0
    overhead_seconds += eval_seconds
    save_seconds = 0.0
    if checkpoint:
        start_save = wall_time()
        save(kept=do_eval or final)
        save_seconds = wall_time() - start_save
        overhead_seconds += save_seconds
        print(f"update {iter_num}: training {train_seconds:.2f}s, eval and snapshots {eval_seconds:.2f}s, checkpoint {save_seconds:.2f}s")
    with open(os.path.join(out_dir, 'train_log.jsonl'), 'a') as f:
        f.write(json.dumps(dict(iter=iter_num, loss=tot, imgs_per_sec=rate, train_hours=train_seconds / 3600,
                                train_seconds=train_seconds, eval_seconds=eval_seconds,
                                checkpoint_seconds=save_seconds, overhead_seconds=overhead_seconds)) + '\n')
    t_last = wall_time()
    overhead_seconds += t_last - boundary - eval_seconds - save_seconds
print(f"done: {out_dir} at update {iter_num}")
