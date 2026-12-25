"""
Reconstruction quality of a latent pipeline: FID of VAE reconstructions (rFID), measured exactly like the generated-sample
FID of train_jit.py / train_latent.py (same Inception extractor, same reference stats, uint8 rounding), on held-out images
with balanced classes (num_images / classes per class, the same count as FID-10k).

  real      FID-{n} of the held-out images themselves: a finite-sample reference (FID-10k of perfect
            samples against full-train stats is not 0)
  recon     FID-{n} of their reconstructions decode(encode(x)) from the stored latents (prepare_latents.py, unflipped
            copy): reconstruction and generation FID are separate measurements with no ordering guarantee
Writes {latent_dir}/rfid.json.

$ python latent_rfid.py --data_dir=/data/in1k_128
$ python latent_rfid.py --data_dir=/data/in1k_128 --vae=mar-kl16          # MAR's ImageNet-only KL-16
"""

import os
import json
import argparse

import numpy as np
import torch

from data_jit import MemmapImages
from fid import InceptionMetrics, load_ref_stats, frechet_distance, to_uint8
from util.progress import bar

parser = argparse.ArgumentParser()
parser.add_argument('--data_dir', type=str, required=True, help='prepared pixel dataset (reference stats, val/ split)')
parser.add_argument('--vae', type=str, default='stabilityai/sd-vae-ft-ema', help="latent_vae.py's names, e.g. 'mar-kl16'")
parser.add_argument('--latent_dir', type=str, default='', help='default: {data_dir}/latents_{latent_vae.SHORT[vae]}')
parser.add_argument('--num_images', type=int, default=10000)
parser.add_argument('--batch_size', type=int, default=250)
parser.add_argument('--device', type=str, default='cuda')
parser.add_argument('--real_only', action='store_true', help='only the real held-out images\' FID: {data_dir}/fid_real_{n}k.json')
parser.add_argument('--class_cfg', type=float, default=1., help='DiTo decoder only. 0 uses the null class')
parser.add_argument('--decode_steps', type=int, default=0, help='DiTo Euler steps. 0 uses checkpoint default')
args = parser.parse_args()
tag = '' if args.num_images == 10000 else f'_{args.num_images // 1000}k' # rfid.json (10K) or rfid_2k.json etc.

if args.real_only: # the real-image reference at this sample count: balanced held-out images vs the training reference stats, no tokenizer
    val = MemmapImages(os.path.join(args.data_dir, 'val'))
    labels = np.asarray(val.labels); classes = int(labels.max()) + 1; per = args.num_images // classes
    idx = np.sort(np.concatenate([np.flatnonzero(labels == c)[:per] for c in range(classes)]))
    ref_path = os.path.join(args.data_dir, 'fid_stats_jit.npz')
    ref_stats = load_ref_stats(ref_path if os.path.exists(ref_path) else os.path.join(args.data_dir, 'fid_stats.npz'))
    metrics = InceptionMetrics(args.device)
    feats = []
    for s in bar(range(0, len(idx), args.batch_size), f'real held-out features ({len(idx)} images)'):
        x_u8, _ = val.get(idx[s:s + args.batch_size])
        feats.append(metrics.features(torch.from_numpy(x_u8).to(args.device).permute(0, 3, 1, 2))[0])
    fid = frechet_distance(torch.cat(feats), ref_stats, args.device)
    path = os.path.join(args.data_dir, f'fid_real_{args.num_images // 1000}k.json')
    json.dump({'num_images': len(idx), 'fid_real': fid, 'ref_stats': ref_path}, open(path, 'w'), indent=2)
    print(f'FID-{len(idx) / 1000:g}k of real held-out images: {fid:.2f}; wrote {path}')
    raise SystemExit

from latent_vae import short_of
latent_dir = args.latent_dir or os.path.join(args.data_dir, 'latents_' + short_of(args.vae))
lmeta = json.load(open(os.path.join(latent_dir, 'meta.json')))
val = MemmapImages(os.path.join(args.data_dir, 'val'))
z_all = np.load(os.path.join(latent_dir, 'val', 'latents.npy'), mmap_mode='r') # [N, 2 flips, C, H, W]
assert len(z_all) == len(val), f'{len(z_all)} latents vs {len(val)} val images'

# balanced classes: the first num_images / classes images of every class (sorted index order)
labels = np.asarray(val.labels)
classes = int(labels.max()) + 1
per = args.num_images // classes
assert per >= 1 and per * classes == args.num_images, f'num_images must be a multiple of the class count ({classes})'
idx = np.sort(np.concatenate([np.flatnonzero(labels == c)[:per] for c in range(classes)]))
assert len(idx) == args.num_images, f'some class has fewer than {per} held-out images'

ref_path = os.path.join(args.data_dir, 'fid_stats_jit.npz')
ref_path = ref_path if os.path.exists(ref_path) else os.path.join(args.data_dir, 'fid_stats.npz')
ref_stats = load_ref_stats(ref_path)
metrics = InceptionMetrics(args.device)
from latent_vae import load_vae
vae = load_vae(lmeta['vae'], args.device)
conditional = getattr(vae, 'dito_classes', 0)
if conditional and (conditional != classes or vae.dito_index != val.meta.get('imagenet_index')):
    raise ValueError('Checkpoint and validation class mappings differ')
if args.class_cfg != 1 and not conditional or args.decode_steps and not hasattr(vae, 'dito_record'):
    raise ValueError('Decoder overrides need a compatible DiTo checkpoint')
if args.decode_steps < 0 or not np.isfinite(args.class_cfg) or args.class_cfg < 0:
    raise ValueError('Invalid DiTo decoder settings')
if hasattr(vae, 'compile_for_inference'):
    vae.compile_for_inference() # DiTo: the 50-step decode dominates this script

feats = {'real': [], 'recon': []}
mse = 0.0
for s in bar(range(0, len(idx), args.batch_size), f'real + reconstructed features ({len(idx)} images)'):
    b = idx[s:s + args.batch_size]
    x_u8, _ = val.get(b)
    x_u8 = torch.from_numpy(x_u8).to(args.device).permute(0, 3, 1, 2) # [B, 3, R, R] uint8
    z = torch.from_numpy(np.asarray(z_all[b, 0]).astype(np.float32)).to(args.device)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled='cuda' in args.device):
        kwargs = dict(n_steps=args.decode_steps) if args.decode_steps else {}
        if conditional:
            kwargs.update(labels=torch.as_tensor(labels[b], device=args.device), class_cfg=args.class_cfg)
        rec = vae.decode_img(z / lmeta['scale'], **kwargs).float().clamp(-1, 1)
    rec_u8 = to_uint8(rec)
    mse += (rec_u8.float() - x_u8.float()).div(127.5).pow(2).mean().item() * len(b)
    feats['real'].append(metrics.features(x_u8)[0])
    feats['recon'].append(metrics.features(rec_u8)[0])

res = {k: frechet_distance(torch.cat(v), ref_stats, args.device) for k, v in feats.items()}
psnr = 10 * np.log10(4.0 / (mse / len(idx))) # images in [-1, 1]: peak-to-peak 2
out = {'num_images': len(idx), 'ref_stats': ref_path, 'vae': lmeta['vae'], 'fid_real': res['real'], 'rfid': res['recon'], 'psnr': psnr}
if hasattr(vae, 'dito_record'):
    out.update(class_cfg=args.class_cfg if conditional else None, steps=args.decode_steps or vae.render_n_steps)
    if args.decode_steps or args.class_cfg != 1:
        tag += f"_steps{out['steps']}_cfg{args.class_cfg:g}"
with open(os.path.join(latent_dir, f'rfid{tag}.json'), 'w') as f:
    json.dump(out, f, indent=2)
print(f"FID-{len(idx) / 1000:g}k vs {os.path.basename(ref_path)}: real held-out images {res['real']:.2f}, "
      f"VAE reconstructions {res['recon']:.2f}; reconstruction PSNR {psnr:.2f} dB\nwrote {os.path.join(latent_dir, f'rfid{tag}.json')}")
