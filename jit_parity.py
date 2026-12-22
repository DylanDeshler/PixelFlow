"""Differential checks for the JiT IC path. Run each precision stage in its own process."""
import argparse
import csv
import io
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from data_jit import to_model_input
from fid import frechet_distance, to_uint8
from jit_common import build_denoiser
from jit_optim import make_adamw, scheduled_lr
from parity.upstream.util import crop, lr_sched, model_util
from util.crop import center_crop_arr


def reference():
    # The pinned repo uses absolute imports. Keep the local module registry intact.
    with patch.dict(sys.modules, {'util.model_util': model_util}):
        from parity.upstream import model_jit
    with patch.dict(sys.modules, {'model_jit': model_jit}):
        from parity.upstream import denoiser
    return model_jit, denoiser


def images(size, batch, seed, device):
    rng = np.random.default_rng(seed)
    x = []
    for _ in range(batch):
        im = Image.fromarray(rng.integers(256, size=(2*size+9, 3*size, 3), dtype=np.uint8))
        ref = np.array(crop.center_crop_arr(im, size))
        np.testing.assert_array_equal(ref, np.array(center_crop_arr(im, size)))
        x.append(ref)
    raw = np.stack(x)
    upstream = torch.from_numpy(raw).permute(0, 3, 1, 2).to(device).float().div(255)*2-1
    local = to_model_input(raw, False, device)
    torch.testing.assert_close(upstream, local, rtol=0, atol=0)
    return local


def metric_check(x, device, inception):
    # Compare official PNG rounding + reload with the local in-memory path on identical images.
    pixels = to_uint8(x).cpu()
    for src, dst in zip(x.cpu(), pixels):
        buf = io.BytesIO()
        arr = np.round(np.clip(((src+1)/2).permute(1, 2, 0).numpy()*255, 0, 255)).astype(np.uint8)
        Image.fromarray(arr).save(buf, 'PNG')
        np.testing.assert_array_equal(np.asarray(Image.open(buf)), dst.permute(1, 2, 0).numpy())
    if inception:
        from fid import InceptionMetrics
        from torch_fidelity.metric_fid import fid_statistics_to_metric
        # Full feature dimension, same features, two independent FID implementations.
        m = InceptionMetrics(device)
        feats = m.features(pixels)[0]
        ref = m.features(pixels.flip(-1))[0]
        stats = lambda f: dict(mu=f.numpy().mean(0), sigma=np.cov(f.numpy(), rowvar=False))
        target = stats(ref)
        baseline = fid_statistics_to_metric(stats(feats), target, verbose=False)['frechet_inception_distance']
    else:
        # Well-conditioned toy covariance test without pretrained weights.
        f = pixels.float().flatten(1).numpy().reshape(-1, 8)/255
        feats = torch.from_numpy(f)
        target = dict(mu=np.zeros(8), sigma=np.eye(8))
        eig = np.linalg.eigvalsh(np.cov(f, rowvar=False))
        baseline = (f.mean(0)**2).sum() + ((np.sqrt(eig.clip(0))-1)**2).sum()
    local = frechet_distance(feats, target, device)
    print('FID arithmetic', baseline, local)
    if not math.isclose(local, baseline, abs_tol=2e-3, rel_tol=1e-4):
        raise ValueError('FID arithmetic mismatch')


def run(a, report):
    dev = a.device
    torch.set_num_threads(2)
    torch._dynamo.config.disable = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    refnet, refden = reference()
    tiny = a.tiny
    arch = (dict(depth=2, hidden_size=64, num_heads=1, patch_size=8, bottleneck_dim=32,
                 in_context_len=4, in_context_start=1) if tiny else
            dict(depth=12, hidden_size=768, num_heads=12, patch_size=16, bottleneck_dim=128,
                 in_context_len=32, in_context_start=4))
    size = 32 if tiny else 128
    args = SimpleNamespace(model='JiT-B/16', img_size=size, class_num=1000, attn_dropout=0.,
                           proj_dropout=0., label_drop_prob=.1, P_mean=-.8, P_std=.8, t_eps=.05,
                           noise_scale=1., ema_decay1=.9999, ema_decay2=.9996, sampling_method='heun',
                           num_sampling_steps=a.sampling_steps, cfg=3., interval_min=.1, interval_max=1.,
                           lr=.0002, warmup_epochs=5, lr_schedule='constant')
    if tiny:
        refnet.JiT_models[args.model] = lambda **kw: refnet.JiT(**arch, **kw)
    torch.manual_seed(123)
    # Only for CPU smoke tests, the reference hardcodes .cuda() for RoPE and attention bias.
    ref = refden.Denoiser(args).to(dev)
    torch.manual_seed(123)
    loc = build_denoiser('parity', size, 1000, arch=arch, cfg=args.cfg,
                         num_sampling_steps=a.sampling_steps, interval_min=.1).to(dev)
    loc.ema_warmup = False
    bf = a.stage != 'fp32'
    loc.net.set_attn_impl('sdpa' if a.stage in ('sdpa','compiled') else 'jit')
    errors = []
    def check(name, x, y, gate=False):
        if x.shape != y.shape:
            raise ValueError(name)
        x, y = x.detach().float().flatten(), y.detach().float().flatten()
        diff = y-x
        nx, ny = x.norm(), y.norm()
        vals = torch.stack((diff.abs().max(), diff.norm()/nx.clamp_min(1e-12),
                            x.dot(y)/(nx*ny).clamp_min(1e-30))).tolist()
        report.writerow([name, *vals])
        if not all(map(math.isfinite, vals)):
            raise ValueError('nonfinite '+name)
        if gate and vals[0] > (2e-3 if bf else 2e-6) and vals[1] > (.12 if bf else .0005):
            errors.append((name, vals))
    rp, lp = dict(ref.named_parameters()), dict(loc.named_parameters())
    if rp.keys()!=lp.keys() or any(rp[n].requires_grad != lp[n].requires_grad for n in rp):
        raise ValueError('parameter schema mismatch')
    for n in rp:
        check('init/'+n, rp[n], lp[n], True)
    # A fresh zero head and gates otherwise hide almost every possible backward mismatch.
    with torch.no_grad():
        for n, w in rp.items():
            if n.endswith(('adaLN_modulation.1.weight','final_layer.linear.weight')):
                w.normal_(std=.01)
    loc.load_state_dict(ref.state_dict(), strict=True)
    for m in (ref, loc):
        m.ema_params1 = [p.detach().clone() for p in m.parameters()]
        m.ema_params2 = [p.detach().clone() for p in m.parameters()]
    labels = torch.arange(a.batch, device=dev)
    x = images(size, a.batch, 123, dev)
    metric_check(x, dev, a.inception)
    def traced(m):
        traces, hooks = {}, []
        def hook(name):
            def capture(mod, ins, out):
                traces[name] = out.detach().clone()
            return capture
        for name, mod in m.net.named_modules():
            if name in ('t_embedder','y_embedder','x_embedder','final_layer') or (
                    name.startswith('blocks.') and (name.count('.')==1 or name.endswith(('.attn','.mlp')))):
                hooks.append(mod.register_forward_hook(hook(name)))
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=bf):
            t = torch.linspace(.05,.98,a.batch,device=dev)
            y = labels.clone()
            y[-1] = 1000
            traces['output'] = m.net(x, t, y)
        for h in hooks:
            h.remove()
        return traces
    rt, lt = traced(ref), traced(loc)
    for key in rt:
        check('forward/'+key, rt[key], lt[key], True)
    if a.stage == 'compiled':
        # Leave the reference eager. Compile the real local network without diagnostic hooks.
        torch._dynamo.config.disable = False
        for b in ref.net.blocks:
            b.forward = b.forward.__wrapped__.__get__(b)
        ref.net.final_layer.forward = ref.net.final_layer.forward.__wrapped__.__get__(ref.net.final_layer)
        loc.net.compile()
    params = [p for p in lp.values() if p.requires_grad]
    opt = make_adamw([p for p in params if p.ndim==1], {1.:[p for p in params if p.ndim>1]},
                     [], 1., args.lr, args.lr, 0., .9, .95, dev)
    ropt = torch.optim.AdamW(ref.parameters(), lr=args.lr, betas=(.9,.95), weight_decay=0.)
    for i in range(a.steps):
        # Exercise warmup and its boundary without spending five epochs on a diagnostic.
        it = 6254+i
        lr = scheduled_lr(it, args.lr, 1251, -1, 5, -1, 0, 'constant', 0., 65)
        assert lr == lr_sched.adjust_learning_rate(ropt, it/1251, args)
        for group in opt.param_groups:
            group['lr'] = lr
        batch = images(size, a.batch, i, dev)
        losses = []
        for m, o in ((ref,ropt),(loc,opt)):
            o.zero_grad(set_to_none=True)
            torch.manual_seed(100+i)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=bf):
                loss = m(batch, labels)
            loss.backward()
            losses.append(loss)
        check(f'loss/{i}', *losses, gate=i==0)
        if i==0 or i==a.steps-1:
            for n in rp:
                if rp[n].grad is None and lp[n].grad is None:
                    continue
                check(f'grad/{i}/{n}', rp[n].grad, lp[n].grad, gate=i==0)
        if i==0:
            before = {n:w.detach().clone() for n,w in rp.items()}
        ropt.step()
        opt.step()
        ref.update_ema()
        loc.update_ema(i)
        if i==0:
            for n in rp:
                check('update/'+n, rp[n]-before[n], lp[n]-before[n], gate=not bf)
            del before
    for n in rp:
        check('end/'+n, rp[n], lp[n])
    # Independently verify the EMA update with identical inputs, avoiding drift from the two trajectories.
    with torch.no_grad():
        for j in (1,2):
            decay = getattr(loc, f'ema_decay{j}')
            u = getattr(loc,f'ema_params{j}')
            expected = [w.mul(decay).add(p, alpha=1-decay) for w,p in zip(u,loc.parameters())]
            if j==1:
                expected1 = expected
        loc.update_ema(a.steps)
        for j, target in ((1,expected1),(2,expected)):
            for n, x, y in zip(lp, target, getattr(loc,f'ema_params{j}')):
                check(f'ema_formula{j}/'+n,x,y,True)
        ref.update_ema()
    for j in (1,2):
        for (n,_), u, v in zip(rp.items(),getattr(ref,f'ema_params{j}'),getattr(loc,f'ema_params{j}')):
            check(f'ema{j}/'+n, u, v)
    # Hold weights fixed between samplers. Record the input of every predictor and corrector.
    loc.load_state_dict(ref.state_dict())
    def sample(m):
        path = []
        step = m._forward_sample
        def capture(z,t,y):
            path.append(z.detach().clone())
            return step(z,t,y)
        m._forward_sample = capture
        m.eval()
        torch.manual_seed(71)
        with torch.no_grad(), torch.autocast(dev,dtype=torch.bfloat16,enabled=bf):
            path.append(m.generate(labels))
        return path
    r,l = sample(ref),sample(loc)
    if len(r)!=len(l) or len(l)!=2*a.sampling_steps:
        raise ValueError('NFE mismatch')
    for i,(u,v) in enumerate(zip(r,l)):
        check(f'path/{i}',u,v,gate=not bf)
    print('stage',a.stage,'final loss',*[float(z.detach()) for z in losses],
          'final sample RMS difference',float((r[-1]-l[-1]).square().mean().sqrt()))
    if errors:
        raise ValueError(f'{len(errors)} mismatches, first five {errors[:5]}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tiny',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--stage',choices=['fp32','bf16','sdpa','compiled'],default='fp32')
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--steps',type=int,default=100)
    p.add_argument('--sampling-steps',type=int,default=50)
    p.add_argument('--inception',action='store_true')
    p.add_argument('--report',type=Path,required=True)
    a=p.parse_args()
    if not (2<=a.batch<=1000 and a.steps>0 and a.sampling_steps>=2):
        p.error('invalid batch, training steps or sampling steps')
    a.report.parent.mkdir(parents=True, exist_ok=True)
    from contextlib import nullcontext
    with a.report.open('w') as f, (patch.object(torch.Tensor,'cuda',lambda t:t) if a.device=='cpu' else nullcontext()):
        report=csv.writer(f)
        report.writerow(['component','max_abs','relative_l2','cosine'])
        run(a,report)
