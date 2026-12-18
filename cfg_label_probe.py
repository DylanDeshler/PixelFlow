"""Compare true, null and randomly incorrect labels on the same noised validation inputs.

Run in the ed54bb6 training checkout with the matching model code, e.g.
python cfg_label_probe.py runs/study/runs/b_pixel/ckpt_{25020,43785,68805,125100}.pt --std .02 > labels.csv

Output is velocity-space error for JiT x prediction, with the training clamp.
The wrong-label arm measures label dependence, not an alternative null estimator.
"""
import argparse
import csv
from pathlib import Path
import sys


def summarize(cond, null, wrong, gap2, wrong_gap2, advantage_se):
    from math import sqrt
    return dict(cond_mse=cond, null_mse=null, wrong_mse=wrong,
                null_minus_cond=null-cond, paired_se=advantage_se,
                wrong_minus_cond=wrong-cond, cfg_rms=sqrt(gap2),
                class_swap_rms=sqrt(wrong_gap2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoints', nargs='+', type=Path)
    p.add_argument('--data', type=Path, default=Path('/data/in1k_128/val'))
    p.add_argument('--std', type=float, default=.02, help='0 uses the saved EMA1')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--n', type=int, default=4096)
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    import numpy as np
    import torch
    from data_jit import MemmapImages, to_model_input
    from jit_common import load_denoiser
    from phema import reconstruct

    data = MemmapImages(str(args.data))
    if not 2 <= args.n <= len(data) or args.batch < 1 or args.std < 0:
        p.error('check n, batch and std')
    idx = np.sort(np.random.default_rng(args.seed).choice(len(data), args.n, replace=False))
    times = (.05, .1, .15, .2, .25, .3, .4, .5, .65, .8, .9, .96)
    writer = csv.writer(sys.stdout)
    writer.writerow(['checkpoint', 'step', 'std', 'seed', 'n', 't', *summarize(*([0]*6))])

    @torch.inference_mode()
    def probe(path):
        from contextlib import redirect_stdout
        with redirect_stdout(sys.stderr):
            model, meta = load_denoiser(str(path), 1, args.device)
        step = int(meta['iter_num'])
        scale = (meta['denoiser_args'].get('arch') or {}).get('t_scale', 1.)
        if getattr(model.net.t_embedder, 't_scale', 1.) != scale:
            raise ValueError('Use matching model code for this checkpoint')
        assert model.num_classes == data.num_classes and model.img_size == data.img_size
        if args.std:
            state = reconstruct(str(path.parent / 'phema'), step, args.std)
            for name, param in model.named_parameters():
                param.copy_(state[name])
            del state
        rng = torch.Generator(device=args.device).manual_seed(args.seed)
        rows = {t: [] for t in times}
        for start in range(0, args.n, args.batch):
            images, labels = data.get(idx[start:start+args.batch])
            x = to_model_input(images, flip=False, device=args.device)
            y = torch.as_tensor(labels, device=x.device)
            wrong = (y + torch.randint(1, model.num_classes, y.shape, device=x.device,
                                       generator=rng)) % model.num_classes
            labels3 = torch.cat((y, torch.full_like(y, model.num_classes), wrong))
            noise = torch.randn(x.shape, generator=rng, device=x.device) * model.noise_scale
            for t in times:
                z = t*x + (1-t)*noise
                pred = model.net(z.repeat(3, 1, 1, 1),
                                 torch.full(labels3.shape, t, device=x.device), labels3)
                c, u, w = pred.float().chunk(3)
                diffs = (c-x, u-x, w-x, c-u, c-w)
                mse = torch.stack([d.square().mean((1, 2, 3)) for d in diffs])
                rows[t].append(mse / max(1-t, model.t_eps)**2)
        for t in times:
            values = torch.cat(rows[t], dim=1).double()
            se = (values[1]-values[0]).std().item() / args.n**.5
            result = summarize(*values.mean(1).tolist(), se)
            writer.writerow([path, step, args.std, args.seed, args.n, t, *result.values()])
        sys.stdout.flush()

    for path in args.checkpoints:
        probe(path)


if __name__ == '__main__':
    main()
