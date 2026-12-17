"""Timestep vs class conditioning in kept checkpoints (CPU). For c = t_emb(t) + y_emb(y), per checkpoint:
|t_emb| / |y_emb| (mean norms), time spread (std of t_emb over a t grid, mean over dims) vs class spread (std of y_emb over classes),
t-MLP SiLU saturation (pre-activations < -4), and per adaLN block the modulation's variance over t (class fixed) vs over classes (t fixed).
  python cond_probe.py run/ckpt_N.pt ...
"""
import sys, math, torch
torch.set_num_threads(4)
def temb(sd, p, t):
    half = 128
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    a = t[:, None] * freqs[None]
    e = torch.cat([torch.cos(a), torch.sin(a)], -1)
    h = e @ sd[p + 't_embedder.mlp.0.weight'].float().T + sd[p + 't_embedder.mlp.0.bias'].float()
    return torch.nn.functional.silu(h) @ sd[p + 't_embedder.mlp.2.weight'].float().T + sd[p + 't_embedder.mlp.2.bias'].float(), h
for path in sys.argv[1:]:
    c = torch.load(path, map_location='cpu', weights_only=False)
    sd = next(c[k] for k in ('model_ema1', 'ema1', 'model') if k in c)
    p = next(k for k in sd if k.endswith('t_embedder.mlp.0.weight'))[: -len('t_embedder.mlp.0.weight')]
    t = torch.linspace(0, 1, 101)
    te, h = temb(sd, p, t * ((c.get('denoiser_args') or {}).get('arch') or {}).get('t_scale', 1.0)) # train_jit.py --t_scale
    Y = sd[p + 'y_embedder.embedding_table.weight'].float()[:1000]
    out = {'|t|': te.norm(dim=1).mean().item(), '|y|': Y.norm(dim=1).mean().item(),
           't_spread': te.std(0).norm().item(), 'y_spread': Y.std(0).norm().item(), 'sat': (h < -4).float().mean().item()}
    out['t/y spread'] = out['t_spread'] / out['y_spread']
    ratios = []
    blocks = sorted({int(k.split('blocks.')[1].split('.')[0]) for k in sd if 'blocks.' in k and 'adaLN_modulation.1.weight' in k})
    g = torch.Generator().manual_seed(0); ys = Y[torch.randint(0, 1000, (64,), generator=g)]
    for b in (blocks[0], blocks[len(blocks) // 2], blocks[-1]):
        W, B_ = sd[f'{p}blocks.{b}.adaLN_modulation.1.weight'].float(), sd[f'{p}blocks.{b}.adaLN_modulation.1.bias'].float()
        m = torch.nn.functional.silu(te[:, None, :] + ys[None, :, :]) @ W.T + B_ # (t, y, 6w)
        vt = m.var(0).mean().item(); vy = m.var(1).mean().item()
        ratios.append(f'b{b} {vt / vy:.2f}')
    print(path.split('/')[-2], path.split('_')[-1][:-3], ' '.join(f'{k} {v:.3g}' for k, v in out.items()), '| adaLN var over t / over y:', ', '.join(ratios), flush=True)
