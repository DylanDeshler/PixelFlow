"""Timestep-MLP health in kept checkpoints (CPU): first-layer SiLU saturation (pre-activation < -5 over a t grid), dead units (< -4 at
every t), effective rank of t_emb over t (participation ratio of the centred embedding), sensitivity |d t_emb / dt| relative to |t_emb|
(median over t, and at t in [0, .1], [.45, .55], [.9, 1]), and the adaLN modulation's sensitivity to t in the first / middle / last block.
With --adam on resume checkpoints (ckpt.pt): AdamW |m| / (sqrt(v) + eps) and the fraction of sqrt(v) < eps for both timestep projections.
  python tmlp_probe.py run/ckpt_N.pt ...      python tmlp_probe.py --adam run/ckpt.pt ...
"""
import sys, math, torch
torch.set_num_threads(8)
def emb(t):
    f = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float64) / 128)
    a = t[:, None] * f[None]
    return torch.cat([torch.cos(a), torch.sin(a)], -1)
def weights(c):
    sd = next(c[k] for k in ('model_ema1', 'ema1', 'model') if k in c)
    p = next(k for k in sd if k.endswith('t_embedder.mlp.0.weight'))[:-len('t_embedder.mlp.0.weight')]
    return sd, p
args = sys.argv[1:]
adam = args and args[0] == '--adam'
for path in args[1:] if adam else args:
    c = torch.load(path, map_location='cpu', weights_only=False)
    name = path.split('/')[-2] + ' ' + path.split('/')[-1]
    if adam:
        opt = c.get('optimizer')
        sd = c['model']
        p = next(k for k in sd if k.endswith('t_embedder.mlp.0.weight'))[:-len('t_embedder.mlp.0.weight')]
        w0, w2 = sd[p + 't_embedder.mlp.0.weight'].shape, sd[p + 't_embedder.mlp.2.weight'].shape
        states = opt['combined'][-1] if isinstance(opt, dict) and 'combined' in opt else opt # CombinedOptimizer: [Muon, AdamW]
        st, groups = states['state'], states['param_groups']
        found = {}
        for g in groups:
            for pid in g['params']:
                s = st.get(pid)
                if not s or 'exp_avg_sq' not in s: continue
                shp = tuple(s['exp_avg_sq'].shape)
                for nm, ws in (('mlp.0', tuple(w0)), ('mlp.2', tuple(w2))):
                    if shp == ws and nm not in found and (nm == 'mlp.0' or abs(g['lr'] - g.get('peak_lr', g['lr'])) < 1 or True):
                        if nm == 'mlp.2' and g.get('weight_decay', 0) == 0: continue
                        found[nm] = (s, g); break
        out = []
        for nm, (s, g) in sorted(found.items()):
            m, v = s['exp_avg'].float(), s['exp_avg_sq'].float(); eps = g.get('eps', 1e-8)
            step = float(s['step']) if 'step' in s else 1.0
            b1, b2 = g['betas']; mh, vh = m / (1 - b1 ** step), v / (1 - b2 ** step)
            r = mh.abs() / (vh.sqrt() + eps)
            out.append(f"{nm}: |m|/sqrt(v) median {r.median():.3f} mean {r.mean():.3f}, sqrt(v) < eps {(vh.sqrt() < eps).float().mean():.3f}, lr {g['lr']:.2e}")
        print(name, '| ADAM', ' | '.join(out) or f'no match (keys {list(c.keys())})', flush=True)
        continue
    sd, p = weights(c)
    W0, b0, W2, b2 = (sd[p + f't_embedder.mlp.{n}'].double() for n in ('0.weight', '0.bias', '2.weight', '2.bias'))
    t = torch.linspace(0, 1, 201, dtype=torch.float64)
    ts = ((c.get('denoiser_args') or {}).get('arch') or {}).get('t_scale', 1.0) # train_jit.py --t_scale
    h = emb(t * ts) @ W0.T + b0
    te = torch.nn.functional.silu(h) @ W2.T + b2
    sat5 = (h < -5).double().mean().item(); dead = (h.max(0).values < -4).double().mean().item()
    s = torch.linalg.svdvals(te - te.mean(0)); pr = (s.pow(2).sum() ** 2 / s.pow(4).sum()).item()
    d = (te[1:] - te[:-1]).norm(dim=1) / (t[1] - t[0]) / te.norm(dim=1).mean()
    tm = (t[1:] + t[:-1]) / 2
    reg = lambda lo, hi: d[(tm >= lo) & (tm <= hi)].median().item()
    blocks = sorted({int(k.split('blocks.')[1].split('.')[0]) for k in sd if 'blocks.' in k and 'adaLN_modulation.1.weight' in k})
    Y = sd[p + 'y_embedder.embedding_table.weight'].double()[:1000].mean(0)
    sens = []
    for b in (blocks[0], blocks[len(blocks) // 2], blocks[-1]):
        W, B_ = sd[f'{p}blocks.{b}.adaLN_modulation.1.weight'].double(), sd[f'{p}blocks.{b}.adaLN_modulation.1.bias'].double()
        mod = torch.nn.functional.silu(te + Y) @ W.T + B_
        sens.append(f"b{b} {((mod[1:] - mod[:-1]).norm(dim=1) / (t[1] - t[0]) / mod.norm(dim=1).mean()).median().item():.2f}")
    print(name, f"| sat<-5 {sat5:.3f} dead {dead:.3f} eff.rank {pr:.2f} | rel dte/dt med {d.median():.2f} t~0 {reg(0, .1):.2f} t~.5 {reg(.45, .55):.2f} t~1 {reg(.9, 1):.2f} | adaLN rel dmod/dt " + ', '.join(sens), flush=True)
