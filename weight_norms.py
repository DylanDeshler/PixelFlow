"""Width-normalised sizes of the transformer blocks' hidden matrices in kept checkpoints (muP check: under a correct width rule they are
about equal across widths). Per matrix kind, averaged over blocks: spectral norm / sqrt(fan_out / fan_in), RMS x sqrt(fan_in), and the
stable rank / min(fan_out, fan_in).   python weight_norms.py run_a/ckpt_N.pt run_b/ckpt_M.pt ...
"""
import torch, sys, re, collections
torch.set_num_threads(4)
for path in sys.argv[1:]:
    c = torch.load(path, map_location='cpu', weights_only=False)
    sd = next(c[k] for k in ('model_ema1', 'model', 'ema1', 'state_dict') if k in c)
    agg = collections.defaultdict(list)
    for n, w in sd.items():
        if not n.startswith(('net.blocks.', 'blocks.')) or w.ndim != 2: continue
        kind = re.sub(r'.*blocks\.\d+\.', '', n)
        w = w.float()
        s = torch.linalg.svdvals(w)
        fo, fi = w.shape
        agg[kind].append((s[0].item() / (fo / fi) ** 0.5, w.pow(2).mean().sqrt().item() * fi ** 0.5, (s.pow(2).sum() / s[0] ** 2).item() / min(fo, fi)))
    print(path.split('/')[-2], {k: tuple(round(sum(x[i] for x in v) / len(v), 3) for i in range(3)) for k, v in sorted(agg.items())})
