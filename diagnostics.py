"""
Training diagnostics for JiT, aimed at finding where data efficiency is lost.

    1. per-noise-level loss, train vs held-out          fixed images / noise / t, so curves are smooth
    2. precision / recall of samples                    fidelity vs coverage (in train_jit.py, via fid.py)
    3. EMA vs raw weights                               FID / precision / recall of both (in train_jit.py)
    4. optimization health                              grad norms, update/weight ratios per block, adaLN gates, attention entropy
       + locality                                       mean attention distance per block, and a windowed-attention ablation:
                                                        attention confined to non-overlapping tiles, loss increase per noise level
    5. representation probes                            k-NN + linear probe on intermediate tokens, at several noise levels
    6. error by frequency band                          prediction error spectrum per noise level, sample vs real spectra
    7. memorization                                     nearest-training-image distances of samples vs held-out images
    8. input sensitivity                                Jacobian of the prediction w.r.t. its noisy input per noise level
                                                        (how much it copies / amplifies the input), sampled vs trunk-only head

Items 1, 4 (gates / attention) and 6 share one instrumented forward pass over a fixed batch.
JiT's convention: t=1 is the clean image, t=0 pure noise.
"""

import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from model_jit import modulate, AttnResState, BottleneckPatchEmbed
from evaluation import knn_classifier
from util.progress import bar


# -----------------------------------------------------------------------------
# instrumented forward (mirrors JiT.forward / JiTBlock.forward / Attention.forward in model_jit.py, eagerly)

_geometry = {}

def grid_geometry(g, device):
    """
    Row-major (row, col) of the g*g patch tokens, their pairwise Euclidean distances (in patches), and the mean distance
    under uniform attention, which normalizes the attention distance so 1.0 = as spread out as uniform attention.
    """
    key = (g, str(device))
    if key not in _geometry:
        r, c = torch.meshgrid(torch.arange(g), torch.arange(g), indexing='ij')
        pos = torch.stack([r.flatten(), c.flatten()], 1).float().to(device)
        dist = torch.cdist(pos, pos)
        _geometry[key] = (pos, dist, dist.mean())
    return _geometry[key]

def tile_mask(g, tile, n_prefix, device):
    """
    Attention mask for the windowed-attention ablation: patch tokens only see patches in the same non-overlapping
    tile x tile block (in every layer, so information can never leave a tile), plus the in-context class tokens.
    The in-context tokens only see each other, so they can't relay image content between tiles.
    True = allowed. Shape [n_prefix + g*g] squared.
    """
    pos, _, _ = grid_geometry(g, device)
    tile_id = (pos[:, 0] // tile) * g + (pos[:, 1] // tile)
    same_tile = tile_id.view(-1, 1) == tile_id.view(1, -1)
    if n_prefix == 0:
        return same_tile
    n = n_prefix + g * g
    mask = torch.zeros(n, n, dtype=torch.bool, device=device)
    mask[:n_prefix, :n_prefix] = True
    mask[n_prefix:, :n_prefix] = True
    mask[n_prefix:, n_prefix:] = same_tile
    return mask

PREFIX_CAPTURE = None # set to a list to record, per block, the patch queries' attention on the kv_prefix slots (kv_prefix_diag.py)

def _attention(attn, x, rope, n_prefix, g, mask=None, prefix=None):
    # prefix (kv_prefix): normed / modulated prefix tokens [B, P, C], extra keys / values only (keys ordered [prefix,
    # in-context, patches]). Gated attention (attn.gate_mode) applied as in model_jit.Attention
    B, N, C = x.shape
    H = attn.num_heads
    qkv = attn.qkv(x).reshape(B, N, 3, H, C // H).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    q, k = rope(attn.q_norm(q)), rope(attn.k_norm(k))
    P = 0
    if prefix is not None:
        kp, vp = attn.prefix_kv(prefix)
        P = kp.shape[2]
        k, v = torch.cat([kp, k], dim=2), torch.cat([vp, v], dim=2)
        if mask is not None: # windowed ablation: every query may see the prefix
            mask = torch.cat([torch.ones(*mask.shape[:-1], P, dtype=mask.dtype, device=mask.device), mask], dim=-1)
    K = k.shape[2]
    with torch.autocast(device_type=x.device.type, enabled=False):
        logits = q.float() @ k.float().transpose(-2, -1) / math.sqrt(q.shape[-1])
        if mask is not None:
            logits = logits.masked_fill(~mask, float('-inf'))
        w = torch.softmax(logits, dim=-1)
    stats = {}
    # attention entropy per query, normalized by log(keys): 1 = uniform, 0 = attends to one token
    stats['attn_entropy'] = (-(w * torch.log(w.clamp_min(1e-12))).sum(-1) / math.log(K)).mean()
    # locality of patch queries: mean spatial distance to the patches they attend to (renormalized over patch keys),
    # relative to uniform attention; and the attention mass they put on the in-context class tokens (and kv_prefix tokens)
    wp = w[:, :, n_prefix:, :]
    wpp = wp[..., P + n_prefix:]
    wpp = wpp / wpp.sum(-1, keepdim=True).clamp_min(1e-12)
    _, dist, uniform = grid_geometry(g, x.device)
    stats['attn_dist'] = (wpp * dist).sum(-1).mean() / uniform
    stats['attn_prefix_mass'] = wp[..., :P + n_prefix].sum(-1).mean() if (n_prefix or P) else torch.zeros((), device=x.device)
    # attention sinks: per head, the largest share of attention any single key receives (mean over queries); mean and
    # max over heads (uniform attention: 1 / keys), and which kind of key it is for the max head is left to the caller
    received = w.mean(2) # [B, H, K]
    sink = received.max(-1).values # [B, H]
    stats['attn_sink_mass'] = sink.mean()
    stats['attn_sink_max'] = sink.max(-1).values.mean()
    stats['attn_sink_uniform'] = torch.tensor(1.0 / K, device=x.device)
    o = w @ v # same casting as JiT: fp32 weights @ v under the caller's autocast
    gv = None
    if getattr(attn, 'gate_mode', 'none') != 'none':
        gv = attn.gate_values(x)
        o = o * gv.to(o.dtype)
        stats['attn_gate_mean'] = gv.float().mean()
    else:
        stats['attn_gate_mean'] = torch.ones((), device=x.device)
    if PREFIX_CAPTURE is not None: # patch queries -> prefix slots [B, H, N, P] and the head gates [B, H, N] (None: no prefix here)
        PREFIX_CAPTURE.append(None if P == 0 else {
            'w': w[:, :, n_prefix:, :P].float(),
            'gate': (gv.float().mean(-1)[:, :, n_prefix:] if gv is not None else torch.ones_like(w[:, :, n_prefix:, 0]))})
    out = attn.proj(o.transpose(1, 2).reshape(B, N, C))
    return out, stats

def _block(block, x, c, rope, n_prefix, g, mask=None, res=None, index=None, prefix=None):
    # res: AttnResState for attention-residual models (x is then the depth-mixed attention input, see JiTBlock.forward_attn_res)
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = block.modulation(c)
    p = modulate(block.norm1(prefix), shift_msa, scale_msa) if prefix is not None else None
    attn_out, stats = _attention(block.attn, modulate(block.norm1(x), shift_msa, scale_msa), rope, n_prefix, g, mask, prefix=p)
    if res is None:
        x = x + gate_msa.unsqueeze(1) * attn_out
        x = x + gate_mlp.unsqueeze(1) * block.mlp(modulate(block.norm2(x), shift_mlp, scale_mlp))
    else:
        res.add(gate_msa.unsqueeze(1) * attn_out)
        res.add(gate_mlp.unsqueeze(1) * block.mlp(modulate(block.norm2(res.mix(2 * index + 1)), shift_mlp, scale_mlp)))
        x = res.mix(2 * index + 2)
    stats['gate_msa'], stats['gate_mlp'] = gate_msa.abs().mean(), gate_mlp.abs().mean()
    # high-norm token outliers (attention-sink tokens often show up as norm spikes): max / median token RMS, patch tokens
    r = x[:, n_prefix:].float().pow(2).mean(-1).sqrt() # [B, N]
    stats['token_norm_ratio'] = (r.max(-1).values / r.median(-1).values.clamp_min(1e-12)).mean()
    return x, stats

def instrumented_forward(net, x, t, y, capture_blocks=(), tile=None, skip_on=True):
    """
    Same output as net(x, t, y) (in eval: none of training's stop-gradients, so gradients flow to x through every path), plus per-block attention stats (entropy, spatial distance, mass on in-context tokens),
    |gate| sizes, and the patch tokens (in-context class tokens removed) after the blocks in capture_blocks (1-indexed).
    tile: if set, runs the windowed-attention ablation (see tile_mask) instead of full attention.
    skip_on: False runs a skip-pathway model without its skip (the trunk-only prediction, used for skip_residual).
    """
    if getattr(net, 'family', 'jit') != 'jit' or getattr(net, 'token_sizes', ()): # PixelDiT, QuadtreeJiT, two-size JiT: the model's own forward
        return _plain_forward(net, x, t, y, capture_blocks, tile)
    g = int(round(net.x_embedder.num_patches ** 0.5))
    x_input = x
    masks = {}
    if tile is not None:
        masks = {0: tile_mask(g, tile, 0, x.device), net.in_context_len: tile_mask(g, tile, net.in_context_len, x.device)}
    t_emb = net.t_embedder(t)
    y_emb = net.y_embedder(y)
    c = t_emb + y_emb
    c_blocks = net.t_block(c) if getattr(net, 'adaln_single', False) else c
    decoder = getattr(net, 'skip_decoder', 'linear') != 'linear' and skip_on # skip pathway as a pixel / subpatch decoder
    skip = net.skip_embedder(x) if getattr(net, 'skip_pathway', False) and skip_on and not decoder else None # from the raw noisy input, as in JiT.forward
    skip_ratio = None
    if getattr(net, 'dcae_stem', False):
        x = net.input_stem(x, c)
    if getattr(net, 'gated_bottleneck', False):
        # gated bottleneck: how much the full-rank bypass adds relative to the bottleneck path (RMS ratio; 0 = shut)
        base = BottleneckPatchEmbed.forward(net.x_embedder, x) # the bottleneck path alone
        bypass = net.bottleneck_gate(c).unsqueeze(1) * net.x_embedder.bypass_tokens(x)
        h = base + bypass + net.pos_embed
        bypass_ratio = bypass.float().pow(2).mean().sqrt() / base.float().pow(2).mean().sqrt().clamp_min(1e-12)
    else:
        h = net.x_embedder(x) + net.pos_embed
        bypass_ratio = None
    stats = {k: [] for k in ('attn_entropy', 'attn_dist', 'attn_prefix_mass', 'gate_msa', 'gate_mlp', 'attn_sink_mass', 'attn_sink_max',
                             'attn_sink_uniform', 'attn_gate_mean', 'token_norm_ratio')}
    kvp = net.kv_prefix_tokens(y_emb, y, t) if getattr(net, 'kv_prefix_len', 0) > 0 else None # (kv_prefix, as JiT.run_blocks)
    pool_scale = net.kv_prefix_pool_scale(torch.nn.functional.silu(t_emb)) if getattr(net, 'kv_prefix_pool', 'none') != 'none' else None
    pool_cache = {}
    feats = {}
    res = AttnResState(net, h, c) if getattr(net, 'attn_res', 'none') != 'none' else None
    if res is not None:
        res.weights = {0: torch.ones(1, device=x.device)} # record the depth-mixing weights; the first sublayer reads the embedding only
    for i, block in enumerate(net.blocks):
        if net.in_context_len > 0 and i == net.in_context_start:
            ic = (y_emb.unsqueeze(1).repeat(1, net.in_context_len, 1) * (1.0 if getattr(net, 'in_context_cond', True) else 0.0)) + net.in_context_posemb
            if res is None:
                h = torch.cat([ic, h], dim=1)
            else:
                res.prepend(ic)
                h = res.mix(2 * i)
        n_prefix = net.in_context_len if (net.in_context_len > 0 and i >= net.in_context_start) else 0
        rope = net.feat_rope if i < net.in_context_start else net.feat_rope_incontext
        h, block_stats = _block(block, h, c_blocks, rope, n_prefix, g, masks.get(n_prefix), res, i,
                                prefix=net.prefix_for_block(kvp, i, h[:, n_prefix:], pool_scale, pool_cache) if kvp is not None else None)
        if skip is not None and i + 1 == net.skip_inject_after < len(net.blocks):
            gated = net.skip_gate(c).unsqueeze(1) * skip
            skip_ratio = gated.float().pow(2).mean().sqrt() / h[:, n_prefix:].float().pow(2).mean().sqrt().clamp_min(1e-12)
            h = net.inject_skip(h, gated, res, i)
        for k, v in block_stats.items():
            stats[k].append(v)
        if (i + 1) in capture_blocks:
            feats[i + 1] = h[:, n_prefix:]
    h = h[:, net.in_context_len:]
    if skip is not None:
        if net.skip_inject_after == len(net.blocks):
            # skip pathway: RMS of the gated input patches relative to the trunk output they're added to (0 = gate shut)
            gated = net.skip_gate(c).unsqueeze(1) * skip
            skip_ratio = gated.float().pow(2).mean().sqrt() / h.float().pow(2).mean().sqrt().clamp_min(1e-12)
            h = h + gated
        for block in net.skip_head:
            h = block(h, c_blocks, net.feat_rope)
    if decoder: # the raw noisy pixels decoded under the trunk's tokens (and its AttnRes state), as JiT.forward does
        out = net.decoder_output(x_input, h, t_emb, res, c)
        # how far the decoder's input gate is open: RMS of the gated noisy pixels relative to the trunk readout
        readout, gated = net.skip_decoder_module.initial_tokens(x_input, h, c)
        skip_ratio = gated.float().pow(2).mean().sqrt() / readout.float().pow(2).mean().sqrt().clamp_min(1e-12)
    elif skip is not None and net.skip_residual:
        # trunk-only prediction (same images, noise and attention masks, skip off) + the skip branch's correction
        trunk_out, _, _ = instrumented_forward(net, x_input, t, y, tile=tile, skip_on=False)
        out = trunk_out + net.output(h, c, net.prediction_layer())
    else:
        # final layer (the skip branch's own when the skip is on), unpatchify / overlap-add, DC-AE head
        out = net.output(h, c, net.prediction_layer() if skip is not None else None,
                         head=net.sampled_head() if skip is not None or not getattr(net, 'skip_pathway', False) else net.trunk_head(),
                         **({'res': res} if getattr(net, 'tail', None) is not None else {})) # a tail with its own key mixes reads the AttnRes state
    stats = {k: torch.stack(v) for k, v in stats.items()}
    if bypass_ratio is not None:
        stats['bypass_ratio'] = bypass_ratio.reshape(1)
    if skip_ratio is not None:
        stats['skip_ratio'] = skip_ratio.reshape(1)
    if res is not None:
        stats['attn_res_alpha'] = attn_res_matrix(res.weights, x.device)
    return out, stats, feats

def _plain_forward(net, x, t, y, capture_blocks=(), tile=None):
    # non-JiT families (PixelDiT, QuadtreeJiT): the model's own forward, with the blocks' tokens captured by hooks for the
    # probes; the attention statistics and the windowed-attention ablation are JiT-specific and not computed
    assert tile is None, 'the windowed-attention ablation is only implemented for JiT'
    # net.forward, not net(...): with Module.compile, net(...) runs the compiled graph, which (by default, dynamo doesn't
    # guard on module hooks) can ignore hooks registered after compilation; the eager forward always runs them
    feats, hooks = {}, []
    for b in capture_blocks:
        hooks.append(net.blocks[b - 1].register_forward_hook(lambda m, i, o, b=b: feats.__setitem__(b, o)))
    try:
        out = net.forward(x, t, y) if capture_blocks else net(x, t, y)
    finally:
        for h in hooks:
            h.remove()
    missing = [b for b in capture_blocks if b not in feats]
    assert not missing, f'blocks {missing} were not captured (their forward hooks did not run)'
    return out, {}, feats

def attn_res_matrix(weights, device):
    """
    AttnRes mixing weights as [sublayers + final, sources] (mean over batch and tokens). Row l: sublayer l's input
    (attention / MLP of each block in order, then the final layer). Column 0: the patch embedding, column j: the j-th
    source (a sublayer output for full, a block sum for block; the current block's partial sum sits at its own index).
    NaN where a source doesn't exist yet.
    """
    rows = max(weights) + 1
    cols = max(len(w) for w in weights.values())
    m = torch.full((rows, cols), float('nan'), device=device)
    for l, w in weights.items():
        m[l, :len(w)] = w
    return m

def attn_res_labels(depth, n_sources):
    # a mid-trunk skip pathway is part of the source of the block it was injected after (no column of its own)
    rows = [f'b{i // 2 + 1}.{"attn" if i % 2 == 0 else "mlp"}' for i in range(2 * depth)] + ['final']
    if n_sources == 2 * depth + 1: # full: one source per sublayer output
        cols = ['emb'] + rows[:-1]
    else:
        cols = ['emb'] + [f'group{j}' for j in range(1, n_sources)]
    return rows, cols

# -----------------------------------------------------------------------------
# 6. frequency bands

def radial_band_masks(size, n_bands, device):
    """
    n_bands equal-width rings of radial frequency from 0 to Nyquist (corners beyond Nyquist go in the last band).
    """
    f = torch.fft.fftfreq(size, device=device)
    r = torch.sqrt(f.view(-1, 1) ** 2 + f.view(1, -1) ** 2)
    idx = (r / 0.5 * n_bands).long().clamp(max=n_bands - 1)
    return F.one_hot(idx, n_bands).permute(2, 0, 1).float() # [n_bands, size, size]

def band_power(x, masks):
    """
    x: [B, C, H, W] -> summed power per band [n_bands] (summed over batch and channels).
    """
    p = torch.fft.fft2(x.float()).abs().pow(2).sum(dim=(0, 1))
    return (masks * p).sum(dim=(1, 2))

# -----------------------------------------------------------------------------
# 1 + 4 + 6: per-noise-level pass

def t_grid(n_bins, lo=-3.0, hi=3.0):
    # bin centers equally spaced in logit(t), covering the bulk of JiT's logit-normal(-0.8, 0.8) training distribution
    return torch.sigmoid(torch.linspace(lo, hi, n_bins))

@torch.no_grad()
def noise_level_pass(net, x, y, ts, noise_scale, t_eps, ctx, masks, seed=0, chunk=128, tile=None, skip_on=True, desc='noise-level pass'):
    """
    For each t in ts, noises the fixed batch x with fixed noise and records:
      v_loss (the training objective), x_mse, relative prediction error per frequency band,
      the same band error for two estimates that need no learning, on the same images and noise:
        copy    x_hat = z / t, i.e. pass the (rescaled) noisy input through: a model that can keep the input's detail
                and edit it should never be worse than this at low noise
        wiener  the optimal linear shift-invariant denoiser of z / t, using the batch's mean power spectrum (estimated on
                the same images, so slightly optimistic)
      attention entropy / spatial distance / in-context mass and gate sizes per block (averaged over the batch).
    tile: run the windowed-attention ablation (tile_mask) instead of full attention; same images, noise and t.
    skip_on: False scores a skip-pathway model's trunk-only prediction (the one its trunk is trained on) instead of the sampled one.
    Returns dict of tensors with a leading len(ts) dimension.
    """
    g = torch.Generator(device=x.device).manual_seed(seed)
    noise = torch.randn(x.shape, generator=g, device=x.device) * noise_scale
    out = defaultdict(list)
    spectrum = torch.fft.fft2(x.float()).abs().pow(2).mean(dim=(0, 1)) # mean signal power per frequency
    for t_val in ts.tolist():
        acc = defaultdict(float)
        err_power, x_power, copy_power, wiener_power = 0, 0, 0, 0
        # noise power per frequency in z / t (unnormalized FFT of white noise: H * W * variance), and the Wiener gain
        noise_power = ((1 - t_val) / t_val) ** 2 * noise_scale ** 2 * x.shape[-2] * x.shape[-1]
        gain = spectrum / (spectrum + noise_power)
        for i in range(0, len(x), chunk):
            xb, yb, eb = x[i:i + chunk], y[i:i + chunk], noise[i:i + chunk]
            t = torch.full((len(xb),), t_val, device=x.device)
            tt = t.view(-1, 1, 1, 1)
            z = tt * xb + (1 - tt) * eb
            with ctx:
                x_pred, stats, _ = instrumented_forward(net, z, t, yb, tile=tile, skip_on=skip_on)
            x_pred = x_pred.float()
            from data_jit import residual_to_pm1, denormalize # errors in [-1, 1] units whatever the data space
            d = residual_to_pm1(xb - x_pred)
            w = len(xb) / len(x)
            acc['v_loss'] += ((d / (1 - tt).clamp_min(t_eps)) ** 2).mean().item() * w
            acc['x_mse'] += (d ** 2).mean().item() * w
            for k, s in stats.items():
                acc[k] = acc[k] + s.float() * w
            err_power = err_power + band_power(-d, masks)
            x_power = x_power + band_power(denormalize(xb), masks)
            copy = z.float() / t_val
            copy_power = copy_power + band_power(residual_to_pm1(copy - xb), masks)
            wiener = torch.fft.ifft2(torch.fft.fft2(copy) * gain).real
            wiener_power = wiener_power + band_power(residual_to_pm1(wiener - xb), masks)
        for k, val in acc.items():
            out[k].append(torch.as_tensor(val, device='cpu', dtype=torch.float32))
        out['freq_rel_err'].append((err_power / x_power).cpu())
        out['freq_rel_err_copy'].append((copy_power / x_power).cpu())
        out['freq_rel_err_wiener'].append((wiener_power / x_power).cpu())
    return {k: torch.stack(v) for k, v in out.items()}

# -----------------------------------------------------------------------------
# 8. input sensitivity

def input_sensitivity(net, x, y, ts, noise_scale, ctx, n_images=256, seed=0, chunk=64, skip_on=True, masks=None, desc='input sensitivity'):
    """
    How strongly the x prediction reacts to its noisy input z, per noise level: the Jacobian J = d x_hat / d z of each
    image's n = 3 H W outputs w.r.t. its n inputs, from one Rademacher probe r per image through a vector-Jacobian
    product (Hutchinson): tr J ~ r . J^T r, ||J||_F^2 ~ |J^T r|^2. In units where passing the input through (x_hat = z / t)
    scores 1 and ignoring it scores 0:
      copy     t tr(J) / n          how much of the input the prediction keeps, pixel for pixel
      gain     t^2 ||J||_F^2 / n    mean squared amplification of a small random change to z, including what spreads to
                                    other pixels (texture made out of the noise counts here, not in copy)
      tweedie  copy / (SNR x_mse), SNR = t^2 / ((1 - t) noise_scale)^2. The MMSE denoiser has J = t Cov[x | z] / ((1 - t) noise_scale)^2
               (Tweedie's second-order identity), so its ratio is 1 in expectation; > 1: the prediction follows its input
               more than an optimal denoiser with the same error would (equivalently, by SURE: its output stays closer to
               the input than that denoiser's would)
    masks ([bands, H, W], radial_band_masks): the same three per frequency band, from the same probe: with P_b the
    projection onto band b, copy_b = t tr(P_b J) / tr(P_b) estimated as t (P_b r) . J^T r, gain_b = t^2 |P_b J^T r|^2 / tr(P_b)
    (the amplification of perturbations within band b), tweedie_b against the band's own x_mse. Under an ODE sampler a
    band whose copy runs above its tweedie-consistent level stops shedding the noise still in it.
    A sampler feeds the model its own earlier outputs, so these matter for sampling in a way the held-out loss can't show
    (a deterministic sampler's error depends on the Jacobian's error as well as the prediction's).
    Same images and noise as noise_level_pass (its first n_images). Runs with autograd on; parameters get no gradients.
    skip_on: False measures a skip-pathway model's trunk-only prediction instead, on the same z and probes.
    Returns dict of tensors: copy, gain, tweedie, x_mse [len(ts)] and, with masks, copy_band, gain_band, tweedie_band,
    x_mse_band [len(ts), bands].
    """
    g = torch.Generator(device=x.device).manual_seed(seed)
    noise = (torch.randn(x.shape, generator=g, device=x.device) * noise_scale)[:n_images] # noise_level_pass's noise
    x, y = x[:n_images], y[:n_images]
    g = torch.Generator(device=x.device).manual_seed(seed + 1)
    probes = torch.randint(0, 2, x.shape, generator=g, device=x.device).float() * 2 - 1 # the same for every t
    n, count, hw = x[0].numel(), len(x), x.shape[-2] * x.shape[-1]
    dof = masks.sum(dim=(1, 2)) * x.shape[1] * count if masks is not None else None # tr(P_b) summed over channels and images
    out = defaultdict(list)
    for t_val in ts.tolist():
        acc = defaultdict(float)
        for i in range(0, count, chunk):
            xb, yb, eb, rb = x[i:i + chunk], y[i:i + chunk], noise[i:i + chunk], probes[i:i + chunk]
            t = torch.full((len(xb),), t_val, device=x.device)
            tt = t.view(-1, 1, 1, 1)
            z = (tt * xb + (1 - tt) * eb).requires_grad_(True)
            with torch.enable_grad(), ctx:
                x_pred = instrumented_forward(net, z, t, yb, skip_on=skip_on)[0]
            (jt_r,) = torch.autograd.grad(x_pred, z, grad_outputs=rb.to(x_pred.dtype)) # J^T r, no parameter gradients
            jt_r, err = jt_r.float(), x_pred.detach().float() - xb
            acc['copy'] += t_val * (jt_r * rb).sum().item() / (n * count)
            acc['gain'] += t_val ** 2 * jt_r.pow(2).sum().item() / (n * count)
            acc['x_mse'] += err.pow(2).sum().item() / (n * count)
            if masks is not None: # per band, via the spectra (Parseval: a . b = sum_f Re(conj(A_f) B_f) / HW)
                R, G = torch.fft.fft2(rb), torch.fft.fft2(jt_r)
                band = lambda p: (masks * p.sum(dim=(0, 1))).sum(dim=(1, 2)) / hw
                acc['copy_band'] = acc['copy_band'] + t_val * band((R.conj() * G).real) / dof
                acc['gain_band'] = acc['gain_band'] + t_val ** 2 * band(G.abs().pow(2)) / dof
                acc['x_mse_band'] = acc['x_mse_band'] + band(torch.fft.fft2(err).abs().pow(2)) / dof
        snr = t_val ** 2 / ((1 - t_val) * noise_scale) ** 2
        acc['tweedie'] = acc['copy'] / max(snr * acc['x_mse'], 1e-12)
        if masks is not None:
            acc['tweedie_band'] = acc['copy_band'] / (snr * acc['x_mse_band']).clamp_min(1e-12)
        for k, val in acc.items():
            out[k].append(torch.as_tensor(val, dtype=torch.float32).cpu())
    return {k: torch.stack(v) for k, v in out.items()}

@torch.no_grad()
def trajectory_pass(denoiser, x, y, t0s, noise_scale, ctx, masks, n_images=256, seed=0, chunk=256):
    """
    Error along the sampler's own trajectory, on held-out images: each image noised to t0 (noise_level_pass's noise) and
    the rest of the sampling run from there (denoiser.sample_from: its method and time grid, no CFG), compared with the
    clean image per frequency band, next to the one-step prediction's error at the same z. The one-step error is what
    the loss measures; the gap to the trajectory error is what the sampler adds by feeding the model its own outputs, which
    is what samples and FID see. Per t0, [bands] each:
      onestep_err    relative error per band of x_hat(z_t0)
      traj_err       relative error per band of the sampler's final image
      traj_spectrum  log10 power per band of the final image / the clean image's (> 0: excess power, e.g. grain)
    Returns dict of [len(t0s), bands] tensors.
    """
    g = torch.Generator(device=x.device).manual_seed(seed)
    noise = (torch.randn(x.shape, generator=g, device=x.device) * noise_scale)[:n_images]
    x, y = x[:n_images], y[:n_images]
    saved = denoiser.cfg_scale, denoiser.fixed_shape
    denoiser.cfg_scale, denoiser.fixed_shape = 1.0, False
    out = defaultdict(list)
    try:
        for t0 in t0s:
            x_power, onestep_power, traj_power, final_power = 0, 0, 0, 0
            for i in range(0, len(x), chunk):
                xb, yb, eb = x[i:i + chunk], y[i:i + chunk], noise[i:i + chunk]
                z = t0 * xb + (1 - t0) * eb
                with ctx:
                    x_hat = denoiser.net(z, torch.full((len(xb),), t0, device=x.device), yb).float()
                    final = denoiser.sample_from(z, t0, yb).float()
                x_power = x_power + band_power(xb, masks)
                onestep_power = onestep_power + band_power(x_hat - xb, masks)
                traj_power = traj_power + band_power(final - xb, masks)
                final_power = final_power + band_power(final, masks)
            out['onestep_err'].append((onestep_power / x_power).cpu())
            out['traj_err'].append((traj_power / x_power).cpu())
            out['traj_spectrum'].append(torch.log10(final_power / x_power).cpu())
    finally:
        denoiser.cfg_scale, denoiser.fixed_shape = saved
    return {k: torch.stack(v) for k, v in out.items()}

@torch.no_grad()
def layout_stats(net, x, y, ts, noise_scale, ctx, n_images=256, seed=0, chunk=128):
    """
    QuadtreeJiT: how the router spends the token budget per noise level, on held-out images noised as in noise_level_pass
    (the same layouts the model trains with). Per t, [len(ts), levels] unless noted (level 0 = coarsest):
      area            mean fraction of the image tokenized at each level
      x_mse           held-out clean-image error of the pixels each level covers (NaN where a level covers nothing): do
                      fine tokens lower the error where they are placed, and what does covering a region coarsely cost?
      clean_agreement [len(ts)] fraction of the image tokenized at the same level as the router's scorer applied to the
                      clean image itself (dino / pixel routers): how much of the clean-image routing survives noise
    """
    from model_quadtree import cell_maps
    g = torch.Generator(device=x.device).manual_seed(seed)
    noise = (torch.randn(x.shape, generator=g, device=x.device) * noise_scale)[:n_images]
    x, y = x[:n_images], y[:n_images]
    geo, L = net.geo, net.geo.L
    f = x.shape[-1] // geo.grids[-1] # pixels per finest cell
    clean = None
    if net.router.mode in ('dino', 'pixel'):
        with ctx:
            clean = torch.cat([net.route_clean(x[i:i + chunk]) for i in range(0, len(x), chunk)])
    out = {'area': [], 'x_mse': [], 'clean_agreement': []}
    for t_val in ts.tolist():
        area, err_sum, err_cnt, agree = 0, torch.zeros(L), torch.zeros(L), 0
        for i in range(0, len(x), chunk):
            xb, yb, eb = x[i:i + chunk], y[i:i + chunk], noise[i:i + chunk]
            t = torch.full((len(xb),), t_val, device=x.device)
            z = t_val * xb + (1 - t_val) * eb
            with ctx:
                layout = net.route(z, t)
                x_pred = net(z, t, yb, layout=layout).float()
            area = area + net.level_area(layout).sum(0).cpu()
            cell_err = F.avg_pool2d((x_pred - xb).pow(2).mean(1, keepdim=True), f)[:, 0] # [B, G, G]
            lev = cell_maps(layout, geo)[1]
            for l in range(L):
                m = lev == l
                err_sum[l] += cell_err[m].sum().item()
                err_cnt[l] += m.sum().item()
            if clean is not None:
                agree = agree + (cell_maps(clean[i:i + chunk], geo)[1] == lev).float().flatten(1).mean(1).sum().item()
        out['area'].append(area / len(x))
        out['x_mse'].append(torch.where(err_cnt > 0, err_sum / err_cnt.clamp_min(1), torch.full_like(err_sum, float('nan'))))
        out['clean_agreement'].append(torch.tensor(agree / len(x) if clean is not None else float('nan')))
    return {k: torch.stack(v) for k, v in out.items()}

def _boundary_pairs(img, layout, geo):
    # every horizontal and vertical neighbour pixel pair: |difference| (mean over channels), whether it crosses a token
    # boundary, and whether it crosses a boundary between two levels; flattened over the batch
    from model_quadtree import cell_maps
    tok, lev = cell_maps(layout.to(img.device), geo)
    f = img.shape[-1] // geo.grids[-1]
    tok = tok.repeat_interleave(f, 1).repeat_interleave(f, 2)
    lev = lev.repeat_interleave(f, 1).repeat_interleave(f, 2)
    dh = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean(1)
    dv = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean(1)
    d = torch.cat([dh.flatten(), dv.flatten()])
    cross_tok = torch.cat([(tok[:, :, 1:] != tok[:, :, :-1]).flatten(), (tok[:, 1:] != tok[:, :-1]).flatten()])
    cross_lev = torch.cat([(lev[:, :, 1:] != lev[:, :, :-1]).flatten(), (lev[:, 1:] != lev[:, :-1]).flatten()])
    return d, cross_tok, cross_lev

def seam_ratio(img, layout, geo):
    """
    Mean |neighbour difference| across token boundaries / inside tokens ([-1, 1] images), overall and for boundaries
    between two different levels. About 1 when the tokenization leaves no trace; well above the same ratio on real images
    with comparable layouts means visible seams.
    """
    d, ct, cl = _boundary_pairs(img.float(), layout, geo)
    inside = d[~ct].mean()
    return (d[ct].mean() / inside).item(), (d[cl].mean() / inside).item() if cl.any() else float('nan')

def level_highfreq(img, layout, geo):
    # high-frequency energy (|x - 3x3 local mean|, mean over channels) of the pixels each level covers [levels]
    from model_quadtree import cell_maps
    hf = (img.float() - F.avg_pool2d(img.float(), 3, 1, 1, count_include_pad=False)).abs().mean(1) # [B, H, W]
    lev = cell_maps(layout.to(img.device), geo)[1]
    f = img.shape[-1] // geo.grids[-1]
    lev = lev.repeat_interleave(f, 1).repeat_interleave(f, 2)
    return torch.stack([hf[lev == l].mean() if (lev == l).any() else torch.tensor(float('nan'), device=img.device) for l in range(geo.L)]).cpu()

@torch.no_grad()
def sampling_layout_stats(denoiser, labels, x_real, noise_scale, ctx, t_ref=0.95, seed=0):
    """
    QuadtreeJiT, along its own sampling trajectories (len(labels) samples with the denoiser's current sampler settings,
    fixed seed): the router's layouts are recorded while generating.
      t, agree_final, agree_prev   per routing call: its t, and the fraction of the image tokenized at the same level as
                                   the trajectory's final layout / the previous call's layout (mean over samples)
      settle_t                     the t from which every later call agrees >= 90% with the final layout
      seam / seam_cross            seam_ratio of the samples with their final layouts (all / between-level boundaries)
      seam_real / seam_cross_real  the same on real held-out images with the router's layouts at t_ref (reference)
      hf_ratio                     [levels] high-frequency energy of the samples / the real images in the regions each
                                   level covers (< 1: detail missing there, e.g. texture blurred under coarse tokens)
    """
    net, geo = denoiser.net, denoiser.net.geo
    B = len(labels)
    net.record_layouts(True)
    try:
        with torch.random.fork_rng(devices=[labels.device] if labels.is_cuda else []):
            torch.manual_seed(seed)
            with ctx:
                samples = denoiser.generate(labels).float()
        history = [(lay[:B].to(labels.device), t) for lay, t in net.router.history]
    finally:
        net.record_layouts(False)
    from model_quadtree import layout_agreement
    final = history[-1][0]
    agree_final = [layout_agreement(lay, final, geo).mean().item() for lay, _ in history]
    agree_prev = [float('nan')] + [layout_agreement(history[i][0], history[i - 1][0], geo).mean().item() for i in range(1, len(history))]
    settle_i = len(history) - 1
    while settle_i > 0 and agree_final[settle_i - 1] >= 0.9:
        settle_i -= 1
    # real reference: held-out images with the layouts the router gives them near clean (from x_t at t_ref)
    xr = x_real[:B]
    g = torch.Generator(device=xr.device).manual_seed(seed)
    zr = t_ref * xr + (1 - t_ref) * torch.randn(xr.shape, generator=g, device=xr.device) * noise_scale
    with ctx:
        real_layout = net.route(zr, torch.full((len(xr),), t_ref, device=xr.device))
    seam, seam_cross = seam_ratio(samples, final, geo)
    seam_real, seam_cross_real = seam_ratio(xr, real_layout, geo)
    return {'t': torch.tensor([t for _, t in history]), 'agree_final': torch.tensor(agree_final), 'agree_prev': torch.tensor(agree_prev),
            'settle_t': torch.tensor(history[settle_i][1]), 'seam': torch.tensor(seam), 'seam_cross': torch.tensor(seam_cross),
            'seam_real': torch.tensor(seam_real), 'seam_cross_real': torch.tensor(seam_cross_real),
            'hf_ratio': level_highfreq(samples, final, geo) / level_highfreq(xr, real_layout, geo)}

# -----------------------------------------------------------------------------
# 5. representation probes

@torch.no_grad()
def probe_features(net, images, ts, blocks, null_label, ctx, device, noise_scale=1.0, seed=0, chunk=256, desc='probe features'):
    """
    Mean-pooled patch tokens after each block in `blocks`, for each noise level in ts.
    images: uint8 numpy [N, R, R, 3] (kept on CPU, moved to the GPU chunk by chunk).
    Uses the null (unconditional) label: with the true label the class would leak in through adaLN / in-context tokens.
    noise_scale: the model's training noise scale, so z = t x + (1 - t) noise_scale e matches what it was trained on.
    Returns {(block, t): [N, D] float32}.
    """
    from data_jit import to_model_input
    feats = defaultdict(list)
    for t_val in ts:
        g = torch.Generator(device=device).manual_seed(seed) # same noise for every t
        for i in range(0, len(images), chunk):
            xb = to_model_input(images[i:i + chunk], flip=False, device=device)
            eb = torch.randn(xb.shape, generator=g, device=device) * noise_scale
            t = torch.full((len(xb),), t_val, device=device)
            tt = t.view(-1, 1, 1, 1)
            z = tt * xb + (1 - tt) * eb
            y = torch.full((len(xb),), null_label, device=device, dtype=torch.long)
            with ctx:
                _, _, captured = instrumented_forward(net, z, t, y, capture_blocks=blocks)
            for b in blocks:
                feats[(b, t_val)].append(captured[b].float().mean(1))
    return {k: torch.cat(v) for k, v in feats.items()}

def linear_probe(train_x, train_y, val_x, val_y, num_classes, steps=1000, batch_size=1024, lr=1e-3, wd=1e-4):
    """
    Quick linear probe on frozen, standardized features (AdamW, cosine lr). Returns val top-1 in percent.
    """
    mu, sd = train_x.mean(0, keepdim=True), train_x.std(0, keepdim=True) + 1e-6
    train_x, val_x = (train_x - mu) / sd, (val_x - mu) / sd
    head = torch.nn.Linear(train_x.shape[1], num_classes).to(train_x.device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device=train_x.device).manual_seed(0)
    with torch.enable_grad():
        for _ in range(steps):
            idx = torch.randint(len(train_x), (min(batch_size, len(train_x)),), generator=g, device=train_x.device)
            loss = F.cross_entropy(head(train_x[idx]), train_y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    with torch.no_grad():
        return 100.0 * (head(val_x).argmax(-1) == val_y).float().mean().item()

def run_probes(train_feats, train_y, val_feats, val_y, num_classes, knn_k=20):
    results = {}
    for key in train_feats:
        tr, va = train_feats[key], val_feats[key]
        knn_top1, _ = knn_classifier(F.normalize(tr, dim=-1), train_y, F.normalize(va, dim=-1), val_y,
                                     k=min(knn_k, len(tr)), num_classes=num_classes)
        results[key] = {'knn': knn_top1, 'linear': linear_probe(tr, train_y, va, val_y, num_classes)}
    return results

# -----------------------------------------------------------------------------
# 7. memorization

@torch.no_grad()
def nn_distances(queries, bank, bank_chunk=65536):
    """
    Distance from each query (on device) to its nearest neighbour in bank (numpy, e.g. a memmap of
    float16 features), streaming the bank to the GPU in chunks.
    """
    best = torch.full((len(queries),), float('inf'), device=queries.device)
    q = queries.float()
    for i in bar(range(0, len(bank), bank_chunk), f'nearest training image ({len(queries)} queries x {len(bank)} train features)'):
        b = torch.from_numpy(np.asarray(bank[i:i + bank_chunk], dtype=np.float32)).to(queries.device)
        best = torch.minimum(best, torch.cdist(q, b).min(dim=1).values)
    return best

def memorization(gen_feats, train_bank, val_feats, cache=None):
    # gen_feats / val_feats on device, train_bank numpy [N, 2048]; cache: a dict kept across calls, which holds the
    # val -> train distances after the first call (fixed features, so they never change: one pass over the bank per eval
    # instead of two, and 50k fewer queries on ImageNet)
    """
    Distance from each generated sample to its nearest training image (Inception space), relative to the same
    distance for held-out real images, which are novel by construction.
      nn_ratio: median gen->train / median val->train distance. < 1 means samples sit closer to training images than novel images do.
      near_dup_rate: fraction of samples closer than the 1st percentile of val->train distances (baseline for novel images: 1%).
    """
    d_gen = nn_distances(gen_feats, train_bank)
    if cache is not None and 'd_val' in cache:
        d_val = cache['d_val']
    else:
        d_val = nn_distances(val_feats, train_bank)
        if cache is not None:
            cache['d_val'] = d_val
    threshold = torch.quantile(d_val, 0.01)
    return {
        'nn_ratio': (d_gen.median() / d_val.median()).item(),
        'near_dup_rate': (d_gen < threshold).float().mean().item(),
    }

# -----------------------------------------------------------------------------
# 4. optimization stats

def param_group(name):
    # net.blocks.3.attn.qkv.weight -> blocks.03.attn ; net.x_embedder.proj1.weight -> x_embedder
    parts = name.split('.')
    if parts[0] == 'net':
        parts = parts[1:]
    if parts[0] == 't_embedder' and len(parts) > 2: # the timestep MLP's two layers separately (t_embedder.mlp.0 / mlp.2)
        return f"t_embedder.mlp{parts[2]}"
    if parts[0] == 'blocks':
        sub = 'adaLN' if parts[2] in ('adaLN_modulation', 'scale_shift_table') else parts[2] if parts[2] in ('attn', 'mlp') else 'norm'
        return f"blocks.{int(parts[1]):02d}.{sub}"
    return parts[0]

def grouped_norms(named_tensors):
    sq = defaultdict(float)
    for name, t in named_tensors:
        if t is not None:
            sq[param_group(name)] += t.detach().float().pow(2).sum().item()
    return {k: math.sqrt(v) for k, v in sq.items()}

# -----------------------------------------------------------------------------
# plots

def heatmap(values, row_labels, col_labels, title, path, log=True):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    v = np.log10(np.clip(values, 1e-12, None)) if log else values
    fig, ax = plt.subplots(figsize=(1 + 0.6 * len(col_labels), 1 + 0.4 * len(row_labels)))
    im = ax.imshow(v, aspect='auto', cmap='viridis')
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=45, ha='right', fontsize=7)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=7)
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, label='log10' if log else None)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path

@torch.no_grad()
def kv_prefix_pool_stats(net, ts, attn_weights=None):
    """
    kv_prefix_pool: what each prefix token pools and how much each reading block uses it.
    weights [pool sets, P, N]: spatial mode from the parameters; attn mode the image-averaged weights passed in
    (attn_weights: {set index: [P, N]}). scale [len(ts), reading blocks]: s_i(t) from the timestep embedding.
    entropy / area per pool set: mean over tokens of the normalized entropy (1 = uniform: the global mean, 0 = one patch) and
    exp(entropy) / N (fraction of the patches covered).
    """
    if net.kv_prefix_pool_mode == 'spatial':
        w = net.kv_prefix_pool_logits.float().softmax(-1).cpu()
    else:
        w = torch.stack([attn_weights[k] for k in sorted(attn_weights)]) if attn_weights else None
    t = torch.as_tensor(ts, dtype=torch.float32, device=net.kv_prefix_pool_scale.weight.device)
    scale = net.kv_prefix_pool_scale(torch.nn.functional.silu(net.t_embedder(t))).float().cpu()
    out = {'scale': scale, 'weights': w}
    if w is not None:
        N = w.shape[-1]
        ent = -(w * w.clamp_min(1e-12).log()).sum(-1) # [sets, P]
        out['entropy'] = (ent / math.log(N)).mean(-1)
        out['area'] = (ent.exp() / N).mean(-1)
    return out

def kv_prefix_figure(stats, ts, mass, mass_blocks, start, path, step):
    """
    Left: each prefix token's pooling weights as an 8x8 map over the patch grid (rows: pool sets, i.e. reading blocks with
    'layer' pooling; cols: prefix tokens), each map on its own color scale. Middle: the pooled summary's scale s_i(t) per reading block vs t. Right: attention
    mass the patches put on the prefix per reading block and noise level (mass: [len(ts), blocks]).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    w = stats['weights']
    nsets, P = (w.shape[0], w.shape[1]) if w is not None else (0, 0)
    fig = plt.figure(figsize=(max(10, 0.32 * P + 7), 1.8 + 0.42 * max(nsets, 6)))
    gs = fig.add_gridspec(1, 3, width_ratios=[max(P, 1) * 0.32, 3, 3])
    if w is not None:
        g = int(round(w.shape[-1] ** 0.5))
        sub = gs[0].subgridspec(nsets, P, wspace=0.05, hspace=0.05)
        for r in range(nsets):
            for p in range(P):
                ax = fig.add_subplot(sub[r, p])
                ax.imshow(w[r, p].reshape(g, g), cmap='viridis', vmin=0) # each map on its own scale: where the token looks
                # (how sharply is in the logged kvpool/entropy and kvpool/area)
                ax.set_xticks([]); ax.set_yticks([])
                if p == 0:
                    ax.set_ylabel(f'b{start + r + 1}' if nsets > 1 else 'all', fontsize=6, rotation=0, labelpad=10)
                if r == 0 and p % 4 == 0:
                    ax.set_title(f'tok {p}', fontsize=6)
    ax = fig.add_subplot(gs[1])
    sc = stats['scale'].numpy()
    cmap = plt.get_cmap('viridis')
    for i in range(sc.shape[1]):
        ax.plot(ts, sc[:, i], color=cmap(i / max(1, sc.shape[1] - 1)), lw=1.5, label=f'b{start + i + 1}')
    ax.axhline(0, color='0.6', lw=0.6)
    ax.set_xlabel('t (0 = noise)', fontsize=8); ax.set_title('pooled-summary scale s_i(t)', fontsize=9)
    ax.legend(fontsize=6, ncol=2, frameon=False); ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[2])
    im = ax.imshow(mass.T, aspect='auto', cmap='viridis', vmin=0)
    ax.set_yticks(range(len(mass_blocks)), [f'b{b + 1}' for b in mass_blocks], fontsize=7)
    ax.set_xticks(range(len(ts)), [f'{v:.2f}' for v in ts], rotation=45, fontsize=6)
    ax.set_xlabel('t', fontsize=8); ax.set_title('attention mass on the prefix', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.05)
    fig.suptitle(f'KV-prefix: pooling maps, scale and use by depth / noise level (iter {step})', fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches='tight')
    plt.close(fig)
    return path

def attn_res_figure(alpha, rows, cols, t_labels, path, step):
    """
    AttnRes mixing weights (rows: each sublayer's input and the final layer, cols: sources, blank = not available yet)
    at the noisiest, middle and cleanest diagnostic noise level, on a shared color scale.
    alpha: [t, rows, cols] numpy.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    picks = sorted({0, len(t_labels) // 2, len(t_labels) - 1})
    vmax = np.nanmax(alpha)
    fig, axes = plt.subplots(1, len(picks), figsize=(1.5 + 0.28 * len(cols) * len(picks), 1.5 + 0.22 * len(rows)), squeeze=False)
    for ax, i in zip(axes[0], picks):
        im = ax.imshow(np.ma.masked_invalid(alpha[i]), aspect='auto', cmap='viridis', vmin=0, vmax=vmax)
        ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=6)
        ax.set_yticks(range(len(rows)), rows, fontsize=6)
        ax.set_title(f't={t_labels[i]}', fontsize=9)
    fig.colorbar(im, ax=axes[0].tolist(), label='mixing weight')
    fig.suptitle(f'AttnRes depth-mixing weights, rows: input of each sublayer, cols: source (iter {step})', fontsize=9)
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    return path

def probe_heatmap(probes, blocks, ts, title, path):
    """
    Side-by-side k-NN and linear probe accuracy matrices (rows: block depth, cols: noise level t), values annotated.
    probes: {(block, t): {'knn': acc, 'linear': acc}}
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(2.5 + 1.6 * len(ts), 1.2 + 0.55 * len(blocks)), squeeze=False)
    for ax, kind in zip(axes[0], ('knn', 'linear')):
        m = np.array([[probes[(b, t)][kind] for t in ts] for b in blocks])
        im = ax.imshow(m, aspect='auto', cmap='viridis')
        for i in range(len(blocks)):
            for j in range(len(ts)):
                ax.text(j, i, f'{m[i, j]:.1f}', ha='center', va='center', fontsize=8,
                        color='white' if m[i, j] < (m.min() + m.max()) / 2 else 'black')
        ax.set_xticks(range(len(ts)), [f't={t:g}' for t in ts], fontsize=8)
        ax.set_yticks(range(len(blocks)), [f'block {b}' for b in blocks], fontsize=8)
        ax.set_title(f"{'k-NN' if kind == 'knn' else 'linear'} probe top-1 (%)", fontsize=9)
        fig.colorbar(im, ax=ax)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path

# -----------------------------------------------------------------------------
# timestep conditioning health (2026-12-17: pixel B's timestep MLP goes mostly dead between epochs 35 and 65)

@torch.no_grad()
def timestep_stats(net, n_t=201):
    """
    Scalars for the timestep MLP and how much the conditioning varies with t vs with the class, on the weights as they are:
    first-layer pre-activation quantiles over a t grid, the fraction < -5 and of units dead at every t (< -4), the variance of
    t_emb over t (absolute, relative to |t_emb|^2, its participation ratio), the t_emb-over-t vs y_emb-over-classes variance ratio,
    and the same ratio for the middle block's adaLN modulation (over t at the mean class embedding vs over classes at t = 0.5).
    """
    te, dev = net.t_embedder, next(net.parameters()).device
    t = torch.linspace(0, 1, n_t, device=dev)
    scale = getattr(te, 't_scale', 1.0)
    f = te.timestep_embedding(t * scale, te.frequency_embedding_size)
    h = te.mlp[0](f).float()
    e = te(t).float()
    q = torch.quantile(h.flatten()[:: max(1, h.numel() // 200000)], torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=dev))
    ec = e - e.mean(0)
    s = torch.linalg.svdvals(ec)
    var_t = ec.pow(2).sum(1).mean()
    Y = net.y_embedder.embedding_table.weight[: net.num_classes].float()
    var_y = (Y - Y.mean(0)).pow(2).sum(1).mean()
    out = {'tmlp/pre_p05': q[0], 'tmlp/pre_p25': q[1], 'tmlp/pre_p50': q[2], 'tmlp/pre_p75': q[3], 'tmlp/pre_p95': q[4],
           'tmlp/sat5': (h < -5).float().mean(), 'tmlp/dead': (h.max(0).values < -4).float().mean(),
           'tmlp/temb_var_t': var_t, 'tmlp/temb_var_t_rel': var_t / e.pow(2).sum(1).mean(),
           'tmlp/temb_eff_rank': s.pow(2).sum() ** 2 / s.pow(4).sum(), 'tmlp/var_t_over_var_y': var_t / var_y}
    blocks = getattr(net, 'blocks', None)
    if blocks is not None and hasattr(blocks[len(blocks) // 2], 'adaLN_modulation'):
        ada = blocks[len(blocks) // 2].adaLN_modulation
        dt = ada(e + Y.mean(0)).float()
        dy = ada(te(torch.full((1,), 0.5, device=dev)).float() + Y).float()
        out['tmlp/adaln_mid_var_t_over_var_y'] = (dt - dt.mean(0)).pow(2).sum(1).mean() / (dy - dy.mean(0)).pow(2).sum(1).mean()
    return {k: float(v) for k, v in out.items()}
