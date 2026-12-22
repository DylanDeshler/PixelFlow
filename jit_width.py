"""B-anchored width transfer for the JiT/16 KV study. Opt-in only."""
import math
import re

BASE = 768
BLOCK_SPLITS = {'attn.qkv.weight': 3, 'attn.proj.weight': 1, 'mlp.w12.weight': 2,
                'mlp.w3.weight': 1, 'adaLN_modulation.1.weight': 6}
HIDDEN = {'t_embedder.mlp.2.weight', 'final_layer.linear.weight',
          'final_layer.adaLN_modulation.1.weight'}
FIXED = {'t_embedder.mlp.0.weight', 'x_embedder.proj1.weight', 'x_embedder.proj2.weight',
         'y_embedder.embedding_table.weight', 'kv_prefix_table.weight', 'kv_prefix_posemb'}


def rule(name, width):
    """Return optimizer, LR multiplier, decay eligibility, logical split."""
    ratio = BASE / width
    if name.endswith('.bias') or re.fullmatch(
            r'(blocks\.\d+\.(norm[12]|attn\.[qk]_norm)|final_layer\.norm_final)\.weight', name):
        return 'adamw', 1., False, 1
    if name in FIXED:
        return 'adamw', 1., True, 1
    if name in HIDDEN:
        return 'adamw', ratio, True, 1
    part = re.sub(r'^blocks\.\d+\.', '', name)
    if part != name and part in BLOCK_SPLITS:
        return 'muon', math.sqrt(ratio), True, BLOCK_SPLITS[part]
    raise ValueError(f'Unclassified JiT parameter {name}')


def initialize(net):
    """Apply once after construction, before EMA copies or checkpoint loads."""
    w = net.hidden_size
    patch = net.x_embedder.proj2.weight
    if tuple(patch.shape) != (w, 128, 1, 1) or net.final_layer.linear.out_features != 768:
        raise ValueError('Expected RGB JiT/16 with fixed 128-channel bottleneck')
    # Other hidden matrices already use Xavier with both dimensions growing,
    # or zero init. Fixed inputs and embedding tables keep their B scale.
    if w != BASE:
        net.t_embedder.mlp[2].weight.detach().mul_(math.sqrt(BASE / w))
        patch.detach().mul_(math.sqrt((128+w)/(128+BASE)))


def audit(net, muon, adamw, lr, wd):
    """Validate the actual groups, including groups restored by load_state_dict."""
    w = net.hidden_size
    pending = {id(p): n for n,p in net.named_parameters() if p.requires_grad}
    rows = {}
    for kind, opt in [('muon', muon), ('adamw', adamw)]:
        for group in opt.param_groups:
            if kind == 'muon' and group['adjust_lr'] != 'match_rms_adamw':
                raise ValueError('Expected RMS-matched Muon')
            for p in group['params']:
                name = pending.pop(id(p), None)
                if name is None:
                    raise ValueError('Unexpected or duplicated optimizer parameter')
                expected, mult, decay, split = rule(name, w)
                if (kind != expected or group.get('split', 1) != split
                        or not math.isclose(group['peak_lr'], lr*mult)
                        or not math.isclose(group['weight_decay'], wd/mult if decay else 0.)):
                    raise ValueError(f'Width transfer mismatch for {name} at width {w}')
                rows[name] = dict(optimizer=kind, peak_lr=group['peak_lr'],
                                  wd=group['weight_decay'], split=split, shape=list(p.shape))
    if pending:
        raise ValueError(f'Missing parameters {list(pending.values())}')
    return dict(width=w, reference_width=BASE, reference_lr=lr, reference_wd=wd, groups=rows)
