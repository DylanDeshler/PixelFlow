"""Schedule and AdamW construction shared by the JiT trainer and differential test."""
import math
import torch


def make_adamw(no_decay, decay_groups, weighter_params, loss_weight_lr_mult,
               lr, aux_lr, weight_decay, beta1, beta2, device_type):
    return torch.optim.AdamW(
        [{'params': no_decay, 'weight_decay': 0.0, 'peak_lr': aux_lr, 'lr': aux_lr}]
        + [{'params': ps, 'weight_decay': weight_decay / m, 'peak_lr': aux_lr * m, 'lr': aux_lr * m} for m, ps in sorted(decay_groups.items())]
        + ([{'params': weighter_params, 'weight_decay': 0.0, 'peak_lr': lr * loss_weight_lr_mult, 'lr': lr * loss_weight_lr_mult}] if weighter_params else []),
        lr=lr, betas=(beta1, beta2), fused=device_type == 'cuda',
    )


def scheduled_lr(it, lr, iters_per_epoch, warmup_updates, warmup_epochs,
                 cooldown_from, cooldown_updates, lr_schedule, min_lr, epochs):
    # per-iteration version of JiT's schedule: linear warmup, then constant or half-cycle cosine
    if warmup_updates >= 0 and it < warmup_updates:
        return lr * it / warmup_updates
    epoch = it / iters_per_epoch
    if warmup_updates < 0 and epoch < warmup_epochs:
        return lr * epoch / warmup_epochs
    if cooldown_from >= 0 and it >= cooldown_from:
        return lr * max(0.0, 1.0 - (it - cooldown_from) / max(1, cooldown_updates))
    if lr_schedule == 'constant':
        return lr
    return min_lr + (lr - min_lr) * 0.5 * (1. + math.cos(math.pi * (epoch - warmup_epochs) / (epochs - warmup_epochs)))
