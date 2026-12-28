# Adapted from https://github.com/LTH14/JiT (commit cbc743a, MIT license, see LICENSE_JiT).
import torch
import torch.nn as nn
from model_jit import JiT_models


class Denoiser(nn.Module):
    def __init__(
        self,
        args
    ):
        super().__init__()
        self.net = JiT_models[args.model](
            input_size=args.img_size,
            in_channels=3,
            num_classes=args.class_num,
            attn_drop=args.attn_dropout,
            proj_drop=args.proj_dropout,
        )
        self.img_size = args.img_size
        self.num_classes = args.class_num

        self.label_drop_prob = args.label_drop_prob
        self.P_mean = args.P_mean
        self.P_std = args.P_std
        # split (two-piece) logit-normal: std P_std left of the mode (noisier), P_std_right right of it (cleaner); 0 = symmetric
        self.P_std_right = getattr(args, 'P_std_right', 0.0) or args.P_std
        self.t_eps = args.t_eps
        self.noise_scale = args.noise_scale

        # ema
        self.ema_decay1 = args.ema_decay1
        self.ema_decay2 = args.ema_decay2
        self.ema_params1 = None
        self.ema_params2 = None

        # generation hyper params
        self.method = args.sampling_method
        self.steps = args.num_sampling_steps
        self.cfg_scale = args.cfg
        self.cfg_interval = (args.interval_min, args.interval_max)

    def drop_labels(self, labels, generator=None):
        drop = torch.rand(labels.shape[0], device=labels.device, generator=generator) < self.label_drop_prob
        out = torch.where(drop, torch.full_like(labels, self.num_classes), labels)
        return out

    def sample_t(self, n: int, device=None, generator=None):
        if self.P_std_right == self.P_std:
            z = torch.randn(n, device=device, generator=generator) * self.P_std + self.P_mean
        else: # two-piece normal in logit space: a half-normal on each side of the mode, sides drawn in proportion to their std
            h = torch.randn(n, device=device, generator=generator).abs()
            right = torch.rand(n, device=device, generator=generator) < self.P_std_right / (self.P_std + self.P_std_right)
            z = self.P_mean + torch.where(right, h * self.P_std_right, -h * self.P_std)
        return torch.sigmoid(z)

    def forward(self, x, labels, *, streams=None, shard=None):
        if streams is None:
            labels_dropped = self.drop_labels(labels) if self.training else labels
            t = self.sample_t(x.size(0), device=x.device)
            e = torch.randn_like(x)
        else:
            label_gen, time_gen, noise_gen = streams
            if shard is None:
                labels_dropped = self.drop_labels(labels, label_gen) if self.training else labels
                t = self.sample_t(x.size(0), device=x.device, generator=time_gen)
                e = torch.empty_like(x).normal_(generator=noise_gen)
            else:
                # Draw in the original global shape and memory format so replay survives
                # changing GPU count, even for channels-last CUDA normal_ kernels.
                n, rows = shard.microbatch, shard.rows
                drop = torch.rand(n, device=x.device, generator=label_gen)[rows] < self.label_drop_prob
                labels_dropped = torch.where(drop, self.num_classes, labels) if self.training else labels
                t = self.sample_t(n, device=x.device, generator=time_gen)[rows]
                fmt = torch.channels_last if x.is_contiguous(memory_format=torch.channels_last) else torch.contiguous_format
                e = torch.empty((n,*x.shape[1:]), device=x.device, dtype=x.dtype, memory_format=fmt).normal_(generator=noise_gen)[rows]
        t = t.view(-1, *([1] * (x.ndim - 1)))
        e = e * self.noise_scale

        z = t * x + (1 - t) * e
        v = (x - z) / (1 - t).clamp_min(self.t_eps)

        x_pred = self.net(z, t.flatten(), labels_dropped)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)

        # l2 loss
        loss = (v - v_pred) ** 2
        loss = loss.mean(dim=(1, 2, 3)).mean()

        return loss

    @torch.no_grad()
    def generate(self, labels):
        device = labels.device
        bsz = labels.size(0)
        z = self.noise_scale * torch.randn(bsz, 3, self.img_size, self.img_size, device=device)
        timesteps = torch.linspace(0.0, 1.0, self.steps+1, device=device).view(-1, *([1] * z.ndim)).expand(-1, bsz, -1, -1, -1)

        if self.method == "euler":
            stepper = self._euler_step
        elif self.method == "heun":
            stepper = self._heun_step
        else:
            raise NotImplementedError

        # ode
        for i in range(self.steps - 1):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            z = stepper(z, t, t_next, labels)
        # last step euler
        z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
        return z

    @torch.no_grad()
    def _forward_sample(self, z, t, labels):
        # conditional
        x_cond = self.net(z, t.flatten(), labels)
        v_cond = (x_cond - z) / (1.0 - t).clamp_min(self.t_eps)

        # unconditional
        x_uncond = self.net(z, t.flatten(), torch.full_like(labels, self.num_classes))
        v_uncond = (x_uncond - z) / (1.0 - t).clamp_min(self.t_eps)

        # cfg interval
        low, high = self.cfg_interval
        interval_mask = (t < high) & ((low == 0) | (t > low))
        cfg_scale_interval = torch.where(interval_mask, self.cfg_scale, 1.0)

        return v_uncond + cfg_scale_interval * (v_cond - v_uncond)

    @torch.no_grad()
    def _euler_step(self, z, t, t_next, labels):
        v_pred = self._forward_sample(z, t, labels)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def _heun_step(self, z, t, t_next, labels):
        v_pred_t = self._forward_sample(z, t, labels)

        z_next_euler = z + (t_next - t) * v_pred_t
        v_pred_t_next = self._forward_sample(z_next_euler, t_next, labels)

        v_pred = 0.5 * (v_pred_t + v_pred_t_next)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def update_ema(self):
        source_params = list(self.parameters())
        for targ, src in zip(self.ema_params1, source_params):
            targ.detach().mul_(self.ema_decay1).add_(src, alpha=1 - self.ema_decay1)
        for targ, src in zip(self.ema_params2, source_params):
            targ.detach().mul_(self.ema_decay2).add_(src, alpha=1 - self.ema_decay2)
