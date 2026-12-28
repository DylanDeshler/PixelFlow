"""torchrun support shared by the pixel and latent trainers."""
import inspect
import os
from contextlib import nullcontext
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def bind_cuda():
    # Before the trainers query bf16 support (which can create a context on GPU 0).
    if int(os.environ.get('WORLD_SIZE', '1')) > 1 and torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']))


class _TrainingStep(torch.nn.Module):
    """DDP owns only training forwards. Evaluation, EMA and state dicts use the originals."""
    def __init__(self, fn, modules):
        super().__init__()
        self.components = torch.nn.ModuleList(m for m in modules if m is not None)
        self.fn = fn

    def forward(self, *args):
        return self.fn(*args)


class Distributed:
    def __init__(self, device, microbatch):
        self.world = int(os.environ.get('WORLD_SIZE', '1'))
        self.active = self.world > 1
        self.rank = int(os.environ['RANK']) if self.active else 0
        self.primary = self.rank == 0
        self.device = device
        self.microbatch = microbatch
        if self.active:
            if microbatch < 1 or microbatch % self.world:
                raise ValueError(f'global microbatch {microbatch} must be divisible by WORLD_SIZE={self.world}')
            cuda = device.startswith('cuda')
            if cuda:
                self.device = f"cuda:{int(os.environ['LOCAL_RANK'])}"
                torch.cuda.set_device(self.device)
            # Rank zero may run long FID sweeps while peers wait.
            dist.init_process_group('nccl' if cuda else 'gloo', timeout=timedelta(hours=6))
        self.local = microbatch // self.world
        self.rows = slice(self.rank*self.local, (self.rank+1)*self.local)

    def split(self, array):
        # Input is in global microstep order. Preserve this order when accumulating.
        return array.reshape(-1, self.microbatch)[:, self.rows].reshape(-1)

    def wrap(self, fn, *modules, dynamic=False):
        if not self.active:
            return fn
        ids = [torch.cuda.current_device()] if self.device.startswith('cuda') else None
        # Class KV tables bypass the learned prefix position tensor in this repo.
        # DDP must account for it even though the unused set is identical on each rank.
        options = inspect.signature(DistributedDataParallel).parameters
        sync = 'forward_sync_buffers' if 'forward_sync_buffers' in options else 'broadcast_buffers'
        return DistributedDataParallel(_TrainingStep(fn, modules), device_ids=ids,
                                       find_unused_parameters=dynamic, gradient_as_bucket_view=True,
                                       **{sync: False})

    def global_features(self, hidden, pool):
        """One identical dispersive objective everywhere, preserving cross-rank pairs."""
        if not self.active:
            return hidden
        if pool == 'mean':
            hidden = hidden.float().mean(1, keepdim=True)
        h = hidden.contiguous()
        gathered = [torch.empty_like(h) for _ in range(self.world)]
        dist.all_gather(gathered, h.detach())
        # Each rank differentiates the whole loss wrt its local slice only. Compensate
        # for DDP averaging these partial derivatives rather than summing them.
        gathered[self.rank] = h.detach() + (h - h.detach()) * self.world
        return torch.cat(gathered)

    def accumulate(self, step, micro, count):
        return step.no_sync() if self.active and micro+1 < count else nullcontext()

    def mean(self, value):
        if not self.active:
            return value
        value = value.detach().float().clone()
        dist.all_reduce(value)
        return value / self.world

    def sync_limit(self, limit):
        if self.active:
            step = torch.tensor(limit, dtype=torch.long, device=self.device)
            dist.broadcast(step, src=0)
            return step.item()
        return limit

    def barrier(self):
        if self.active:
            dist.barrier()

    def close(self):
        if self.active:
            dist.destroy_process_group()


class PixelShard:
    """Shard after sorting, before disk reads. EpochSampler positions stay global."""
    def __init__(self, sampler, group):
        self.sampler = sampler
        self.rows = group.rows
        self.batch_size = group.local

    def next(self):
        return np.sort(self.sampler.next())[self.rows]
