"""
Pre-cropped uint8 memmap datasets for JiT training.

JiT's training augmentation is just ADM center crop + random horizontal flip, so the crop
can be done once offline (prepare_jit_data.py) and flips applied per batch. Training then reads
raw uint8 arrays with no JPEG decoding, which keeps a single GPU fed easily.

Layout of a prepared dataset dir:
    images.u8       uint8 memmap [N, R, R, 3]
    labels.npy      int16 [N], remapped to 0..num_classes-1
    meta.json       {"n", "img_size", "num_classes", "classes", "imagenet_index"}
    fid_stats.npz   reference Inception stats (fid.py), and fid_stats_jit.npz for the official ImageNet 256/512 stats
"""

import os
import hashlib
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


def images_path(data_dir):
    """
    {data_dir}/images.u8, or a fast local copy of it when one is staged (fast_data.py): $JIT_FAST_DATA/{absolute data_dir}/
    images.u8, used only if it exists and is complete (same size), so a missing or partial copy falls back to the original.
    """
    orig = os.path.join(data_dir, 'images.u8')
    fast = os.environ.get('JIT_FAST_DATA')
    if fast:
        cand = os.path.join(fast, os.path.abspath(data_dir).lstrip(os.sep), 'images.u8')
        try:
            if os.path.getsize(cand) == os.path.getsize(orig):
                return cand
        except OSError:
            pass
    return orig


class MemmapImages:
    def __init__(self, data_dir):
        with open(os.path.join(data_dir, 'meta.json')) as f:
            self.meta = json.load(f)
        self.n = self.meta['n']
        self.img_size = self.meta['img_size']
        self.num_classes = self.meta['num_classes']
        self.images = np.memmap(images_path(data_dir), dtype=np.uint8, mode='r',
                                shape=(self.n, self.img_size, self.img_size, 3))
        self.labels = np.load(os.path.join(data_dir, 'labels.npy')).astype(np.int64)

    def __len__(self):
        return self.n

    def class_names(self):
        """
        Readable name per label, from torchvision's ImageNet-1k category list (standard class order, which both the
        HF label indices and sorted wnid folders follow). Older meta.json files without 'imagenet_index' assume in1k / every-10th in100.
        """
        if self.meta.get('class_names'): # datasets that name their own classes (prepare_toy_gaussians.py)
            return self.meta['class_names']
        from torchvision.models import ResNet50_Weights
        categories = ResNet50_Weights.IMAGENET1K_V1.meta['categories']
        index = self.meta.get('imagenet_index') or list(range(0, 1000, 1000 // self.num_classes))
        return [categories[i] for i in index]

    def get(self, idx):
        idx = np.sort(idx) # sorted reads are much friendlier to the page cache / disk
        return self.images[idx], self.labels[idx]

class TrainingStreams:
    """Independent per-microbatch draws, indexed by consumption, never by prefetch."""
    def __init__(self, seed, device, shard=None):
        self.shard = shard
        self.seed = seed
        self.generators = {k: torch.Generator(device=device) for k in ('flip', 'label', 'time', 'noise')}

    def at(self, key, microstep):
        # Mix the entire key, including low bits (CPU seeds can alias on high bits).
        key_bytes = f'jit-v1/{self.seed}/{microstep}/{key}'.encode('ascii')
        value = int.from_bytes(hashlib.blake2b(key_bytes, digest_size=8).digest(), 'little')
        return self.generators[key].manual_seed(value)

    def flip(self, microstep):
        gen = self.at('flip', microstep)
        if self.shard is not None:
            return torch.rand(self.shard.microbatch, device=gen.device, generator=gen)[self.shard.rows]
        return gen

    def diffusion(self, microstep):
        return tuple(self.at(k, microstep) for k in ('label', 'time', 'noise'))


class EpochSampler:
    """
    Shuffled without-replacement batches, reshuffling every epoch (drop_last semantics).
    """
    def __init__(self, n, batch_size, seed=0, indices=None, replay_accumulation=None):
        # indices: draw only these dataset rows (e.g. with held-out rows removed); default all n
        self.rows = np.arange(n) if indices is None else np.asarray(indices)
        self.n = len(self.rows)
        self.batch_size = batch_size
        self.seed = seed
        self.replay = replay_accumulation is not None
        self.limit = self.n
        if self.replay:
            # Drop any partial optimizer batch, even when a full microbatch fits.
            effective = batch_size * replay_accumulation
            self.limit = (self.n // effective) * effective
            if not self.limit:
                raise ValueError('Dataset smaller than one optimizer batch')
            self.seek(0, 0)
            return
        self.rng = np.random.default_rng(seed)
        self.epoch = 0
        self.perm = self.rows[self.rng.permutation(self.n)]
        self.pos = 0

    def seek(self, epoch, pos):
        # resume mid-run without replaying the run's first permutations: this epoch's order (and every later one) from a stream
        # seeded by (seed, epoch), starting `pos` rows in. (Before 2026-12-21 a resume restarted the stream from epoch 0's order.)
        self.epoch = epoch
        self.rng = np.random.default_rng([self.seed, epoch])
        self.perm = self.rows[self.rng.permutation(self.n)]
        self.pos = min(pos, self.n)

    def next(self):
        if self.pos + self.batch_size > self.limit:
            if self.replay:
                self.seek(self.epoch + 1, 0)
            else:
                self.epoch += 1
                self.perm = self.rows[self.rng.permutation(self.n)]
                self.pos = 0
        idx = self.perm[self.pos:self.pos + self.batch_size]
        self.pos += self.batch_size
        return idx

def flip_draw(n, device, generator):
    # The replay stream may carry a pre-sliced global draw from the trainer.
    if isinstance(generator, torch.Tensor):
        return generator
    return torch.rand(n, device=device, generator=generator)


class Prefetcher:
    """
    Background batch reader for a MemmapImages training set, for datasets larger than the page cache. A thread draws the
    next batches from the sampler (depth ahead) and fills reusable pinned buffers through a pool of reader threads with
    os.preadv, one read per run of consecutive rows: file reads release the GIL, so reading overlaps the whole training
    step (not just the forward), and many reads in flight reach the disk's throughput instead of paying its latency
    once per image. The kernel is told the access is random, so it doesn't read ahead (wasted bandwidth on random rows).
    next() returns what to_model_input(*data.get(sampler.next())) would: images [B, 3, R, R] in [-1, 1] on device
    (with random flips) and labels, rows in sorted index order as MemmapImages.get returns them.
    """
    def __init__(self, data, sampler, device, flip=True, workers=16, depth=3, aux=None):
        # aux: optional per-row array (e.g. each row's exemplar slot); next() then also sets self.last_aux for its batch
        self.data, self.sampler, self.device, self.flip, self.workers = data, sampler, device, flip, workers
        self.aux, self.last_aux = aux, None
        self.cuda = 'cuda' in str(device)
        self.row = data.img_size * data.img_size * 3
        self.fd = os.open(data.images.filename, os.O_RDONLY)
        if hasattr(os, 'posix_fadvise'):
            os.posix_fadvise(self.fd, 0, 0, os.POSIX_FADV_RANDOM)
        shape = (sampler.batch_size, data.img_size, data.img_size, 3)
        self.buffers = [torch.empty(shape, dtype=torch.uint8, pin_memory=self.cuda) for _ in range(depth + 1)]
        # labels in pinned buffers too: a pageable host-to-device copy synchronizes the stream before it starts (whatever
        # non_blocking says), which stalled every training step until the GPU drained its queue. Harmless when a step is
        # one compiled graph, costly when Python launches many small ops (compile_mode='blocks': ~2.5x slower)
        self.label_buffers = [torch.empty(sampler.batch_size, dtype=torch.int64, pin_memory=self.cuda) for _ in range(depth + 1)]
        self.aux_buffers = [torch.empty(sampler.batch_size, dtype=torch.int64, pin_memory=self.cuda) for _ in range(depth + 1)] if aux is not None else None
        self.copied = [None] * len(self.buffers) # CUDA event after each buffer's last host-to-device copy
        self.free, self.ready = queue.Queue(), queue.Queue()
        for k in range(len(self.buffers)):
            self.free.put(k)
        self.pool = ThreadPoolExecutor(workers)
        threading.Thread(target=self._run, daemon=True).start()

    def _read_rows(self, out, idx):
        # rows idx (sorted) of the file into out (contiguous uint8 rows), one preadv per run of consecutive rows
        i = 0
        while i < len(idx):
            j = i + 1
            while j < len(idx) and idx[j] == idx[j - 1] + 1:
                j += 1
            view, offset = memoryview(out[i:j].reshape(-1)), int(idx[i]) * self.row
            done = 0
            while done < len(view):
                n = os.preadv(self.fd, [view[done:]], offset + done)
                if n <= 0:
                    raise IOError(f'short read at byte {offset + done} of {self.data.images.filename}')
                done += n
            i = j

    def _run(self):
        try:
            while True:
                k = self.free.get()
                if self.copied[k] is not None:
                    self.copied[k].synchronize() # the GPU has finished copying this buffer's previous batch
                idx = np.sort(self.sampler.next())
                out = self.buffers[k].numpy()
                parts = np.array_split(np.arange(len(idx)), min(self.workers, len(idx)))
                for f in [self.pool.submit(self._read_rows, out[p[0]:p[-1] + 1], idx[p[0]:p[-1] + 1]) for p in parts if len(p)]:
                    f.result()
                self.label_buffers[k].numpy()[:] = self.data.labels[idx]
                if self.aux_buffers is not None:
                    self.aux_buffers[k].numpy()[:] = self.aux[idx]
                self.ready.put((k, None))
        except BaseException as e: # surfaced by next()
            self.ready.put((None, e))

    def next(self, flip_generator=None):
        k, err = self.ready.get()
        if k is None:
            raise RuntimeError('background data loading failed') from err
        if self.cuda: # both copies from pinned memory: truly asynchronous; the event marks when the buffers can be refilled
            x = self.buffers[k].to(self.device, non_blocking=True)
            y = self.label_buffers[k].to(self.device, non_blocking=True)
            if self.aux_buffers is not None:
                self.last_aux = self.aux_buffers[k].to(self.device, non_blocking=True)
            self.copied[k] = torch.cuda.Event()
            self.copied[k].record()
        else:
            x, y = self.buffers[k].clone(), self.label_buffers[k].clone()
            if self.aux_buffers is not None:
                self.last_aux = self.aux_buffers[k].clone()
        self.free.put(k)
        x = x.permute(0, 3, 1, 2)
        if self.flip:
            mask = flip_draw(x.shape[0], self.device, flip_generator) < 0.5
            x = torch.where(mask.view(-1, 1, 1, 1), x.flip(-1), x)
        return normalize(x.float().div_(255).mul_(2).sub_(1)), y

# -----------------------------------------------------------------------------
# data normalization: the space the model sees (noising, prediction, loss). 'pm1': pixels linearly in [-1, 1] (JiT);
# 'imagenet': per-channel (x01 - mean) / std with ImageNet's statistics (unit std per channel, zero mean on ImageNet).
# 'whiten': a fixed per-pixel colour transform from the data's principal colour axes (PCA of [-1, 1] pixel colours, E,
#           variances lam): model = diag(sqrt(lam_1 / lam_k)) E^T (x - mu). Luminance (axis 1) keeps its [-1, 1] scale, the
#           colour axes are scaled up to its variance, so all three emerge from the noise together (color_snr.py).
# Every space is model = A x + b per pixel (A 3 x 3). Set once per process (train_jit.py --data_norm, or from a checkpoint
# by jit_common.build_denoiser); every image entering the model goes through normalize() (to_model_input, the
# Prefetcher), every image leaving it through denormalize() (fid.to_uint8: samples, grids, FID); residual_to_pm1() maps a
# difference of model-space images back to [-1, 1] units (losses / diagnostics comparable across spaces).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_DATA_NORM = 'pm1'
_A = _B = _A_INV = None # numpy [3, 3], [3], [3, 3]

def whitening_params(images_uint8):
    # {'matrix', 'bias'} of the 'whiten' space from uint8 images [N, R, R, 3]
    x = images_uint8.reshape(-1, 3).astype(np.float64) / 127.5 - 1
    mu = x.mean(0)
    lam, E = np.linalg.eigh(np.cov((x - mu).T))
    order = np.argsort(lam)[::-1]
    lam, E = lam[order], E[:, order]
    A = np.diag(np.sqrt(lam[0] / lam)) @ E.T
    return {'matrix': A.tolist(), 'bias': (-A @ mu).tolist(), 'variances': lam.tolist()}

def set_data_norm(name, params=None):
    global _DATA_NORM, _A, _B, _A_INV
    assert name in ('pm1', 'imagenet', 'whiten'), f"data_norm must be 'pm1', 'imagenet' or 'whiten', got {name}"
    _DATA_NORM = name
    if name == 'pm1':
        _A = _B = _A_INV = None
        return
    if name == 'imagenet': # model = (x01 - mean) / std, x01 = (x + 1) / 2
        std, mean = np.array(IMAGENET_STD), np.array(IMAGENET_MEAN)
        A, b = np.diag(0.5 / std), (0.5 - mean) / std
    else:
        assert params is not None, "data_norm='whiten' needs its params (data_jit.whitening_params)"
        A, b = np.array(params['matrix']), np.array(params['bias'])
    _A, _B, _A_INV = A, b, np.linalg.inv(A)

def get_data_norm():
    return _DATA_NORM

def _apply(M, x, bias=None):
    # per-pixel channel map: M [3, 3] numpy, x [B, 3, H, W]
    Mt = torch.as_tensor(M, device=x.device, dtype=x.dtype)
    y = torch.einsum('ij,bjhw->bihw', Mt, x)
    return y if bias is None else y + torch.as_tensor(bias, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)

def normalize(x):
    # [-1, 1] images [B, 3, H, W] -> model space
    return x if _DATA_NORM == 'pm1' else _apply(_A, x, _B)

def denormalize(x):
    # model space -> [-1, 1]
    return x if _DATA_NORM == 'pm1' else _apply(_A_INV, x - torch.as_tensor(_B, device=x.device, dtype=x.dtype).view(1, 3, 1, 1))

def residual_to_pm1(r):
    # a model-space difference (e.g. x - x_pred) in [-1, 1] units (linear: the bias cancels)
    return r if _DATA_NORM == 'pm1' else _apply(_A_INV, r)

def to_model_input(x_uint8, flip, device, flip_generator=None):
    """
    uint8 [B, R, R, 3] numpy -> float [B, 3, R, R] in the model's data space (normalize(): [-1, 1] by default) on device,
    with optional random horizontal flips.
    """
    x = torch.from_numpy(x_uint8).pin_memory() if 'cuda' in str(device) else torch.from_numpy(x_uint8)
    x = x.to(device, non_blocking=True).permute(0, 3, 1, 2)
    if flip:
        mask = flip_draw(x.shape[0], device, flip_generator) < 0.5
        x = torch.where(mask.view(-1, 1, 1, 1), x.flip(-1), x)
    return normalize(x.float().div_(255).mul_(2).sub_(1))
