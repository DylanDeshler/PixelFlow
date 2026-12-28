"""
Use torchrun --standalone --nproc-per-node=2 train_jit.py for DDP. batch_size is the global microbatch. See DDP.md.

JiT (Li & He 2025) pixel-space flow matching on ImageNet with optional REPA alignment.

Model and denoiser are JiT's own code (model_jit.py, denoiser.py); this script replaces their
DDP training loop. Defaults follow JiT-B/16: AdamW (0.9, 0.95), no weight decay, base lr 5e-5
scaled to the effective batch (2e-4 at 1024), constant lr after 5 warmup epochs, EMA 0.9999 / 0.9996,
logit-normal t (-0.8, 0.8), x-prediction with v-loss.

Datasets come from prepare_jit_data.py into {data_root}/{dataset}. Settings come from config files and/or --key=value,
and the run directory is derived from them: {runs_root}/{dataset}/{model}/{changes}, e.g.
$ python train_jit.py config/jit_in100_128.py                                  -> runs/in100_128/jit-b16/base
$ python train_jit.py config/jit_in100_128.py --repa_encoder=dino_vitb16       -> runs/in100_128/jit-b16/repa-dino_vitb16
$ python train_jit.py config/jit_in100_128.py config/model_jit_s16.py          -> runs/in100_128/jit-b16_w384_h6/base
$ python train_jit.py config/jit_in100_128.py --repa_encoder=dino_vitb16 --init_from=resume   # same command + resume after preemption

FID (no CFG, fixed seed) is tracked during training; final CFG-swept numbers come from eval_jit.py.
With diag=True every FID eval also runs the data-efficiency diagnostics in diagnostics.py (needs the val split
and fid.py's feature files) and writes them to wandb and {out_dir}/diagnostics/.
"""

import os
import sys
import re
import time
import math
import uuid
import json
from contextlib import nullcontext
from torchinfo import summary

import numpy as np
import warnings
import torch
warnings.filterwarnings('ignore', message=r'\s*Online softmax is disabled') # torch.compile's note that it skipped one softmax fusion: harmless, and printed for every compiled graph

from data_jit import MemmapImages, EpochSampler, Prefetcher, to_model_input
from jit_common import build_denoiser, resolve_arch, describe_arch, run_dir, legacy_run_dir, ema_state_dicts, ema_weights, generate_and_score, save_labeled_grid, save_layout_grids, save_geometry_grid, save_geometry_live, plot_geometry_vs_t, GAUSS_DEFAULTS, model_cost, sampling_nfe
from fid import InceptionMetrics, load_ref_stats, precision_recall
from repa import FrozenEncoder, Projector, MaskedTransformerAdapter, BlockCapture, DispCapture, repa_loss, mta_loss, dispersive_loss
from balancer import GradientBalancer
from masking import TokenMasker, flow_loss
from loss_weighting import LossWeighting, image_power_spectrum
from muon import Muon, CombinedOptimizer
from jit_optim import make_adamw, scheduled_lr
import diagnostics as diag_lib
import alloc_eval as alloc_lib
from util.progress import bar
from phema import PowerEMA
import plot_trends
from progress_gif import make_progress_gifs

sys.stdout.reconfigure(line_buffering=True) # logs redirected to a file (the queues, nohup) show each line as it's printed

# -----------------------------------------------------------------------------
# I/O
runs_root = 'runs'
out_dir = '' # '' -> {runs_root}/{dataset}/{model}/{settings changed from these defaults}, see jit_common.run_dir
run_name = '' # optional tag appended to the derived out_dir (e.g. seed2)
eval_every_epochs = 10 # FID eval
save_every_epochs = 1 # overwrite ckpt.pt
keep_ckpt_every_epochs = 0 # also keep ckpt_{iter}.pt (EMA1 weights only, ~0.5 GB for JiT-B) for eval_jit.py / eval_linear.py; 0 = off
# run length by updates or by compute (the scaling study); each overrides epochs
keep_ckpt_at_eval = True # keep ckpt_{iter}.pt (EMA1 + what rebuilds the model) and a post-hoc EMA snapshot at every eval
max_updates = 0 # > 0: exactly this many optimizer updates
# in-loop guided FID (the study's predictions): at every eval, guided FID of the post-hoc EMA guided_eval_std (one of the tracked
# phema_stds, used directly: no reconstruction) with a small CFG search: 6 scales the first time (jit_common.cfg_search from
# g = 3, in log strength), then jit_common.cfg_track: the previous best's strength (g - 1) x 0.8 / 1 / 1.25, stepping further while the best is
# at an end (up to 6 scales), so the moving optimum stays bracketed; logged as val/guided_fid and val/guided_cfg
guided_eval = False
guided_eval_images = 2000
guided_eval_std = 0.10
# predictions and the tuning candidates' stopping rule (predict_fid.py): every eval logs pred/fid_at_target and
# pred/guided_at_target (the curves so far, fitted, at settle_target_epochs full-data epochs). With settle_tol > 0 (a tuning
# candidate) the run stops once its guided prediction changed < settle_tol between consecutive evals settle_patience times
# (after settle_min_epochs), or when it is above settle_kill (worse than the search's best), or at settle_max_epochs
settle_target_epochs = 100.0
settle_tol = 0.0
settle_patience = 2
settle_min_epochs = 20.0
settle_max_epochs = 50.0
settle_kill = 0.0
converge_tol = 0.0 # > 0: stop once training has converged by the run's own curve (jit_common.converged): in-loop FID improved by
                   # less than this (relative) over the last converge_window of training at converge_patience consecutive evals.
                   # epochs / max_updates / budget_pflops then only cap the run
converge_window = 0.3333
converge_patience = 2
converge_min_epochs = 20.0 # never stop before this many epochs
budget_pflops = 0.0 # > 0: as many updates as fit in this training compute (updates x effective batch x 3 x measured forward FLOPs)
budget_keep = '' # milestones as fractions of the run, e.g. '1/16,1/8,1/4,1/2,1': each gets an eval, a kept ckpt_{iter}.pt and a
                 # post-hoc EMA snapshot (so a budget is never evaluated with later weights)
train_frac = 1.0 # nested class-stratified training subset (subsets.py): 1, 0.5, 0.25, 0.125, pinned to {data_dir}/subsets/
log_interval = 100
profile_steps = 0 # > 0: profile this many training steps (after 5 warm-up steps) with torch.profiler and print the top GPU ops by self
                  # time (also {out_dir}/profile_trace.json for chrome://tracing / Perfetto). A diagnostic
phase_timing = 0 # > 0: time this many training steps phase by phase (GPU synchronized around each phase, after 5 warm-up steps)
                 # and print the averages once: data / forward / backward / optimizer / EMA. A diagnostic: it removes overlap
eval_only = False # if True, script exits right after one FID eval (use with init_from='resume')
init_from = 'scratch' # 'scratch' or 'resume'
# wandb logging
wandb_log = True
wandb_project = 'pixelflow'
wandb_run_name = '' # defaults to the run's path under runs_root
# data
data_root = os.environ.get('JIT_DATA_ROOT', '/data') # where prepare_jit_data.py wrote the datasets (or set $JIT_DATA_ROOT)
dataset = 'in100_128' # in100_128, in100_256, in1k_128, in1k_256, ... (a directory under data_root)
data_dir = '' # '' -> {data_root}/{dataset}; set it to use a dataset outside data_root
gradient_accumulation_steps = 1
batch_size = 1024 # micro batch; effective batch = batch_size * gradient_accumulation_steps (JiT uses 1024)
data_workers = 16 # background reader threads filling pinned buffers ahead of training (data_jit.Prefetcher), for
                  # datasets bigger than the page cache; 0 = read each batch on the main thread during the forward
data_prefetch = 3 # batches read ahead
# model: a JiT preset, optionally with any architecture field overridden (-1 keeps the preset's value)
model = 'JiT-B/16' # JiT-B/16, JiT-B/32, JiT-L/16, JiT-L/32, JiT-H/16, JiT-H/32, PixelDiT-B/16, -L/16, -XL/16 (model_pixeldit.py), or QuadJiT-B/32-8 (model_quadtree.py)
depth = -1
hidden_size = -1
num_heads = -1
patch_size = -1
bottleneck_dim = -1 # width of the low-rank patch embedding
in_context_len = -1 # number of in-context class tokens (0 disables them)
in_context_start = -1 # block where the in-context tokens are prepended
mlp_ratio = -1.0
# QuadJiT (model_quadtree.py, research_proposal_fixed_budget_quadtree_patch_allocation.md): exactly quad_tokens multi-scale
# patches per image (patch_size is the finest level; 3 levels = 32 / 16 / 8 px at 128px), placed by a router
quad_tokens = 64 # K = N0 + 3m: 64 / 100 / 160 (at 128px: K=64 with the uniform router is uniform 16px patches, K=256 uniform 8px)
quad_levels = 3
quad_router = 'uniform' # 'dino' (frozen DINOv2 on the baseline's estimate), 'pixel' (its gradient energy), 'random', 'uniform'
quad_route_baseline = '' # dino / pixel: checkpoint of a uniform JiT whose clean-image estimate is routed on (EMA1 weights)
quad_route_dino = 'dinov2_vitb14_reg' # torch.hub DINOv2 model, run at one DINO patch per finest patch (224px at 128 / 8px)
quad_route_t_min = 0.0 # > 0: below this t the layout is the neutral coarse-first one (uniform 16px at K=64) instead of routed
quad_gate_tau = 1.0 # temperature of the PCA-1 foreground gate (on standardized projections)
quad_pos = 'integrated' # absolute position: 'integrated' (footprint-integrated sin-cos) or 'center' (sin-cos at the centre)
quad_rope = 'plain' # RoPE on the physical centres: 'plain', or 'integrated' (rotary pairs damped by sinc(w width / 2))
quad_area_bias = True # proportional attention: + log(token area) on every key's logits
quad_level_embed = True # learned level embedding
quad_route_every = 1 # sampling only: re-route every N network calls (heun makes 2 per step); training always routes
# GaussJiT (model_gauss.py): tokens are oriented, scaled patches placed by a small conv placer on the noisy input (same
# forward pass, trained by the denoising loss), anchored on a grid of spacing patch_size (GaussJiT-B/16: 64 tokens at 128px)
gauss_extent = 0.75 # initial frame half-size / patch_size (0.75: frames 1.5x the anchor spacing, overlapping by a quarter each side)
gauss_basis = 0 # cosine basis functions per axis for a token's encoder and head (0: 2 * extent * patch_size, the initial frame's width:
                # lossless at init); rescale --bottleneck_dim with it (JiT's 6x compression: 128 * (basis / 16)^2)
gauss_max_offset = 0.25 # centre offset bound / patch_size (tanh)
gauss_scale_range = 1.33 # half-size bounds: extent * patch_size * [1 / scale_range, scale_range] per axis
gauss_scale_max = 0.0 # > 0: a separate upper bound (frames grow to extent * patch_size * scale_max; the lower bound is unchanged)
gauss_max_rotation = 0.0 # rotation bound (radians); 0: axis-aligned frames, separable basis (~2.5x cheaper per step than rotating)
gauss_sigma = 0.3 # blending Gaussian width in frame units (normalized over tokens: every pixel covered)
gauss_encoder_window = 'box' # 'gauss': the encoder weights each frame's pixels by a Gaussian (smooth in the geometry: shape gradients from the encoder too)
gauss_encoder_sigma = 0.0 # its width in frame units (0: gauss_sigma)
gauss_decoder_extent = 0.0 # the decoder's frames, half-size / patch_size (0: gauss_extent): e.g. 0.5 encoder (JiT's patches) + 0.75 decoder
gauss_decoder_basis = 0 # the decoder's basis per axis (0: its frame width in pixels when gauss_decoder_extent is set, else gauss_basis)
gauss_scale_jitter = 0.0 # training only: std of noise on each token's log-scales (~0.1-0.15: gradients across flat regions of the loss)
gauss_placer = 'conv' # 'conv': stride-4 conv + 3x3 blocks, average pooled to the anchors (~32px receptive field per token);
                      # 'convnext': ConvNeXt blocks (7x7 depthwise) at stride 4 and on the anchor grid, a linear readout of each anchor cell (whole image)
gauss_placer_width = 64 # channels (convnext: at stride 4; twice this on the anchor grid)
gauss_placer_depth = 2 # blocks at stride 4
gauss_placer_grid_depth = 2 # convnext: blocks on the anchor grid
gauss_placer_stride = 4 # convnext: stride of its first blocks (8: 4x fewer positions, the cheaper option)
gauss_area_bias = True # + log(frame area / initial area) on every key's logits
gauss_shape_embed = True # learned embedding of (log scales, rotation), added to the tokens
gauss_fused = 'auto' # CUDA Triton kernels for the input / output layers (faster and less memory than PyTorch, rotated or not): 'auto' / 'always' (on CUDA), 'never'
pixel_depth = -1 # PixelDiT: number of pixel-level (PiT) blocks
pixel_dim = -1 # PixelDiT: per-pixel token width
pixeldit_prediction = 'x' # PixelDiT: 'x' (this repo's x-prediction) or 'v' (the paper's velocity output)
attn_res = 'none' # 'full' | 'block': Attention Residuals (arXiv 2603.15031), softmax mixing over depth instead of the plain residual sum
attn_res_block_size = 0 # block only: JiT blocks per AttnRes block; 0 -> about 8 blocks (the paper's default)
dcae_stem = False # DC-AE style residual conv branches before the patch embedding (full resolution and the 4px level), zero-init gates
dcae_head = False # DC-AE style residual conv branches on the predicted image (token level and the 4px level), zero-init gates
dcae_trunk_head = False # with skip_final_layer: the trunk-only prediction gets its own DC-AE head (dcae_head is the sampled path's)
dcae_norm = 'channel' # DC-AE branch norm: 'channel' (per pixel across channels; drops pixel brightness in the 3-channel stem branch) or 'group' (GroupNorm, as DC-AE)
dcae_width = 128 # hidden channels of the DC-AE branches (the full-resolution stem branch uses width / 4)
dcae_kernel2 = 1 # kernel of each DC-AE branch's second conv (the first is 3x3)
layernorm = False # every RMSNorm in the network (block pre-norms, QK-norm, final layer, AttnRes keys, DC-AE branches) becomes a LayerNorm
patch_overlap = 0 # pixels each patch overlaps its neighbours on every side, in the patch embedding and the output (overlap-add)
head_overlap = 0 # the output side only: each token predicts a (patch + 2 * head_overlap)^2 patch, overlap-added (a transposed conv with stride patch)
overlap_window = 'box' # overlap-add blend weights (patch_overlap / head_overlap): 'box' = mean of the overlapping predictions, 'linear' = each token's weight ramps to 0 across its overlap strips (trapezoid, partition of unity)
skip_pathway = False # full-rank input patches merged into the trunk's output before the final layer, behind a gate from the conditioning (zero-init)
skip_head_blocks = 0 # skip_pathway only: JiT blocks after the merge, so input detail can be combined with trunk features
skip_residual = False # with skip_final_layer: the with-skip prediction = trunk prediction (detached) + a correction from the skip branch's final layer
skip_final_layer = False # skip_pathway + skip_stop_grad: the with-skip prediction gets its own final layer (trunk trained exactly as vanilla when injected after the trunk)
skip_stop_grad = False # skip_pathway only: also train the trunk-only prediction; the skip branch's loss stops at the injection point (trunk trained as vanilla JiT)
skip_pathway_drop_prob = 0.0 # skip_pathway only: in training, drop the skip for this fraction of samples (the trunk then reconstructs them alone)
skip_decoder = 'linear' # skip_pathway: 'linear' (gated skip tokens + a linear final layer) or 'pixel' / 'subpatch' (a decoder of the raw noisy pixels, one token per pixel / per 4x4 block, modulated per token by its patch's trunk token; needs skip_stop_grad)
skip_decoder_dim = 0 # decoder token width; 0 -> 16 for pixel, 64 for subpatch
skip_decoder_blocks = 2 # decoder blocks (PixelDiT-B uses 2 pixel-level blocks)
skip_decoder_rank = 0 # > 0: low-rank (cond -> rank -> per-token modulation) projections, instead of full ones
skip_decoder_conv = False # a 3x3 conv over neighbouring decoder tokens in each block (crosses patch boundaries)
attn_gate = 'none' # gated attention (Qiu et al. 2025): SDPA's output times 2 sigmoid(x W + b) from each token's attention input, per
                   # head ('head') or per channel ('elem'); starts at exactly 1. Lets a head switch off per token (no need for sinks)
in_context_cond = True # False: the in-context tokens are register tokens (learned per-token embedding only, no class embedding),
                       # same count and entry block: what in-context tokens buy beyond being more tokens
in_context_class_tokens = False # the in-context tokens from a learned per-class table (the kv_prefix_class_tokens table, entering
                                # the residual stream at in_context_start instead of as keys / values): same parameters as the KV table
kv_prefix_len = 0 # > 0: this many conditioning tokens as extra keys / values only: JiT's in-context tokens frozen at their input value
                  # (class embedding + learned per-token embedding), read by each block from kv_prefix_start through its own
                  # norm / adaLN / key-value projections; never updated (no queries, MLP or residual): the in-context ablation
kv_prefix_depth = False # kv_prefix: each reading block adds its own learned offset to the prefix tokens (zero at init: starts as the shared prefix)
t_scale = 1.0 # t is multiplied by this before the timestep embedder's sinusoids (1000: DiT's convention; 1: JiT's, t in [0, 1])
kv_prefix_class_tokens = False # the prefix tokens are a learned table of kv_prefix_len tokens per class (+ the null label for CFG)
                               # instead of class embedding + shared vector; adaLN keeps its own class embedding
kv_prefix_exemplar_n = 0 # > 0: exemplar memory, the prefix built from N exemplar images per class (prepare_exemplars.py
                         # --n_medoids=N writes {data_dir}/exemplars_dinov2_vitb14_N{N}.npz): M = kv_prefix_len / K of them read
kv_prefix_exemplar_k = 4 # tokens per exemplar, pooled from its 16 x 16 DINOv2 patch grid (a square: 1, 4, 9, 16, ...)
kv_prefix_exemplar_policy = 'exclude' # exemplar images: 'exclude' (all images trained on; a sample that is itself an exemplar draws its
                                      # memory from its class's other N - 1), 'holdout' (exemplar images removed from training), 'none'
kv_prefix_t_bands = 0 # > 1 (with kv_prefix_class_tokens): a joint (class, noise level) memory, this many independent token sets
                      # per class, evenly spaced in the training t distribution's CDF from t = 0 to t = 1; a sample reads the
                      # interpolation of the two neighbouring sets
kv_prefix_mlp = 0.0 # > 0: prefix tokens = SwiGLU-MLP(RMSNorm(class + learned vector)) with this hidden ratio (4 = the trunk's): class-specific
                    # prefix specialties from shared parameters; no residual. 0 = the plain sum class + vector
kv_prefix_pool = 'none' # kv_prefix: each prefix token also carries a pooled image summary, scaled by a per-block function of t (zero at init):
                        # 'static' (pooled once at kv_prefix_start) or 'layer' (re-pooled at every reading block from its input)
kv_prefix_pool_init = 0.02 # std of the pooling logits / queries at init (attn: ~ the logits' std); the model starts the same either way
kv_prefix_pool_mode = 'spatial' # 'spatial' (learned content-independent weights over the patches) or 'attn' (learned queries vs the patches)
kv_prefix_start = -1 # first block reading the prefix (0-indexed); -1 = the model's in_context_start (4 for JiT-B)
tail_blocks = 0 # > 0: a Perceiver tail of this many cross-attention blocks, added to the final layer's image as a zero-initialized
                # residual: queries at tail_query_patch sub-patches, started from the linear prediction, read every trunk token
                # (full receptive field per pixel; model_jit.PerceiverTail). 0 = JiT as is
tail_query_patch = 4 # pixels per query side (divides patch_size): (img_size / tail_query_patch)^2 queries
tail_dim = 256 # the queries' width (keys / values projected down from hidden_size)
tail_heads = 0 # 0 -> tail_dim / 64
tail_head_dim = 0 # per-head width; 0 -> tail_dim / tail_heads. Set it to add heads without widening the queries (attention inner
                  # width = tail_heads x tail_head_dim; keys / values come from the 64 trunk tokens, so heads are cheap)
tail_keys = 'shared' # 'shared': the tail reads the final layer's tokens (with full AttnRes, its depth mix); 'own': each tail block
                     # reads its own learned depth mix of the trunk (needs attn_res='full'), so it needn't share the final layer's
tail_query_pos = 'sincos' # the queries' position tokens: 'sincos' (fixed), 'learned' (an independent trainable token per query,
                          # normal(0.02) init) or 'learned_sincos' (trainable, initialized from the sin-cos table)
tail_mlp_ratio = 4.0 # the tail blocks' SwiGLU width (x tail_dim); 0 = attention only (the MLP is ~3/4 of the tail's FLOPs)
tail_checkpoint = False # run the tail's queries in tail_chunks chunks, each recomputed in the backward, instead of keeping their
                        # activations (implementation only: same result and run name; a 4px tail at width 256 keeps ~12 GB per block
                        # at batch 1024; costs one extra tail forward)
tail_chunks = 8 # with tail_checkpoint: only one chunk's activations are alive at a time
skip_decoder_modulation = True # False: decoder blocks are plain residual MLP blocks, without the per-token adaLN from the trunk tokens
skip_decoder_attnres = False # each decoder block conditions on its own AttnRes mix of the (detached) trunk sources instead of the trunk output (needs attn_res)
skip_inject_block = 0 # skip_pathway only: 0 -> after the trunk; -k -> before the last k blocks; k -> after block k
gated_bottleneck = False # add a full-rank patch embedding behind a gate from the conditioning (zero-init: starts as the bottleneck)
attn_res_adaln = False # adaLN on the AttnRes queries from the conditioning (time + class), one shared projection (~1.2M params on JiT-B)
gate_init = 'zero' # 'zero' (JiT's adaLN-Zero) or 'pixart': gated branches start as identities via zero output weights and small random gates
adaln_single = False # adaLN-single (PixArt-alpha): one modulation projection shared by all blocks + a learned table per block (~40M fewer params on JiT-B)
attn_dropout = 0.0
proj_dropout = 0.0
# flow matching
P_mean = -0.8
P_std = 0.8
data_norm = 'pm1' # data space the model works in: 'pm1' (pixels in [-1, 1], JiT); 'imagenet' (per-channel (x - mean) / std:
                  # ~2.2x the data scale of pm1, so at the same noise_scale the SNR rises ~4.9x; --noise_scale=1.106 keeps
                  # the average SNR of pm1's 0.5 at 128px: 0.5 / (2 x 0.226)); 'whiten' (decorrelated colour axes scaled to
                  # luminance's variance, measured from the training data: luminance as in pm1, colour emerges with it)
loss_space = 'model' # 'model': the v-loss in the data space; 'pm1': the residual mapped back to [-1, 1] units first (with
                     # data_norm != 'pm1': changes the noising only, errors weighted as in pm1)
P_std_right = 0.0 # > 0: split logit-normal t, std P_std on the noisy side of the mode and P_std_right on the clean side (0 = symmetric)
t_eps = 5e-2
input_perturb = 0.0 # DDPM-IP: the training input's noise gets an extra Gaussian of this relative size (target unchanged), so the model
                    # learns to correct slightly-off inputs like its own sampling steps produce (exposure bias); 0 = off, paper ~0.1
noise_scale = 0.0 # 0 -> img_size / 256, JiT's resolution rule (1.0 at 256, 2.0 at 512)
token_sizes = '' # 'coarse,fine' (e.g. '16,8', coarse = the model's patch size): two token sizes on one trunk, each training
                 # sample's size drawn in proportion to the fine tokens' measured loss gain at its noise level (model_jit.TokenAllocation)
fine_frac = 0.25 # the token budget: the share of each batch on fine tokens (and the default share of sampling calls)
alloc_floor = 0.1 # exploration: every noise level keeps this x the mean gain as weight, so both sizes stay trained everywhere
alloc_gain = 'rel' # 'rel' ((L_coarse - L_fine) / L_coarse, unit-free) or 'abs'
loss_freq_weight = 'none' # 'wiener': weight the residual's frequencies by their Wiener gain at each noise level, normalized per level (loss_weighting.py);
                          # 'table': by the share a trained model recovers instead (--loss_freq_table, from build_freq_table.py)
loss_freq_table = '' # JSON from build_freq_table.py, for loss_freq_weight='table'
loss_t_weight = 'none' # 'learned': EDM2-style learned per-noise-level weight (loss L / e^u(t) + u(t)); the logged loss then includes u
loss_weight_normalize = False # learned weight: divide by the batch mean so the gradient keeps the plain loss's scale; False = EDM2's form (as the first in1k run)
loss_weight_lr_mult = 50.0 # the learned weight's lr / lr: u(t) must travel to log E[L | t] (~-3..1), too slow at the model's lr
label_drop_prob = 0.1
# optimizer
epochs = 200
warmup_epochs = 5
warmup_updates = -1 # >= 0: linear warm-up over this many updates instead of warmup_epochs
blr = 2e-4 # base lr per 1024 images
# muP-style width transfer on top of match_rms Muon (its updates have AdamW-like magnitudes, so muP's Adam rules apply): with
# mup_base_width > 0, every matrix whose fan-in grows with width (the Muon block matrices, the readout and its modulation, the
# second time-embedding layer; the bottleneck's second projection by the bottleneck's own ratio) trains at lr x base / width,
# its weight decay x width / base (lr x wd, the averaging timescale, unchanged); embeddings, the class / in-context tables, the
# pixel input projection, biases and gains keep theirs. At width = base every multiplier is 1 (runs tuned there are unchanged)
jit_width_transfer = False # B-anchored JiT/16 KV initialization and optimizer validation
mup_base_width = 0 # 0 = off
mup_muon = 'spectral' # the Muon matrices' width rule. 'spectral' (2026-12-17): lr x sqrt(base / width), weight decay x sqrt(width / base)
                      # (lr x wd fixed). match_rms Muon's update 0.2 sqrt(max(A, B)) O is full-rank, so its spectral norm grows as
                      # sqrt(width) x lr; the spectral muP condition (update spectral norm ~ sqrt(fan_out / fan_in), width-independent)
                      # then needs lr ~ 1 / sqrt(width). 'adam' = AdamW's muP rule (lr x base / width) as used before 2026-12-17: it
                      # shrank the hidden weights by ~1/sqrt(2) per width doubling (measured: qkv RMS x sqrt(fan_in) 2.35 / 1.59 / 1.08
                      # at W192 / S / B). The AdamW groups keep muP's Adam rules either way (their updates are effectively low-rank)
mup_base_bottleneck = 0 # the base width's bottleneck (0 = this run's: no bottleneck rescaling)
aux_lr_mult = 1.0 # with Muon: the AdamW groups' lr (embeddings incl. the class-prefix table, patch embedding, readout, norms, biases) = lr x this
lr_schedule = 'constant' # 'constant' or 'cosine'
min_lr = 0.0
branch_src = '' # a decay branch from a kept checkpoint (which hold no raw weights or optimizer state): start at branch_step of the run in
branch_step = -1 # branch_src from its post-hoc EMA at sigma_rel branch_std (rebuilt from its snapshots); the tracked power EMAs are rebuilt
branch_std = 0.02 # exactly at that step (snapshots of those widths exist there); the optimizer starts fresh. Resuming a branch is a normal resume
cooldown_from = -1 # >= 0: from this update on, the lr (all groups) decays linearly to 0 over cooldown_updates (a warmup-stable-decay
cooldown_updates = 0 # cooldown, e.g. branched from a constant-lr run's checkpoint to test whether its plateau is the lr's noise floor)
weight_decay = 0.0
beta1 = 0.9
beta2 = 0.95
optimizer_type = 'adamw' # 'adamw' (JiT) or 'muon': Muon for the 2D weight matrices inside the transformer blocks, AdamW for everything else
muon_adjust_lr = 'match_rms_adamw' # 'match_rms_adamw' (Moonshot: update RMS matched to AdamW, Muon uses the AdamW lr and weight_decay)
                                   # or 'original' (Keller Jordan: muon_lr / muon_weight_decay below)
muon_lr = 0.02 # used with 'original' or muon_independent
muon_independent = False # use muon_lr and muon_weight_decay even with match_rms_adamw
muon_weight_decay = 0.0 # used with 'original' or muon_independent
muon_momentum = 0.95 # reference default, Nesterov
muon_ns_steps = 5 # Newton-Schulz iterations, reference default
muon_split_fused = True # orthogonalize fused weights per component: qkv -> q, k, v; SwiGLU w12 -> w1, w2; adaLN -> its 6 projections
muon_adaln = True # adaLN modulation projections on Muon (2D hidden weights) or, if False, on AdamW (keeps their zero init gentle)
grad_clip = 1.0
ema_decay1 = 0.9999
ema_decay2 = 0.9996
fixed_eval_epochs = '' # comma-separated epochs to export EMA2 and an additional 0.9998 EMA for fixed-window comparisons
phema_stds = '' # post-hoc EMA (EDM2, phema.py): power-function EMAs to track, e.g. '0.05,0.10' (sigma_rel: window as a fraction of
                # training so far); '' = off. Alongside JiT's EMA1 / EMA2, which stay as they are. posthoc_ema.py then builds
                # any sigma_rel from the snapshots and scores it
phema_every_epochs = 1 # snapshot interval: {out_dir}/phema/phema-{iter}-{sigma}.pt, ~0.5 GB each for JiT-B in float32 (every
                       # ~10 epochs for a 600-epoch run)
phema_dtype = 'float32' # snapshot storage: 'float32' or 'bfloat16' (half the disk; reconstruction coefficients can be large and of
                        # both signs, so float32 is the safe default)
ema_warmup = True # decay = min(decay, (1+step)/(10+step)); False is JiT's update (full decay from step 0)
# representation alignment ('' disables). see repa.py for the encoders and the two adapters
repa_encoder = '' # e.g. timm:vit_base_patch14_dinov2.lvd142m (PixelREPA's DINOv2 setup), dinov2_vitb14, dino_vitb16
repa_adapter = 'mlp' # 'mlp' (REPA's MLP projector; hurts JiT per Shin et al. 2026) or 'mta' (PixelREPA's Masked Transformer Adapter)
repa_depth = 4 # align the output of this block (1-indexed); JiT-B's in_context_start, the block PixelREPA uses
disp_weight = 0.0 # Dispersive Loss (Wang & He 2025, repa.dispersive_loss): weight lambda, 0 = off (the paper: 0.5; their PyTorch code: 0.25)
disp_temp = 0.5 # its temperature tau (the paper: 0.5; their PyTorch code: 1.0)
disp_blocks = '' # blocks whose outputs it disperses (1-indexed): '' -> depth // 4 (the paper's default, block 3 of JiT-B's 12), a comma list, or 'all' (averaged)
disp_kind = 'infonce_l2' # 'infonce_l2' (best in the paper), 'infonce_l2n' (on unit-RMS features per sample: scale-invariant), 'infonce_l2s'
                          # (on batch-standardized features: scale- and translation-invariant), 'infonce_cos', 'hinge', 'covariance'
disp_group = 0 # > 0: the dispersive loss within groups of this many samples, averaged (the paper's per-GPU ~32); 0 = the whole batch
disp_pool = 'none' # 'none' (the paper: every token flattened) or 'mean' (one vector per image, tokens averaged; see repa.dispersive_loss)
disp_balance = 0.0 # > 0: instead of the fixed weight, EnCodec's gradient balancer at the block: the dispersive loss gets this share
                   # of the gradient into the blocks below (the diffusion loss gets 1 - share); disp_weight is then ignored (one block only)
repa_coeff = -1.0 # alignment loss weight; -1 -> the method's published value: 0.5 for mlp (REPA), 0.1 for mta (PixelREPA)
repa_proj_dim = 2048 # mlp only: projector width (REPA)
repa_mask_ratio = 0.2 # mta only: fraction of adapter-input tokens masked (PixelREPA)
repa_adapter_depth = 2 # mta only: transformer blocks in the adapter (PixelREPA)
# MAE-style token masking (masking.py): same loss, masked patches predicted from context. 0 disables
mask_ratio = 0.0 # fraction of patches replaced by a learned mask token in a masked sample
mask_prob = 0.0 # fraction of each batch that is masked (the rest trains unmasked, as at inference)
mask_weighting = 'effective_t' # 'effective_t' (masked patches weighted as t=0) or 'jit' (sampled-t weight for all patches)
# FID eval during training
fid_num_images = 10000 # must be divisible by the number of classes
fd_dino = False # also FD-DINOv2 of the eval samples ('val/fd_dino'; dino_fd.py, reference: 10 train images per class, cached in data_dir)
fid_cfg = 1.0
fid_interval_min = 0.1
fid_interval_max = 1.0
sample_cfg = 3.0 # also save a sample grid (one batch, no FID) at this CFG scale; 0 disables
sample_interval_min = 0.1 # CFG interval for that grid: guidance applied only for t in [min, max]
sample_interval_max = 1.0
sampling_method = 'heun' # 'heun' / 'euler' (ODE, JiT) or 'ancestral' (stochastic, DDIM's eta family; 1 call per step vs heun's 2)
sampling_eta = 1.0 # 'ancestral' only: fresh-noise level per step, 1 = DDPM's ancestral sampler, 0 = deterministic (= euler)
num_sampling_steps = 50
time_schedule = 'uniform' # sampling time grid: 'uniform' (JiT), 'shift' (FLUX/SD3-style, uses P_mean), 'train_quantile'
gen_batch_size = 256
eval_loss_images = 4096 # fixed train / held-out images for the eval train / val loss (training objective, same noise every eval)
# diagnostics, run at every FID eval (see diagnostics.py)
diag = True
diag_raw = False # 3: also FID / precision / recall of the raw (non-EMA) weights (a second full FID run)
diag_images = 1024 # 1/4/6: fixed train and held-out images for the per-noise-level pass
diag_t_bins = 10
diag_freq_bands = 8
diag_probe_blocks = '' # comma separated, 1-indexed; '' -> a third, two thirds and the last block of the model
diag_probe_ts = '1.0,0.75,0.5,0.25,0.1' # noise levels for the probes (t=1 is clean)
diag_probe_train_images = 10000
diag_probe_val_images = 5000
diag_spectrum_images = 2000 # generated samples for the sample-vs-real spectrum
diag_window_tiles = '1,2,4' # windowed-attention ablation: attention confined to k x k patch tiles ('' disables; k >= grid skipped)
diag_sensitivity_images = 256 # 8: held-out images for the input-sensitivity pass (Jacobian of the prediction w.r.t. its noisy input); 0 disables
diag_trajectory_t0 = '0.3,0.5,0.7,0.85' # 9: held-out images noised to each t0 and sampled from there (EMA weights): error vs one-step ('' disables)
diag_trajectory_images = 256
progress_gif = True # after each eval, rebuild samples/progress*.gif from all saved sample grids (same seed / classes) and log to wandb
trend_plots = True # after each eval, regenerate the plot_trends.py figures in {out_dir}/trends and log them to wandb (needs diag)
diag_memorization = False # 7: nearest training image of each sample (Inception space), one pass over the train features
                         # (train_inception.npy: ~5 GB on ImageNet, read from disk if not cached) per eval
diag_opt_stats = True # 4: grad norms and update/weight ratios per block, every log_interval
# system
seed = 0
replay_inputs = False # deterministic epoch permutations and microstep-keyed JiT training draws
from train_distributed import Distributed, PixelShard, bind_cuda
bind_cuda()
device = 'cuda'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float32'
compile = True # torch.compile the whole network; False disables dynamo entirely
compile_mode = 'model' # 'model': one whole-network graph (fastest steps at depth 12; full AttnRes makes its compile grow with the
                       # square of depth: 20-30 min at depth 18); 'blocks': blocks' branches + AttnRes mixing compiled as small
                       # separate graphs (compile ~linear in depth). Implementation only: same math, run names and checkpoints
attn_res_fused = False # full AttnRes, training: the fused-backward AttnRes state (attnres_fused.py: one shared gradient buffer instead of
                       # per-mix gradient tensors summed by autograd). Opt-in and self-contained: without it nothing changes. Needs
                       # compile_mode='blocks' (or no compile); falls back to the default path for in-context tokens / eval
attn_res_kernel = False # full AttnRes: mixes through the fused Triton kernel (attnres_kernel.py; needs compile_mode='blocks' or no compile)
alloc_eval = True # two token sizes: the allocation's eval (alloc_eval.py) at every eval: matched per-size held-out loss per t,
                  # FID under fixed allocations (same noise and labels), fixed sample rows, plots
alloc_eval_conditions = 'coarse,budget,budget:0.5,fine,window:0-0.25,window:0.25-0.5,window:0.5-0.75,window:0.75-1'
alloc_eval_images = 1000 # FID-N per allocation (must be divisible by the number of classes); differences between allocations
                         # share the noise and labels, so they're much less noisy than N suggests
alloc_eval_loss_images = 1024 # held-out images for the matched per-size loss
alloc_eval_ts = 16 # noise levels for it (bin centres of a uniform t grid)
alloc_eval_show = 8 # sample columns (labels spread over the classes), same noise under every allocation and at every eval
attn_impl = 'sdpa' # attention kernel: 'sdpa' (torch's fused flash / memory-efficient kernel, memory ~ tokens; default since 2026-11-03)
                   # or 'jit' (JiT's explicit attention, memory ~ tokens^2, earlier runs); implementation only, see model_jit.JiT.set_attn_impl
attn_res_chunk = 1 # full AttnRes: mix in chunks of this many sublayers (same result, less memory traffic; implementation only, see
                   # model_jit.AttnResState). 1 = off
act_memory_budget = 1.0 # < 1: torch.compile recomputes cheap activations in the backward instead of saving them, keeping about this
                        # fraction of the saved-activation memory (Inductor's activation_memory_budget): fits larger batches /
                        # fine shares without gradient accumulation, for some recompute. 1.0 = off. Needs compile
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
_defaults = {k: globals()[k] for k in config_keys} # to name the run by what changed
_defaults['loss_weight_normalize'] = True # its default changed to False (2026-11-03); naming keeps the old one, so existing run names stay valid
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configurator.py')).read()) # overrides from command line or config file
config = {k: globals()[k] for k in config_keys} # will be useful for logging
if gradient_accumulation_steps < 1:
    raise ValueError('gradient_accumulation_steps must be positive')
ddp = Distributed(device, batch_size)
device = ddp.device
if ddp.active:
    if token_sizes or disp_balance:
        raise ValueError('DDP requires fixed token sizes and disp_balance=0')
    if not ddp.primary:
        print = lambda *args, **kwargs: None
    print(f'DDP: {ddp.world} ranks, {ddp.local} images per rank per microstep')
# -----------------------------------------------------------------------------

# derived paths and architecture
if data_dir:
    dataset = os.path.basename(os.path.normpath(data_dir))
else:
    data_dir = os.path.join(data_root, dataset)
if not os.path.exists(os.path.join(data_dir, 'meta.json')):
    found = sorted(d for d in os.listdir(data_root) if os.path.exists(os.path.join(data_root, d, 'meta.json'))) if os.path.isdir(data_root) else []
    raise FileNotFoundError(f"no prepared dataset at {data_dir} (dataset='{dataset}', data_root='{data_root}'). "
                            f"Datasets found under {data_root}: {found or 'none'}. "
                            f"Point --data_root / $JIT_DATA_ROOT at the folder containing the dataset, or pass --data_dir directly.")

def check_prepared(data_dir, diag):
    """
    Fails fast, before building the model, if any file produced by prepare_jit_data.py / fid.py is missing,
    listing the commands that create them.
    """
    with open(os.path.join(data_dir, 'meta.json')) as f:
        meta = json.load(f)
    subset = 'in100' if meta['num_classes'] == 100 else 'in1k'
    val_dir = os.path.join(data_dir, 'val')
    has_stats = any(os.path.exists(os.path.join(data_dir, n)) for n in ('fid_stats_jit.npz', 'fid_stats.npz'))
    missing, steps = [], []
    if diag and not os.path.exists(os.path.join(val_dir, 'meta.json')):
        missing.append(f'{val_dir} (held-out split, needed for diagnostics)')
        steps.append(f"python prepare_jit_data.py --data_dir=<ImageNet ImageFolder root, e.g. /data/imagenet> --out_dir={data_dir} "
                     f"--img_size={meta['img_size']} --subset={subset} --split=val")
    needs_fid = not has_stats or (diag and (not os.path.exists(os.path.join(data_dir, 'train_inception.npy'))
                                            or not os.path.exists(os.path.join(val_dir, 'val_inception.npy'))))
    if needs_fid:
        missing.append(f'FID reference stats / Inception features in {data_dir}' + (' and val/' if diag else ''))
        steps.append(f'python fid.py --data_dir={data_dir}' + ('   # after the val split exists, so its features are written too' if diag else ''))
    if missing:
        raise FileNotFoundError('dataset preparation incomplete. missing:\n  ' + '\n  '.join(missing) +
                                '\nrun:\n  ' + '\n  '.join(steps) + ('\nor pass --diag=False to train without diagnostics (needs only fid.py)' if diag else ''))

check_prepared(data_dir, diag)
from data_jit import set_data_norm, whitening_params
data_norm_params = None
if data_norm == 'whiten': # the colour basis from 20k training images (evenly spaced), stored in the checkpoint
    _wd = MemmapImages(data_dir)
    data_norm_params = whitening_params(np.asarray(_wd.images[np.linspace(0, len(_wd) - 1, 20000).astype(int)]))
    print(f"whitened colour space: axis variances {np.round(data_norm_params['variances'], 4).tolist()}, colour axes scaled by "
          f"{np.round(np.sqrt(data_norm_params['variances'][0] / np.array(data_norm_params['variances'])), 2).tolist()}")
set_data_norm(data_norm, data_norm_params) # before any image enters the model space (build_denoiser sets it again from denoiser_args)
assert loss_space in ('model', 'pm1'), f'loss_space must be model or pm1, got {loss_space}'
assert data_norm == 'pm1' or (not repa_encoder and model.startswith('JiT')), \
    "data_norm='imagenet': JiT models without REPA only (the frozen encoders and the other families' drawing code expect [-1, 1])"
is_pixeldit = model.startswith('PixelDiT')
if is_pixeldit: # the JiT-specific options don't exist in PixelDiT
    jit_only = dict(bottleneck_dim=bottleneck_dim < 0, attn_res=attn_res == 'none', adaln_single=not adaln_single, gated_bottleneck=not gated_bottleneck,
                    skip_pathway=not skip_pathway, dcae_stem=not dcae_stem, dcae_head=not dcae_head, patch_overlap=patch_overlap == 0, head_overlap=head_overlap == 0, overlap_window=overlap_window == 'box',
                    layernorm=not layernorm, gate_init=gate_init == 'zero', attn_res_adaln=not attn_res_adaln,
                    in_context_len=in_context_len <= 0, masking=mask_ratio == 0)
    bad = [k for k, ok in jit_only.items() if not ok]
    assert not bad, f'not available for PixelDiT: {bad}'
else:
    assert pixel_depth < 0 and pixel_dim < 0 and pixeldit_prediction == 'x', 'pixel_depth / pixel_dim / pixeldit_prediction are PixelDiT options'
is_quadtree = model.startswith('QuadJiT')
is_gauss = model.startswith('GaussJiT')
GAUSS_FLAGS = dict(extent=gauss_extent, basis=gauss_basis, max_offset=gauss_max_offset, scale_range=gauss_scale_range, scale_max=gauss_scale_max, max_rotation=gauss_max_rotation, sigma=gauss_sigma,
                   placer=gauss_placer, placer_width=gauss_placer_width, placer_depth=gauss_placer_depth, placer_grid_depth=gauss_placer_grid_depth, placer_stride=gauss_placer_stride, scale_jitter=gauss_scale_jitter, encoder_window=gauss_encoder_window, encoder_sigma=gauss_encoder_sigma, decoder_extent=gauss_decoder_extent, decoder_basis=gauss_decoder_basis, area_bias=gauss_area_bias, shape_embed=gauss_shape_embed,
                   fused=gauss_fused)
if is_gauss: # like QuadJiT: the JiT backbone options it needs, none of the input / output paths
    jit_only = dict(attn_res_adaln=not attn_res_adaln, gated_bottleneck=not gated_bottleneck, skip_pathway=not skip_pathway, dcae_stem=not dcae_stem,
                    dcae_head=not dcae_head, patch_overlap=patch_overlap == 0, head_overlap=head_overlap == 0, overlap_window=overlap_window == 'box', gate_init=gate_init == 'zero',
                    in_context_len=in_context_len <= 0, masking=mask_ratio == 0, repa=not repa_encoder)
    bad = [k for k, ok in jit_only.items() if not ok]
    assert not bad, f'not available for GaussJiT: {bad}'
else:
    assert all(GAUSS_FLAGS[k] == GAUSS_DEFAULTS[k] for k in GAUSS_FLAGS), 'gauss_* options are GaussJiT options'
if is_quadtree: # the quadtree model has the JiT backbone options it needs (attn_res, adaln_single, layernorm) and none of the input / output paths
    jit_only = dict(attn_res_adaln=not attn_res_adaln, gated_bottleneck=not gated_bottleneck, skip_pathway=not skip_pathway, dcae_stem=not dcae_stem,
                    dcae_head=not dcae_head, patch_overlap=patch_overlap == 0, head_overlap=head_overlap == 0, overlap_window=overlap_window == 'box', gate_init=gate_init == 'zero',
                    in_context_len=in_context_len <= 0, masking=mask_ratio == 0, repa=not repa_encoder)
    bad = [k for k, ok in jit_only.items() if not ok]
    assert not bad, f'not available for QuadJiT: {bad}'
    assert quad_router not in ('dino', 'pixel') or quad_route_baseline, f"quad_router={quad_router} needs --quad_route_baseline (a uniform JiT checkpoint)"
else:
    assert (quad_tokens, quad_levels, quad_router) == (64, 3, 'uniform') and not quad_route_baseline, 'quad_* options are QuadJiT options'
if kv_prefix_len and kv_prefix_class_tokens and kv_prefix_t_bands > 1:
    # the joint (class, t) memory's sets sit at u = b / (bands - 1) of the training t CDF: print where that is in t
    from statistics import NormalDist
    _sl, _sr = P_std, (P_std_right or P_std)
    _wl = _sl / (_sl + _sr)
    def _t_at(q):
        if q <= 0 or q >= 1:
            return float(q >= 1)
        z = _sl * NormalDist().inv_cdf(q / (2 * _wl)) if q <= _wl else _sr * NormalDist().inv_cdf(0.5 + (q - _wl) / (2 * (1 - _wl)))
        return 1 / (1 + math.exp(-(P_mean + z)))
    print(f"kv prefix memory: {kv_prefix_t_bands} token sets per class at t = "
          + ', '.join(f'{_t_at(b / (kv_prefix_t_bands - 1)):.3f}' for b in range(kv_prefix_t_bands)))
assert not (kv_prefix_t_bands > 1 and not kv_prefix_class_tokens), 'kv_prefix_t_bands extends kv_prefix_class_tokens'
ex_file, ex_file_n = None, None
if kv_prefix_len and kv_prefix_exemplar_n > 0:
    # the exemplar cache: exactly N medoids, else the smallest larger cache, using its first N slots (the medoids are stored
    # in greedy covering order, so the first N are the covering-priority ones; a subset, not the optimal N-medoid cover)
    import glob as _glob
    _cands = sorted((int(os.path.basename(f).split('_N')[1][:-4]), f) for f in _glob.glob(os.path.join(data_dir, 'exemplars_dinov2_vitb14_N*.npz')))
    _ok = [(n_, f) for n_, f in _cands if n_ >= kv_prefix_exemplar_n]
    assert _ok, f'no exemplar cache with >= {kv_prefix_exemplar_n} medoids in {data_dir}: run prepare_exemplars.py --n_medoids={kv_prefix_exemplar_n}'
    ex_file_n, ex_file = next(((n_, f) for n_, f in _ok if n_ == kv_prefix_exemplar_n), _ok[0])
    ex_file = os.path.abspath(ex_file)
    if ex_file_n != kv_prefix_exemplar_n:
        print(f'exemplar memory: using the first {kv_prefix_exemplar_n} of the {ex_file_n} medoids in {ex_file}')
model_name, arch = resolve_arch(model, **{k: (None if v < 0 else v) for k, v in dict(
    depth=depth, hidden_size=hidden_size, num_heads=num_heads, patch_size=patch_size, bottleneck_dim=bottleneck_dim,
    in_context_len=in_context_len, in_context_start=in_context_start, mlp_ratio=mlp_ratio, pixel_depth=pixel_depth, pixel_dim=pixel_dim).items()},
    prediction=pixeldit_prediction if is_pixeldit and pixeldit_prediction != 'x' else None,
    **(dict(tokens=quad_tokens, levels=quad_levels, router=quad_router, route_baseline=quad_route_baseline or None,
            route_dino=quad_route_dino if quad_router == 'dino' else None, route_t_min=quad_route_t_min or None,
            route_gate_tau=quad_gate_tau if quad_router == 'dino' else None, pos_embed=quad_pos, rope=quad_rope,
            area_bias=quad_area_bias, level_embed=quad_level_embed) if is_quadtree else {}),
    **({k: v for k, v in GAUSS_FLAGS.items() if v != GAUSS_DEFAULTS[k]} if is_gauss else {}),
    **(dict(token_sizes=token_sizes, fine_frac=fine_frac, alloc_floor=alloc_floor, alloc_gain=alloc_gain) if token_sizes else {}),
    **(dict(tail_blocks=tail_blocks, tail_query_patch=tail_query_patch if tail_query_patch != 4 else None, tail_dim=tail_dim if tail_dim != 256 else None,
            tail_heads=tail_heads or None, tail_head_dim=tail_head_dim or None, tail_mlp_ratio=tail_mlp_ratio if tail_mlp_ratio != 4.0 else None,
            tail_keys=tail_keys if tail_keys != 'shared' else None,
            tail_query_pos=tail_query_pos if tail_query_pos != 'sincos' else None) if tail_blocks > 0 else {}),
    attn_gate=None if attn_gate == 'none' else attn_gate, kv_prefix_len=kv_prefix_len or None, t_scale=t_scale if t_scale != 1.0 else None,
    in_context_cond=False if not in_context_cond else None,
    in_context_class_tokens=True if in_context_class_tokens else None,
    kv_prefix_start=kv_prefix_start if kv_prefix_len and kv_prefix_start >= 0 else None,
    kv_prefix_depth=True if kv_prefix_len and kv_prefix_depth else None,
    kv_prefix_mlp=kv_prefix_mlp if kv_prefix_len and kv_prefix_mlp > 0 else None,
    kv_prefix_class_tokens=True if kv_prefix_len and kv_prefix_class_tokens else None,
    kv_prefix_t_bands=kv_prefix_t_bands if kv_prefix_len and kv_prefix_class_tokens and kv_prefix_t_bands > 1 else None,
    kv_prefix_band_dist=[P_mean, P_std, P_std_right or P_std] if kv_prefix_len and kv_prefix_class_tokens and kv_prefix_t_bands > 1 else None,
    kv_prefix_exemplars=ex_file if kv_prefix_len and kv_prefix_exemplar_n > 0 else None,
    kv_prefix_exemplar_use=kv_prefix_exemplar_n if kv_prefix_len and kv_prefix_exemplar_n > 0 and ex_file_n != kv_prefix_exemplar_n else None,
    kv_prefix_exemplar_k=kv_prefix_exemplar_k if kv_prefix_len and kv_prefix_exemplar_n > 0 and kv_prefix_exemplar_k != 4 else None,
    kv_prefix_pool=kv_prefix_pool if kv_prefix_len and kv_prefix_pool != 'none' else None,
    kv_prefix_pool_mode=kv_prefix_pool_mode if kv_prefix_len and kv_prefix_pool != 'none' and kv_prefix_pool_mode != 'spatial' else None,
    kv_prefix_pool_init=kv_prefix_pool_init if kv_prefix_len and kv_prefix_pool != 'none' and kv_prefix_pool_init != 0.02 else None,
    attn_res=None if attn_res == 'none' else attn_res,
    attn_res_block_size=attn_res_block_size if (attn_res == 'block' and attn_res_block_size > 0) else None,
    adaln_single=adaln_single or None, attn_res_adaln=attn_res_adaln or None, gated_bottleneck=gated_bottleneck or None,
    skip_pathway=skip_pathway or None, skip_head_blocks=skip_head_blocks or None, skip_inject_block=skip_inject_block or None,
    skip_final_layer=skip_final_layer or None, skip_residual=skip_residual or None,
    skip_decoder=None if skip_decoder == 'linear' else skip_decoder,
    skip_decoder_dim=skip_decoder_dim if skip_decoder != 'linear' and skip_decoder_dim > 0 else None,
    skip_decoder_blocks=skip_decoder_blocks if skip_decoder != 'linear' and skip_decoder_blocks != 2 else None,
    skip_decoder_rank=skip_decoder_rank if skip_decoder != 'linear' and skip_decoder_rank > 0 else None,
    skip_decoder_conv=skip_decoder_conv if skip_decoder != 'linear' and skip_decoder_conv else None,
    skip_decoder_attnres=skip_decoder_attnres if skip_decoder != 'linear' and skip_decoder_attnres else None,
    skip_decoder_modulation=False if skip_decoder != 'linear' and not skip_decoder_modulation else None,
    dcae_stem=dcae_stem or None, dcae_head=dcae_head or None, dcae_trunk_head=dcae_trunk_head or None,
    patch_overlap=patch_overlap or None, head_overlap=head_overlap or None,
    overlap_window=overlap_window if (patch_overlap or head_overlap) and overlap_window != 'box' else None, layernorm=layernorm or None, gate_init=None if gate_init == 'zero' else gate_init,
    dcae_width=dcae_width if (dcae_stem or dcae_head or dcae_trunk_head) and dcae_width != 128 else None,
    dcae_kernel2=dcae_kernel2 if (dcae_stem or dcae_head or dcae_trunk_head) and dcae_kernel2 != 1 else None,
    dcae_norm=dcae_norm if (dcae_stem or dcae_head or dcae_trunk_head) and dcae_norm != 'channel' else None)
if not out_dir:
    out_dir = run_dir(runs_root, dataset, model, arch, config, _defaults, run_name)
    legacy = legacy_run_dir(runs_root, dataset, model, arch, config, _defaults, run_name)
    if init_from == 'resume' and not os.path.exists(os.path.join(out_dir, 'ckpt.pt')) and os.path.exists(os.path.join(legacy, 'ckpt.pt')):
        print(f"resuming a run saved under the old directory name {legacy}\n  (rename it to keep things tidy: mv '{legacy}' '{out_dir}')")
        out_dir = legacy
wandb_run_name = wandb_run_name or (os.path.relpath(out_dir, runs_root) if not out_dir.startswith('..') else out_dir)
print(f"data: {data_dir}\nrun:  {out_dir}")

if not compile:
    torch._dynamo.config.disable = True
torch._dynamo.config.cache_size_limit = 128
os.makedirs(out_dir, exist_ok=True)
if ddp.primary and init_from == 'scratch':
    # a fresh run in a directory that already holds one: move the old run's outputs aside instead of mixing them (its
    # diag_*.json would otherwise feed this run's trend plots, and train_log.jsonl would be appended to)
    old = [n for n in sorted(os.listdir(out_dir)) if n in ('train_log.jsonl', 'config.json', 'ckpt.pt', 'diagnostics', 'samples', 'trends', 'eval')
           or re.fullmatch(r'ckpt_\d+\.pt', n)]
    if old:
        prev = os.path.join(out_dir, 'previous', time.strftime('%Y%m%d-%H%M%S'))
        os.makedirs(prev)
        for n in old:
            os.replace(os.path.join(out_dir, n), os.path.join(prev, n))
        print(f"{out_dir} already had a run (init_from='scratch'): moved {', '.join(old)} to {prev}")
ddp.barrier()
samples_dir = os.path.join(out_dir, 'samples') # every generated sample grid
os.makedirs(samples_dir, exist_ok=True)
torch.manual_seed(1337 + seed)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16}[dtype]
ctx = nullcontext() if (device_type == 'cpu' or dtype == 'float32') else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# data
data = MemmapImages(data_dir)
img_size, num_classes = data.img_size, data.num_classes
class_names = data.class_names()
noise_scale = noise_scale or img_size / 256
ex_slot = None # exemplar memory: each training row's slot among its class's exemplars (-1: not an exemplar)
train_rows = None
if kv_prefix_len and kv_prefix_exemplar_n > 0:
    assert kv_prefix_exemplar_policy in ('exclude', 'holdout', 'none'), kv_prefix_exemplar_policy
    _ex = np.load(ex_file)['indices'][:, :kv_prefix_exemplar_n] # [C, N] rows (the first N slots of a larger cache)
    ex_slot = np.full(len(data), -1, dtype=np.int64)
    ex_slot[_ex.reshape(-1)] = np.tile(np.arange(_ex.shape[1]), _ex.shape[0])
    if kv_prefix_exemplar_policy == 'holdout':
        train_rows = np.flatnonzero(ex_slot < 0)
    print(f"exemplar memory: {_ex.shape[1]} exemplars per class, reading {kv_prefix_len // kv_prefix_exemplar_k} x {kv_prefix_exemplar_k} tokens; "
          f"policy {kv_prefix_exemplar_policy}" + (f' ({len(data) - len(train_rows):,} exemplar images held out)' if train_rows is not None else ''))
    if kv_prefix_exemplar_policy != 'exclude':
        ex_slot = None
if train_frac < 1:
    from subsets import subset_rows
    _sub = subset_rows(data_dir, data.labels, train_frac)
    train_rows = _sub if train_rows is None else np.intersect1d(train_rows, _sub)
    print(f"training subset: {train_frac:g} of the data, {len(train_rows):,} images (nested, class-stratified: {data_dir}/subsets/)")
from data_jit import TrainingStreams
input_streams = TrainingStreams(seed, device, ddp if ddp.active else None) if replay_inputs else None
sampler = EpochSampler(len(data), batch_size, seed=seed, indices=train_rows,
                       replay_accumulation=gradient_accumulation_steps if replay_inputs else None)
effective_batch_size = batch_size * gradient_accumulation_steps
iters_per_epoch = sampler.n // effective_batch_size
assert iters_per_epoch > 0, f'effective batch {effective_batch_size} is larger than the dataset ({len(data):,} images); lower batch_size / gradient_accumulation_steps'
max_iters = epochs * iters_per_epoch
def resume_streams(it):
    # a resumed / branched run continues with data order and noise draws it hasn't used: the sampler seeks to this step's
    # epoch and position (a per-epoch permutation stream) and torch's RNG (noise, t, label drop, flips) is reseeded from the
    # step. Before 2026-12-21 both restarted from the run's beginning, replaying its first epochs' exact (image, noise, t) draws
    sampler.seek(it // iters_per_epoch, (it % iters_per_epoch) * effective_batch_size)
    torch.manual_seed(1337 + seed + 7919 * it)
lr = blr * effective_batch_size / 1024
print(f"{data_dir}: {len(data):,} images, {num_classes} classes, {img_size}px | effective batch {effective_batch_size}, "
      f"{iters_per_epoch:,} iters/epoch, {max_iters:,} total iters, lr {lr:.2e}, noise scale {noise_scale}")

EX_AUX = None # the current batch's exemplar slots (kv_prefix_exemplar_policy='exclude'), set by get_batch with each batch
def get_batch(microstep):
    global EX_AUX
    flip_gen = input_streams.flip(microstep) if replay_inputs else None
    if prefetcher is not None:
        out = prefetcher.next(flip_generator=flip_gen)
        EX_AUX = prefetcher.last_aux
        return out
    idx = sampler.next()
    x, y = data.get(idx)
    if ex_slot is not None:
        EX_AUX = torch.from_numpy(ex_slot[idx]).to(device)
    y = torch.from_numpy(y)
    return to_model_input(x, flip=True, device=device, flip_generator=flip_gen), (y.pin_memory() if 'cuda' in device else y).to(device, non_blocking=True) # pinned: no stream sync
phase_acc, phase_clock = {}, [0.0] # (phase_timing)
prefetcher = None # started just before training (after a resume has set the sampler's epoch)

# model
assert img_size % arch['patch_size'] == 0, f"img_size {img_size} not divisible by patch_size {arch['patch_size']}"
denoiser_args = dict(
    model=model_name, arch=arch, img_size=img_size, num_classes=num_classes, attn_dropout=attn_dropout, proj_dropout=proj_dropout,
    label_drop_prob=label_drop_prob, P_mean=P_mean, P_std=P_std, t_eps=t_eps, noise_scale=noise_scale,
    ema_decay1=ema_decay1, ema_decay2=ema_decay2, sampling_method=sampling_method,
    num_sampling_steps=num_sampling_steps, cfg=fid_cfg, interval_min=fid_interval_min, interval_max=fid_interval_max,
    **({'P_std_right': P_std_right} if P_std_right > 0 else {}),
    **({'data_norm': data_norm} if data_norm != 'pm1' else {}),
    **({'data_norm_params': data_norm_params} if data_norm_params is not None else {}),
)
assert not (P_std_right > 0 and token_sizes), 'P_std_right: the two-size allocator assumes a symmetric logit-normal (alloc.t_dist)'
denoiser = build_denoiser(**denoiser_args).to(device)
if jit_width_transfer:
    import jit_width
    if (optimizer_type != 'muon' or mup_base_width != jit_width.BASE or aux_lr_mult != 1.
            or muon_independent or not muon_adaln or not muon_split_fused
            or effective_batch_size != 1024 or mup_base_bottleneck != 0):
        raise ValueError('Inconsistent B-anchored optimizer settings')
    jit_width.initialize(denoiser.net)
denoiser.ema_warmup = ema_warmup
assert skip_pathway_drop_prob == 0 or skip_pathway, 'skip_pathway_drop_prob needs skip_pathway'
assert 0 <= skip_pathway_drop_prob < 1, 'skip_pathway_drop_prob must be in [0, 1)'
assert not skip_stop_grad or skip_pathway, 'skip_stop_grad needs skip_pathway'
assert not skip_final_layer or skip_stop_grad, 'skip_final_layer needs skip_stop_grad (otherwise the original final layer is never used)'
if skip_decoder != 'linear':
    assert skip_stop_grad, 'skip_decoder needs skip_stop_grad (the decoder is the with-skip branch; the trunk keeps its own final layer)'
    assert mask_ratio == 0, 'token masking would leak masked patches through the skip decoder, which reads raw pixels'
else:
    assert skip_decoder_dim == 0 and skip_decoder_blocks == 2 and skip_decoder_rank == 0 and not skip_decoder_conv and not skip_decoder_attnres \
        and skip_decoder_modulation, \
        'skip_decoder_* options need --skip_decoder=pixel or subpatch'
assert not skip_residual or skip_final_layer, 'skip_residual needs skip_final_layer (and skip_stop_grad)'
assert not dcae_trunk_head or (skip_final_layer and not skip_residual), 'dcae_trunk_head needs skip_final_layer (not skip_residual)'
if skip_pathway:
    denoiser.net.skip_drop_prob = skip_pathway_drop_prob # training only; evaluation and sampling always use the skip
    denoiser.net.skip_stop_grad = skip_stop_grad
assert time_schedule in ('uniform', 'shift', 'train_quantile'), f'unknown time_schedule {time_schedule}'
assert sampling_method in ('heun', 'euler', 'ancestral'), f'unknown sampling_method {sampling_method}'
denoiser.time_schedule = time_schedule
denoiser.input_perturb = input_perturb # training inputs only (masking.perturbed)
denoiser.loss_space = loss_space # masking.flow_loss: v-loss in the data space or in [-1, 1] units
assert loss_space == 'model' or not token_sizes, 'loss_space=pm1: single token size only'
if ddp.primary:
    summary(denoiser)
print(describe_arch(model, arch))
if is_quadtree:
    denoiser.net.route_every = quad_route_every
    print(f"model {model_name}: {sum(p.numel() for p in denoiser.net.parameters()) / 1e6:.1f}M params, {arch['tokens']} tokens of "
          f"{' / '.join(str(p) for p in denoiser.net.geo.patches)}px patches, router {arch.get('router', 'uniform')}")
elif is_gauss:
    net_ = denoiser.net
    print(f"model {model_name}: {sum(p.numel() for p in net_.parameters()) / 1e6:.1f}M params ({sum(p.numel() for p in net_.placer.parameters()) / 1e3 if net_.placer is not None else 0:.0f}k "
          f"in the placer), {net_.tokens} Gaussian-placed tokens on a {net_.grid}x{net_.grid} anchor grid, {net_.basis_n}^2 cosine basis "
          f"({3 * net_.basis_n ** 2} coefficients) over frames of 2 x {net_.extent:g} x {net_.patch_size}px at init")
else:
    print(f"model {model_name}: {sum(p.numel() for p in denoiser.net.parameters()) / 1e6:.1f}M params, "
          f"{(img_size // arch['patch_size']) ** 2} tokens of {arch['patch_size'] ** 2 * 3}-d patches")
try: # parameters and forward FLOPs per image, for FID vs compute / size across runs (plot_scaling.py); one image, seconds
    # with torch.compile switched off, then Dynamo's state cleared: the blocks' branches carry class-level @torch.compile, and a
    # forward under the FLOP counter (a dispatch mode) must not leave any compile decision behind (with compile_mode='blocks',
    # training on the GPU box ran those branches uncompiled: 2.4x slower forward + backward and several GB more memory)
    with torch.compiler.set_stance('force_eager'):
        cost = model_cost(denoiser.net, img_size, num_classes, device=next(denoiser.net.parameters()).device)
    torch._dynamo.reset()
    # sampling compute per image with the eval's sampler (FID-10k settings): network calls x forward FLOPs
    cost['sample_nfe'] = sampling_nfe(num_sampling_steps, sampling_method, fid_cfg, (fid_interval_min, fid_interval_max))
    cost['sample_gflops'] = cost['sample_nfe'] * cost['fwd_gflops']
    print(f"cost: {cost['params'] / 1e6:.2f}M trainable params, {cost['fwd_gflops']:.2f} forward GFLOPs per image; sampling "
          f"{cost['sample_nfe']} calls = {cost['sample_gflops']:.0f} GFLOPs per image")
except Exception as e: # (other model families' forwards may not fit the probe; plot_scaling.py can still rebuild them)
    cost = {}
    print(f"cost: not measured ({type(e).__name__}: {e})")
if budget_pflops > 0:
    assert cost.get('fwd_gflops'), 'budget_pflops needs the measured forward FLOPs'
    max_iters = math.ceil(budget_pflops * 1e6 / (effective_batch_size * 3 * cost['fwd_gflops']))
elif max_updates > 0:
    max_iters = max_updates
keep_at = set()
for _f in (v.strip() for v in budget_keep.split(',') if v.strip()):
    _n, _, _d = _f.partition('/')
    keep_at.add(max(1, round(float(_n) / float(_d or 1) * max_iters)))
if budget_pflops > 0 or max_updates > 0 or keep_at:
    print(f"run length: {max_iters:,} updates = {max_iters * effective_batch_size / 1e6:.3f}M images ({max_iters / iters_per_epoch:.2f} epochs of "
          f"{sampler.n:,})" + (f", {max_iters * effective_batch_size * 3 * cost['fwd_gflops'] / 1e6:,.1f} training PFLOPs" if cost.get('fwd_gflops') else '')
          + (f"; milestones at updates {sorted(keep_at)}" if keep_at else ''))
if ddp.primary:
    with open(os.path.join(out_dir, 'config.json'), 'w') as f:
        json.dump({**config, 'resolved': {'data_dir': data_dir, 'out_dir': out_dir, 'model_name': model_name, 'arch': arch, 'noise_scale': noise_scale,
                                           'world_size': ddp.world, 'local_microbatch': ddp.local, 'effective_batch_size': effective_batch_size, 'lr': lr, 'max_iters': max_iters, 'keep_at': sorted(keep_at),
                                           'iters_per_epoch': iters_per_epoch, 'train_images': sampler.n, 'img_size': img_size,
                                           'num_classes': num_classes, **cost}}, f, indent=2)
grid = img_size // denoiser.net.patch_size

encoder, projector, capture = None, None, None
if token_sizes:
    assert not repa_encoder, 'token_sizes: no REPA yet (two forwards per step)'
    if diag_window_tiles:
        print('token_sizes: the windowed-attention diagnostic is off (it reimplements the single-size forward)')
        diag_window_tiles = ''
    _pc, _pf = (int(v) for v in token_sizes.split(','))
    tokens_per_img = (1 - fine_frac) * (img_size // _pc) ** 2 + fine_frac * (img_size // _pf) ** 2
    print(f"two token sizes: {_pc}px ({(img_size // _pc) ** 2} tokens) and {_pf}px ({(img_size // _pf) ** 2}); fine share {fine_frac} "
          f"-> {tokens_per_img:.0f} tokens per training image on average")
else:
    tokens_per_img = grid ** 2 if getattr(denoiser.net, 'family', 'jit') == 'jit' and not is_gauss else None # (model-specific token counts elsewhere)
disp_pinned = 0 # logged steps in a row with the dispersive loss at its floor (see the training loop)
disp_captures = [] # Dispersive Loss: hooks on the chosen blocks, registered here, before compiling, so they're traced in
disp_balancer = None
if disp_weight > 0 or disp_balance > 0:
    n_blocks = len(denoiser.net.blocks)
    disp_idx = list(range(1, n_blocks + 1)) if disp_blocks == 'all' else \
        ([int(b) for b in disp_blocks.split(',')] if disp_blocks else [max(1, n_blocks // 4)])
    assert all(1 <= b <= n_blocks for b in disp_idx), f'disp_blocks {disp_idx} outside 1..{n_blocks}'
    if disp_balance > 0:
        assert len(disp_idx) == 1 and 0 < disp_balance < 1, 'disp_balance: one block, a share in (0, 1)'
        # total norm = the diffusion branch's own running norm: the trunk's gradient keeps its natural scale
        disp_balancer = GradientBalancer({'diff': 1.0 - disp_balance, 'disp': disp_balance}, reference='diff').to(device)
        disp_weight = 1.0 # the balancer sets the gradient shares; the loss term enters unweighted
    disp_captures = [DispCapture(denoiser.net, b, disp_balancer) for b in disp_idx]
    print(f"dispersive loss ({disp_kind}): " + (f"balanced, share {disp_balance} of the gradient below block {disp_idx[0]}" if disp_balancer
          else f"weight {disp_weight}") + f", temperature {disp_temp}, block(s) {disp_idx} of {n_blocks}, pooling {disp_pool}" + (f", groups of {disp_group}" if disp_group else ""))
if repa_encoder:
    assert repa_adapter in ('mlp', 'mta'), f"repa_adapter must be 'mlp' or 'mta', got {repa_adapter}"
    repa_coeff = repa_coeff if repa_coeff >= 0 else (0.5 if repa_adapter == 'mlp' else 0.1)
    encoder = FrozenEncoder(repa_encoder, img_size=img_size, patch_size=denoiser.net.patch_size).to(device)
    if repa_adapter == 'mlp':
        projector = Projector(denoiser.net.hidden_size, encoder.embed_dim, repa_proj_dim).to(device)
    else: # 'projector' holds the adapter too, so checkpointing / optimizer setup treat both the same way
        projector = MaskedTransformerAdapter(img_size, denoiser.net.patch_size, encoder.embed_dim, denoiser.net.hidden_size,
                                             denoiser.net.num_heads, num_classes, depth=repa_adapter_depth, mask_ratio=repa_mask_ratio).to(device)
    capture = BlockCapture(denoiser.net, repa_depth)
    if ddp.primary:
        with open(os.path.join(out_dir, 'config.json')) as f:
            run_config = json.load(f)
        run_config['resolved']['repa_coeff'] = repa_coeff # the published weight when repa_coeff = -1
        with open(os.path.join(out_dir, 'config.json'), 'w') as f:
            json.dump(run_config, f, indent=2)
    print(f"alignment ({'REPA, MLP projector' if repa_adapter == 'mlp' else f'PixelREPA, {repa_adapter_depth}-block adapter, {repa_mask_ratio:.0%} masking'}): "
          f"block {repa_depth} -> {repa_encoder} ({encoder.embed_dim}-d, {grid}x{grid} grid), coeff {repa_coeff}")

# same weight decay grouping as JiT (no decay on biases / norms)
decay, no_decay = [], []
masker = None
if mask_ratio > 0:
    assert mask_weighting in ('effective_t', 'jit'), "mask_weighting must be 'effective_t' or 'jit'"
    masker = TokenMasker(denoiser.net).to(device)
    if mask_prob == 0:
        print(f"warning: mask_ratio={mask_ratio} but mask_prob=0, so no sample is ever masked; set --mask_prob (e.g. 0.5) to enable masking")
    print(f"token masking: {mask_ratio:.0%} of patches in {mask_prob:.0%} of samples, weighting {mask_weighting}")
loss_weighter = None
if loss_freq_weight != 'none' or loss_t_weight != 'none':
    power = image_power_spectrum(data) if loss_freq_weight == 'wiener' else None
    assert (loss_freq_weight == 'table') == bool(loss_freq_table), "--loss_freq_table goes with --loss_freq_weight=table"
    table = json.load(open(loss_freq_table)) if loss_freq_table else None
    loss_weighter = LossWeighting(noise_scale, power, freq=loss_freq_weight, t_weight=loss_t_weight, table=table, img_size=img_size,
                                  normalize_learned=loss_weight_normalize).to(device)
    print(f"loss weighting: frequencies {loss_freq_weight}, noise levels {loss_t_weight}")
trainable = list(denoiser.named_parameters()) + (list(projector.named_parameters()) if projector is not None else []) \
    + (list(masker.named_parameters()) if masker is not None else [])
weighter_params = list(loss_weighter.parameters()) if loss_weighter is not None else [] # their own AdamW group (loss_weight_lr_mult)
assert optimizer_type in ('adamw', 'muon'), f"optimizer_type must be 'adamw' or 'muon', got {optimizer_type}"
# with Muon: hidden matrices of the transformer blocks (attention, MLP, adaLN projections) go to Muon; patch embedding,
# time / class embeddings, output layer, gains, biases (and REPA projector / mask token) stay on AdamW
def muon_split(name):
    # number of logical matrices fused into one weight, orthogonalized separately when muon_split_fused
    if not muon_split_fused:
        return 1
    if name.endswith('attn.qkv.weight'):
        return 3
    if name.endswith('mlp.w12.weight'):
        return 2
    if name.endswith('adaLN_modulation.1.weight') or name.endswith('t_block.1.weight'):
        return 6
    if name.endswith('attn_res_modulation.1.weight') or name.endswith('.kv.weight'):
        return 2
    return 1

# (adaln_single's per-block scale_shift_table is 2D but is 6 per-channel vectors, like gains / biases: AdamW)
muon_named = {id(p): (n, p) for n, p in denoiser.net.blocks.named_parameters()
              if optimizer_type == 'muon' and p.ndim >= 2 and p.requires_grad and (muon_adaln or 'adaLN_modulation' not in n)
              and 'scale_shift_table' not in n}
if optimizer_type == 'muon' and is_pixeldit: # the PiT blocks' hidden matrices, like the patch-level blocks'
    muon_named.update({id(p): ('pixel_blocks.' + n, p) for n, p in denoiser.net.pixel_blocks.named_parameters()
                       if p.ndim >= 2 and p.requires_grad and (muon_adaln or 'modulation' not in n)})
if optimizer_type == 'muon' and skip_pathway and skip_decoder != 'linear': # decoder blocks: MLP matrices; modulation like adaLN
    muon_named.update({id(p): ('skip_decoder.' + n, p) for n, p in denoiser.net.skip_decoder_module.blocks.named_parameters()
                       if p.ndim == 2 and p.requires_grad and (muon_adaln or 'modulation' not in n)})
    if muon_adaln: # the input gate like the skip pathway's gate; the readout stays on AdamW like the final layer it mirrors
        g = denoiser.net.skip_decoder_module.input_gate[1].weight
        muon_named[id(g)] = ('skip_decoder.input_gate.1.weight', g)
if optimizer_type == 'muon' and skip_pathway and skip_decoder == 'linear': # the head blocks' hidden matrices, like the trunk's; the gate like adaLN
    muon_named.update({id(p): ('skip_head.' + n, p) for n, p in denoiser.net.skip_head.named_parameters()
                       if p.ndim >= 2 and p.requires_grad and (muon_adaln or 'adaLN_modulation' not in n) and 'scale_shift_table' not in n})
    if muon_adaln:
        muon_named[id(denoiser.net.skip_gate[1].weight)] = ('skip_gate.1.weight', denoiser.net.skip_gate[1].weight)
if optimizer_type == 'muon' and muon_adaln and adaln_single: # the shared adaLN projection is the blocks' adaLN matrix
    muon_named[id(denoiser.net.t_block[1].weight)] = ('t_block.1.weight', denoiser.net.t_block[1].weight)
if optimizer_type == 'muon' and muon_adaln and gated_bottleneck: # an adaLN-style gate projection
    muon_named[id(denoiser.net.bottleneck_gate[1].weight)] = ('bottleneck_gate.1.weight', denoiser.net.bottleneck_gate[1].weight)
if optimizer_type == 'muon' and muon_adaln and attn_res_adaln: # an adaLN projection like the blocks'
    muon_named[id(denoiser.net.attn_res_modulation[1].weight)] = ('attn_res_modulation.1.weight', denoiser.net.attn_res_modulation[1].weight)
if optimizer_type == 'muon' and tail_blocks > 0: # the tail blocks' hidden matrices like the trunk's; its embed / out like the patch embed / final layer (AdamW)
    muon_named.update({id(p): ('tail.blocks.' + n, p) for n, p in denoiser.net.tail.blocks.named_parameters()
                       if p.ndim >= 2 and p.requires_grad and (muon_adaln or 'adaLN_modulation' not in n)}) # (its final modulation: AdamW, as the final layer's)
muon_params = {} # split -> params
for name, p in trainable:
    if not p.requires_grad:
        continue
    if id(p) in muon_named:
        muon_params.setdefault(muon_split(muon_named[id(p)][0]), []).append(p)
    else:
        (no_decay if p.ndim == 1 or name.endswith('.bias') or 'scale_shift_table' in name else decay).append(p)
# every group stores its peak lr; the schedule scales all of them by the same factor
aux_lr = lr * (aux_lr_mult if optimizer_type == 'muon' else 1.0)
width_ = denoiser.net.hidden_size
mup_m = (mup_base_width / width_) if mup_base_width > 0 else 1.0 # the hidden-layer multiplier (AdamW's muP rule)
assert mup_muon in ('spectral', 'adam'), f"mup_muon must be 'spectral' or 'adam', got {mup_muon}"
mup_mu = mup_m ** 0.5 if mup_muon == 'spectral' else mup_m # the Muon matrices' multiplier
bn_ = arch.get('bottleneck_dim') or 0
mup_bn = (mup_base_bottleneck / bn_) if (mup_base_width > 0 and mup_base_bottleneck and bn_) else 1.0
_names = {id(p): n for n, p in trainable}
def _mup_mult(p):
    if jit_width_transfer:
        return jit_width.rule(_names[id(p)].removeprefix('net.'), width_)[1]
    # muP's Adam rule: a matrix whose fan-in grows with width gets lr x base / width; tables, input projections and vectors keep theirs
    n = _names.get(id(p), '')
    if p.ndim < 2 or any(k in n for k in ('embedding_table', 'kv_prefix_table', 'in_context_table', 'posemb', 'x_embedder.proj1', 't_embedder.mlp.0')): # (fixed fan-in inputs)
        return 1.0
    fan_in = p.shape[1] * (p[0, 0].numel() if p.ndim > 2 else 1)
    if fan_in == width_ or fan_in == 4 * width_ or (fan_in % width_ == 0 and fan_in // width_ in (2, 3, 6)):
        return mup_m
    if bn_ and fan_in == bn_:
        return mup_bn
    return 1.0
decay_groups = {}
for p in decay:
    decay_groups.setdefault(_mup_mult(p), []).append(p)
adamw = make_adamw(no_decay, decay_groups, weighter_params, loss_weight_lr_mult,
                   lr, aux_lr, weight_decay, beta1, beta2, device_type)
if optimizer_type == 'muon':
    assert muon_adjust_lr in ('match_rms_adamw', 'original'), f"muon_adjust_lr must be 'match_rms_adamw' or 'original', got {muon_adjust_lr}"
    # By default match_rms_adamw shares the AdamW base LR and decay.
    peak_muon_lr, muon_wd = (lr, weight_decay) if muon_adjust_lr == 'match_rms_adamw' and not muon_independent else (muon_lr, muon_weight_decay)
    muon = Muon([{'params': ps, 'split': k, 'peak_lr': peak_muon_lr * mup_mu, 'lr': peak_muon_lr * mup_mu, 'weight_decay': muon_wd / mup_mu}
                 for k, ps in sorted(muon_params.items())],
                lr=peak_muon_lr, momentum=muon_momentum, weight_decay=muon_wd, ns_steps=muon_ns_steps, adjust_lr=muon_adjust_lr)
    if mup_m != 1.0 or mup_bn != 1.0:
        print(f"muP width transfer: base width {mup_base_width}, this width {width_}: Muon matrices ({mup_muon}) lr x {mup_mu:.3g}, weight decay x {1 / mup_mu:.3g}"
              + (f"; bottleneck projection lr x {mup_bn:.3g}" if mup_bn != 1.0 else '') + f"; AdamW groups by multiplier: "
              + ', '.join(f'x{m:.3g}: {sum(p.numel() for p in ps) / 1e6:.2f}M' for m, ps in sorted(decay_groups.items())))
    optimizer = CombinedOptimizer([muon, adamw])
    flat = [p for ps in muon_params.values() for p in ps]
    print(f"optimizer: Muon ({muon_adjust_lr}, lr {peak_muon_lr:.2e}, wd {muon_wd}) on {len(flat)} block matrices "
          f"({sum(p.numel() for p in flat) / 1e6:.1f}M params; matrices per split {dict((k, len(v)) for k, v in sorted(muon_params.items()))}), "
          f"AdamW on the rest ({sum(p.numel() for p in no_decay + decay) / 1e6:.1f}M params, lr {aux_lr:.2e})")
else:
    optimizer = adamw

# init these up here, can override if init_from='resume'
iter_num = 0
best_fid = float('inf')
fixed_exports = {int(e) * iters_per_epoch for e in fixed_eval_epochs.split(',') if e}
if fixed_exports and (branch_src or ema_warmup or ema_decay1 != .9999 or ema_decay2 != .9996):
    raise ValueError('fixed_eval_epochs requires .9999/.9996, no EMA warmup and a fresh or resumed run')
extra_ema = [p.detach().clone() for p in denoiser.parameters()] if fixed_exports else None
wandb_run_id = None
train_seconds = 0.0

if init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    checkpoint = torch.load(os.path.join(out_dir, 'ckpt.pt'), map_location=device, weights_only=False)
    if replay_inputs:
        for key in ('replay_inputs', 'seed', 'batch_size', 'gradient_accumulation_steps', 'grad_clip'):
            if checkpoint['config'].get(key) != config[key]:
                raise ValueError(f'Cannot resume with a changed {key}')
    denoiser.load_state_dict(checkpoint['model'])
    denoiser.ema_params1 = [checkpoint['model_ema1'][name].to(device) for name, _ in denoiser.named_parameters()]
    denoiser.ema_params2 = [checkpoint['model_ema2'][name].to(device) for name, _ in denoiser.named_parameters()]
    phema_state = checkpoint.get('phema')
    if fixed_exports:
        extra_ema = checkpoint['fixed_ema_9998']
        if len(extra_ema) != len(list(denoiser.parameters())):
            raise ValueError('incomplete fixed EMA in checkpoint')
    if projector is not None:
        projector.load_state_dict(checkpoint['projector'])
    if masker is not None:
        masker.load_state_dict(checkpoint['masker'])
    if loss_weighter is not None and checkpoint.get('loss_weighting') is not None:
        loss_weighter.load_state_dict(checkpoint['loss_weighting'])
    if disp_balancer is not None and checkpoint.get('disp_balancer') is not None:
        disp_balancer.load_state_dict(checkpoint['disp_balancer'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    iter_num = checkpoint['iter_num']
    best_fid = checkpoint['best_fid']
    wandb_run_id = checkpoint.get('wandb_run_id')
    train_seconds = checkpoint.get('train_seconds', 0.0)
    resume_streams(iter_num)
    checkpoint = None # free up memory
elif branch_src:
    from phema import reconstruct
    snap = os.path.join(branch_src, 'phema')
    names_ = [n for n, _ in denoiser.named_parameters()]
    w_ = reconstruct(snap, branch_step, branch_std)
    with torch.no_grad():
        for n, p in denoiser.named_parameters():
            p.copy_(w_[n].to(device, p.dtype))
    kept_ = os.path.join(branch_src, f'ckpt_{branch_step}.pt')
    ck_ = torch.load(kept_, map_location='cpu', weights_only=False) if os.path.exists(kept_) else {}
    for k_, attr_ in (('model_ema1', 'ema_params1'), ('model_ema2', 'ema_params2')):
        src_ = ck_.get(k_) or w_
        setattr(denoiser, attr_, [src_[n].to(device).float().clone() for n in names_])
    stds_ = [float(v) for v in phema_stds.split(',') if v]
    phema_state = {'stds': stds_, 'emas': [[reconstruct(snap, branch_step, sd)[n] for n in names_] for sd in stds_]} if stds_ else None
    iter_num = branch_step
    resume_streams(iter_num)
    ck_ = w_ = None
    print(f"branch: {branch_src} at update {branch_step} (epoch {branch_step / iters_per_epoch:.1f}): weights = its post-hoc EMA {branch_std}, "
          f"power EMAs {stds_} rebuilt there, fresh optimizer")
else:
    denoiser.ema_params1 = [p.detach().clone() for p in denoiser.parameters()]
    denoiser.ema_params2 = [p.detach().clone() for p in denoiser.parameters()]
    phema_state = None
if jit_width_transfer:
    group_report = jit_width.audit(denoiser.net, muon, adamw, lr, weight_decay)
    if ddp.primary:
        with open(os.path.join(out_dir, 'width_groups.json'), 'w') as report:
            json.dump(group_report, report, indent=2)
phema = None # post-hoc EMA: power-function EMAs of every denoiser parameter (phema.py), snapshotted for posthoc_ema.py
if phema_stds:
    phema = PowerEMA(denoiser.parameters(), [float(v) for v in phema_stds.split(',') if v])
    if phema_state is not None:
        phema.load_state(phema_state, device)
    elif iter_num > 0: # a power EMA has to integrate from step 1: starting it mid-run would misdescribe every snapshot
        raise SystemExit(f"--phema_stds on a resumed run without power EMAs in its checkpoint (iter {iter_num}): they must start at step 1")
    phema_iters = max(1, phema_every_epochs * iters_per_epoch)
    print(f"post-hoc EMA: power-function EMAs at sigma_rel {phema.stds}, snapshots every {phema_every_epochs} epoch(s) in {out_dir}/phema "
          f"(~{sum(p.numel() for p in denoiser.parameters()) * (2 if phema_dtype == 'bfloat16' else 4) * len(phema.stds) / 1e9:.1f} GB per snapshot step)")

trainable_params = [p for _, p in trainable if p.requires_grad]
denoiser.net.attn_res_chunk = attn_res_chunk # (AttnRes models only; implementation, not architecture)
if attn_res_fused:
    assert not compile or compile_mode == 'blocks', "attn_res_fused runs outside compiled graphs: use --compile_mode=blocks (or --compile=False)"
    denoiser.net.attn_res_fused = True
if attn_res_kernel:
    assert not compile or compile_mode == 'blocks', "attn_res_kernel runs outside compiled graphs: use --compile_mode=blocks (or --compile=False)"
    denoiser.net.attn_res_kernel = True
if getattr(denoiser.net, 'tail', None) is not None:
    denoiser.net.tail.checkpoint, denoiser.net.tail.chunks = tail_checkpoint, tail_chunks
if token_sizes:
    denoiser.net.alloc.t_dist = (denoiser.P_mean, denoiser.P_std)
if hasattr(denoiser.net, 'set_attn_impl'):
    denoiser.net.set_attn_impl(attn_impl)
if compile:
    # whole network, after every hook (REPA capture, token masking) is registered so they're traced in;
    # Module.compile keeps the parameter names, so checkpoints and EMA are unaffected
    print("compiling the model... (the first iteration and the first eval take a few minutes)")
    if token_sizes: # the two paths are two fixed shapes: keep them two static graphs rather than one dynamic-shape graph
        torch._dynamo.config.automatic_dynamic_shapes = False
    if act_memory_budget < 1.0:
        import torch._functorch.config
        torch._functorch.config.activation_memory_budget = act_memory_budget
    assert compile_mode in ('model', 'blocks'), f"compile_mode must be model or blocks, got {compile_mode}"
    if compile_mode == 'blocks' and hasattr(denoiser.net, 'use_block_compile'):
        denoiser.net.use_block_compile()
    else:
        denoiser.net.compile()
ref_stats_path = os.path.join(data_dir, 'fid_stats_jit.npz')
if not os.path.exists(ref_stats_path):
    ref_stats_path = os.path.join(data_dir, 'fid_stats.npz')
ref_stats = load_ref_stats(ref_stats_path)
metrics = InceptionMetrics(device) if ddp.primary else None
if ddp.primary and fd_dino:
    from dino_fd import DinoFD
    dino = DinoFD(device)
    dino_ref = dino.reference(data, n_per_class=10, cache=os.path.join(data_dir, 'fd_dino_ref_10pc.npz'))
print(f"FID reference: {ref_stats_path}")

# fixed subsets for the eval train / val loss (uint8 on CPU)
def _spaced(n, k):
    return np.linspace(0, n - 1, min(k, n)).round().astype(np.int64)
loss_sets = {'train': data.get(_spaced(len(data), eval_loss_images))}
if os.path.exists(os.path.join(data_dir, 'val', 'meta.json')):
    _val = MemmapImages(os.path.join(data_dir, 'val'))
    loss_sets['val'] = _val.get(_spaced(len(_val), eval_loss_images))
if token_sizes and alloc_eval:
    assert alloc_eval_images % num_classes == 0, f'alloc_eval_images must be divisible by the number of classes ({num_classes})'
    _xs, _ys = loss_sets.get('val', loss_sets['train'])
    alloc_val = (_xs[:alloc_eval_loss_images], _ys[:alloc_eval_loss_images])
    alloc_ts = ((np.arange(alloc_eval_ts) + 0.5) / alloc_eval_ts).tolist()
    alloc_show_labels = torch.linspace(0, num_classes - 1, alloc_eval_show).long().to(device)

@torch.no_grad()
def estimate_loss(images, labels, chunk=256, seed=0, desc='eval loss'):
    """
    The training objective (flow-matching v-loss, no label dropout, no masking) on fixed images with fixed noise and t,
    using the raw weights. Same seed every eval, so values are comparable across evals and between train / val.
    """
    was_training = denoiser.training
    denoiser.eval()
    total = 0.0
    with torch.random.fork_rng(devices=[device] if device_type == 'cuda' else []):
        torch.manual_seed(seed)
        for i in range(0, len(images), chunk):
            x = to_model_input(images[i:i + chunk], flip=False, device=device)
            y = torch.from_numpy(labels[i:i + chunk]).to(device)
            with ctx:
                total += flow_loss(denoiser, x, y).item() * len(x)
    denoiser.train(was_training)
    return total / len(images)

def spaced(n, k):
    # k evenly spaced indices; the memmaps are sorted by class, so this is roughly class-stratified
    return np.linspace(0, n - 1, min(k, n)).round().astype(np.int64)

if ddp.primary and diag:
    _t_diag = time.time()
    print(f"diagnostics setup: fixed images ({2 * diag_images} + {diag_probe_train_images} + {diag_probe_val_images} probe), real-image Inception features ...", flush=True)
    val_dir = os.path.join(data_dir, 'val') # presence checked by check_prepared
    val_data = MemmapImages(val_dir)
    # 1/4/6: fixed batches, no flips
    xd, yd = data.get(spaced(len(data), diag_images))
    diag_train = (to_model_input(xd, flip=False, device=device), torch.from_numpy(yd).to(device))
    xd, yd = val_data.get(spaced(len(val_data), diag_images))
    diag_val = (to_model_input(xd, flip=False, device=device), torch.from_numpy(yd).to(device))
    diag_ts = diag_lib.t_grid(diag_t_bins)
    trajectory_t0s = [float(v) for v in diag_trajectory_t0.split(',') if v]
    band_masks = diag_lib.radial_band_masks(img_size, diag_freq_bands, device)
    # 5: probe sets (uint8 on CPU)
    n_blocks = len(denoiser.net.blocks)
    probe_blocks = tuple(int(b) for b in diag_probe_blocks.split(',')) if diag_probe_blocks else \
        tuple(sorted({max(1, n_blocks // 3), max(1, 2 * n_blocks // 3), n_blocks}))
    assert all(1 <= b <= n_blocks for b in probe_blocks), f'diag_probe_blocks {probe_blocks} outside 1..{n_blocks}'
    probe_ts = [float(t) for t in diag_probe_ts.split(',')]
    window_tiles = [k for k in (int(v) for v in diag_window_tiles.split(',') if v) if k < grid]
    if is_pixeldit or is_quadtree or is_gauss: # the windowed-attention ablation (and attention stats) reimplement JiT's forward
        window_tiles = []
    probe_train_x, probe_train_y = data.get(spaced(len(data), diag_probe_train_images))
    probe_val_x, probe_val_y = val_data.get(spaced(len(val_data), diag_probe_val_images))
    probe_train_y, probe_val_y = torch.from_numpy(probe_train_y).to(device), torch.from_numpy(probe_val_y).to(device)
    # 2/7: Inception features of real images
    train_bank = np.load(os.path.join(data_dir, 'train_inception.npy'), mmap_mode='r')
    pr_idx = np.sort(np.random.default_rng(0).choice(len(train_bank), min(fid_num_images, len(train_bank)), replace=False))
    pr_real = torch.from_numpy(train_bank[pr_idx].astype(np.float32)).to(device)
    val_feats = torch.from_numpy(np.load(os.path.join(val_dir, 'val_inception.npy')).astype(np.float32)).to(device)
    memorization_cache = {} # the val -> train distances, computed at the first eval
    # 6: spectrum of real held-out images, on the same [0, 1] scale as the generated uint8 samples
    real_spectrum = 0
    for i in range(0, min(diag_spectrum_images, len(val_data)), 256):
        xs, _ = val_data.get(np.arange(i, min(i + 256, diag_spectrum_images, len(val_data))))
        real_spectrum = real_spectrum + diag_lib.band_power(torch.from_numpy(xs).to(device).permute(0, 3, 1, 2).float() / 255, band_masks)
    real_spectrum = real_spectrum / min(diag_spectrum_images, len(val_data))
    os.makedirs(os.path.join(out_dir, 'diagnostics'), exist_ok=True)
    print(f"diagnostics on ({time.time() - _t_diag:.0f}s to set up): {len(val_data):,} held-out images, probes on blocks {probe_blocks} at t={probe_ts}, attention tiles {window_tiles}")

def get_lr(it):
    return scheduled_lr(it, lr, iters_per_epoch, warmup_updates, warmup_epochs,
                        cooldown_from, cooldown_updates, lr_schedule, min_lr, epochs)

class SpectrumAccumulator:
    # radially binned power of the first n generated samples
    def __init__(self, n):
        self.n, self.count, self.power = n, 0, 0

    def __call__(self, x_uint8, labels=None):
        if self.count < self.n:
            x = x_uint8[:self.n - self.count]
            self.power = self.power + diag_lib.band_power(x.float() / 255, band_masks)
            self.count += len(x)

    def result(self):
        return self.power / self.count

@torch.no_grad()
def generate(spectrum=None, dino_feats=None):
    # dino_feats: a list collecting the samples' DINOv2 features (fd_dino)
    def on_batch(x, labels=None):
        if spectrum is not None:
            spectrum(x, labels)
        if dino_feats is not None:
            dino_feats.append(dino.features(x))
    return generate_and_score(
        denoiser, metrics, ref_stats, fid_num_images, num_classes, device, ctx,
        cfg=fid_cfg, interval=(fid_interval_min, fid_interval_max), steps=num_sampling_steps,
        method=sampling_method, batch_size=gen_batch_size, on_batch=on_batch if (spectrum is not None or dino_feats is not None) else None,
        eta=sampling_eta,
    )

class EvalTimer:
    # wall-clock minutes per eval section (the GPU synchronized at each lap). Progress is one line, updated in place: sections
    # done and the last one finished (only the sampling has its own bar). summary(): the sections that took >= 5% of the time
    def __init__(self, desc=''):
        self.times, self.t, self.t0 = {}, time.time(), time.time()
        self.bar = bar(desc=desc, bar_format='{desc}: {n} sections done{postfix} [{elapsed}]') if desc else None

    def lap(self, name):
        if device_type == 'cuda':
            torch.cuda.synchronize()
        now = time.time()
        self.times[name] = self.times.get(name, 0.0) + (now - self.t) / 60
        self.t = now
        if self.bar is not None:
            self.bar.set_postfix_str(f'last: {name}', refresh=False)
            self.bar.update()

    def summary(self):
        if self.bar is not None:
            self.bar.close()
        total = (time.time() - self.t0) / 60
        main = ', '.join(f'{k} {v:.1f}' for k, v in self.times.items() if v >= 0.05 * total)
        return f"eval took {total:.1f} min ({main})"

eval_timer = EvalTimer()

import predict_fid
FULL_TRAIN = predict_fid.FULL_TRAIN
hist_fid, hist_gfid = [], [] # (full-data epochs, FID) of the evals so far (refilled from the diagnostics on resume)
_pred_floor = None
def pred_floor():
    # the guided FID's floor at the in-loop sample count (predict_fid.floor_of: real held-out images for pixels, the tokenizer's
    # reconstructions for latents); predictions are F = floor + A x^-a
    global _pred_floor
    if _pred_floor is None:
        _pred_floor = predict_fid.floor_of(out_dir, int(round(guided_eval_images / 1000)))
        print(f"prediction floor (guided FID-{guided_eval_images / 1000:g}k): {_pred_floor:.2f}")
    return _pred_floor
guided_cfg_prev = None

@torch.no_grad()
def guided_eval_log(step):
    # guided FID-{guided_eval_images} of the post-hoc EMA guided_eval_std, with a small CFG search
    global guided_cfg_prev
    k = min(range(len(phema.stds)), key=lambda i: abs(phema.stds[i] - guided_eval_std))
    params = list(denoiser.parameters())
    backup = [p.detach().clone() for p in params]
    for p, e in zip(params, phema.emas[k]):
        p.copy_(e)
    res = {}
    def score(c):
        res[c] = generate_and_score(denoiser, metrics, ref_stats, guided_eval_images, num_classes, device, ctx, cfg=c,
                                    interval=(fid_interval_min, fid_interval_max), steps=num_sampling_steps, method=sampling_method,
                                    batch_size=gen_batch_size, eta=sampling_eta, desc=f'guided FID (cfg {c:g})')['fid']
        return res[c]
    try:
        if guided_cfg_prev is None:
            from jit_common import cfg_search
            cfg_search(score, 6, 3.0)
        else:
            from jit_common import cfg_track
            cfg_track(score, guided_cfg_prev) # the previous best's strength x 0.8 / 1 / 1.25, extended while the best is at an end
    finally:
        for p, b in zip(params, backup):
            p.copy_(b)
    best = min(res, key=res.get)
    guided_cfg_prev = best
    print(f"guided FID-{guided_eval_images / 1000:g}k (post-hoc EMA {phema.stds[k]:g}): " + ', '.join(f'cfg {c:g} {v:.2f}' for c, v in sorted(res.items()))
          + f" -> {res[best]:.2f} at cfg {best:g}")
    return {'val/guided_fid': res[best], 'val/guided_cfg': best}

@torch.no_grad()
def evaluate(step):
    """
    FID / IS of the EMA weights, plus the diagnostics if enabled. Returns (fid, dict of scalars for logging, dict of images).
    """
    t_start = time.time()
    global eval_timer
    eval_timer = timer = EvalTimer(f'eval at iter {step}')
    log, images, record = {}, {}, {}
    if hasattr(denoiser.net, 't_embedder') and hasattr(denoiser.net, 'y_embedder'):
        try: # the timestep MLP's health on the training weights (diagnostics.timestep_stats); never stops training
            ts_ = diag_lib.timestep_stats(denoiser.net)
            log.update(ts_)
            print('timestep MLP: pre-activation p5/p50/p95 {:.2f}/{:.2f}/{:.2f}, < -5 {:.3f}, dead {:.3f}; t_emb var over t {:.3g} (rel {:.3f}, '
                  'eff. rank {:.2f}), / y_emb var over classes {:.3g}; middle adaLN var t / var y {:.3g}'.format(
                      ts_['tmlp/pre_p05'], ts_['tmlp/pre_p50'], ts_['tmlp/pre_p95'], ts_['tmlp/sat5'], ts_['tmlp/dead'], ts_['tmlp/temb_var_t'],
                      ts_['tmlp/temb_var_t_rel'], ts_['tmlp/temb_eff_rank'], ts_['tmlp/var_t_over_var_y'], ts_.get('tmlp/adaln_mid_var_t_over_var_y', float('nan'))))
        except Exception as e:
            print(f"warning: timestep stats failed ({type(e).__name__}: {e})")
    for split, (xs, ys) in loss_sets.items():
        log[f'eval/{split}_loss'] = estimate_loss(xs, ys, desc=f'eval loss, {split}')
    timer.lap('val loss')
    spectrum = SpectrumAccumulator(diag_spectrum_images) if diag else None
    with ema_weights(denoiser, 1):
        if is_gauss: # the sampling (EMA) model's geometry along its own sampling trajectories, recorded during the FID generation
            denoiser.net.record_geometry(True)
        dino_feats = [] if fd_dino else None
        out = generate(spectrum, dino_feats)
        timer.lap('FID sampling')
        if is_gauss:
            geo_ema = denoiser.net.geometry_record_summary()
            denoiser.net.record_geometry(False)
            if geo_ema:
                plot_geometry_vs_t(geo_ema, os.path.join(samples_dir, f'geometry_ema_vs_t_{step}.png'),
                                   f'token geometry vs noise level along the FID generation\'s sampling trajectories (EMA weights)',
                                   denoiser.net.max_rotation > 0)
                with open(os.path.join(out_dir, 'geometry_ema_vs_t.jsonl'), 'a') as fh:
                    fh.write(json.dumps({'iter': step, 'stats': {f'{t:.3f}': v for t, v in geo_ema.items()}}) + '\n')
                if wandb_log:
                    wandb.log({f'geometry_ema_t/{k}_t{t:.2f}': v for t, st in geo_ema.items() for k, v in st.items()
                               if k in ('offset_mean', 'scale_p5', 'scale_p95', 'aspect_p50', 'aspect_p95', 'rotation_p95', 'outside_frame', 'scale_within', 'scale_between',
                                'rotation_mean', 'rotation_same_sign', 'rotation_within')}, step=step)
        if diag:
            # 5. probes on the EMA weights (the model that is sampled from)
            denoiser.eval()
            tr = diag_lib.probe_features(denoiser.net, probe_train_x, probe_ts, probe_blocks, num_classes, ctx, device, noise_scale, desc='probe features, train')
            va = diag_lib.probe_features(denoiser.net, probe_val_x, probe_ts, probe_blocks, num_classes, ctx, device, noise_scale, desc='probe features, held-out')
            timer.lap('probe features')
            # 9. error along the sampler's own trajectory from held-out images noised to t0 (same sampler as the FID)
            trajectory = diag_lib.trajectory_pass(denoiser, *diag_val, trajectory_t0s, noise_scale, ctx, band_masks,
                                                  diag_trajectory_images, chunk=gen_batch_size) if trajectory_t0s else None
            timer.lap('trajectory')
            # quadtree: layouts along the model's own sampling trajectories (stability), seams and detail per level in samples
            quad_sampling = diag_lib.sampling_layout_stats(denoiser, torch.linspace(0, num_classes - 1, 64).long().to(device),
                                                           diag_val[0], noise_scale, ctx) if is_quadtree else None
            denoiser.train()
            probes = diag_lib.run_probes(tr, probe_train_y, va, probe_val_y, num_classes)
            timer.lap('probe fits')
    log['val/fid'], log['val/is'] = out['fid'], out['is']
    if guided_eval and phema is not None:
        log.update(guided_eval_log(step))
        timer.lap('guided FID')
    hist_fid.append((step * effective_batch_size / FULL_TRAIN, out['fid']))
    if 'val/guided_fid' in log:
        hist_gfid.append((step * effective_batch_size / FULL_TRAIN, log['val/guided_fid']))
    for key, h, fl in (('pred/fid_at_target', hist_fid, 0.0), ('pred/guided_at_target', hist_gfid, pred_floor())):
        v = predict_fid.predict(h, settle_target_epochs, fl)
        if v is not None:
            log[key] = v
    if fd_dino:
        log['val/fd_dino'] = dino.distance(torch.cat(dino_feats), dino_ref)
    if token_sizes and denoiser.net.alloc.ready():
        # the same FID-10k with the allocation's other inference mode: each call fine with the training probability at its t (in
        # distribution) instead of the top infer_frac of a uniform grid by gain (the in-loop default). Same noise and labels
        alloc = denoiser.net.alloc
        alloc.infer_mode, alloc.calls = 'train', [0, 0]
        alloc.reset_rng(0)
        with ema_weights(denoiser, 1):
            out_tr = generate()
        share = alloc.calls[1] / max(1, sum(alloc.calls))
        alloc.infer_mode = 'rank'
        log['alloc/fid10k_trainmatched'], log['alloc/fine_calls_trainmatched'] = out_tr['fid'], share
        print(f"two token sizes, FID-{fid_num_images / 1000:g}k by inference mode: ranked (fine on the top {alloc.infer_frac:g} of t by gain) "
              f"{out['fid']:.2f}; training-matched (fine with the training probability at each t, {share:.2f} of calls) {out_tr['fid']:.2f}", flush=True)
        timer.lap('FID, training-matched allocation')
    if token_sizes and alloc_eval:
        # the allocation: matched per-size held-out loss, FID-N under fixed allocations (same noise and labels), sample rows
        a_log, a_images, _ = alloc_lib.evaluate_allocation(
            step, denoiser, denoiser.net, alloc_val[0], alloc_val[1], out_dir, generate_and_score=generate_and_score, metrics=metrics,
            ref_stats=ref_stats, num_classes=num_classes, device=device, ctx=ctx, gen_batch_size=gen_batch_size,
            sampler=dict(cfg=fid_cfg, interval=(fid_interval_min, fid_interval_max), steps=num_sampling_steps, method=sampling_method, eta=sampling_eta),
            show_sampler=dict(cfg=sample_cfg or fid_cfg, interval=(sample_interval_min, sample_interval_max), steps=num_sampling_steps,
                              method=sampling_method, eta=sampling_eta),
            conditions=alloc_eval_conditions, fid_images=alloc_eval_images, show_labels=alloc_show_labels, class_names=class_names,
            loss_ts=alloc_ts, ema_context=lambda: ema_weights(denoiser, 1))
        log.update(a_log)
        images.update(a_images)
        timer.lap('allocation eval')
    if not diag: # the scalars alone (FID, IS, ...): what scaling / convergence tools read (jit_common.fid_history, queues/study.sh)
        os.makedirs(os.path.join(out_dir, 'diagnostics'), exist_ok=True)
        with open(os.path.join(out_dir, 'diagnostics', f'diag_{step}.json'), 'w') as f:
            json.dump({'iter': step, 'scalars': log}, f)
        return out['fid'], log, images

    gen_feats = out['features'].to(device)
    # 2. precision / recall
    log['val/precision'], log['val/recall'] = precision_recall(pr_real, gen_feats)
    # 7. memorization
    if diag_memorization:
        for k, v in diag_lib.memorization(gen_feats, train_bank, val_feats, memorization_cache).items():
            log[f'mem/{k}'] = v
    # 3. raw weights
    if diag_raw:
        raw = generate()
        log['val/fid_raw'], log['val/is_raw'] = raw['fid'], raw['is']
        log['val/precision_raw'], log['val/recall_raw'] = precision_recall(pr_real, raw['features'].to(device))
    timer.lap('precision / recall / memorization')
    # 5. probes
    for (b, t), r in probes.items():
        log[f'probe/knn_block{b:02d}_t{t:.2f}'] = r['knn']
        log[f'probe/linear_block{b:02d}_t{t:.2f}'] = r['linear']
    record['probes'] = {f'block{b}_t{t}': r for (b, t), r in probes.items()}
    images['probes'] = diag_lib.probe_heatmap(probes, probe_blocks, probe_ts, f'probes on held-out images, null label (iter {step})',
                                              os.path.join(out_dir, 'diagnostics', f'probes_{step}.png'))
    # 1 + 4 + 6. per-noise-level pass on the raw weights (the ones being optimized)
    denoiser.eval()
    passes = {split: diag_lib.noise_level_pass(denoiser.net, xb, yb, diag_ts, noise_scale, t_eps, ctx, band_masks, desc=f'noise-level pass, {split}')
              for split, (xb, yb) in (('train', diag_train), ('val', diag_val))}
    timer.lap('noise-level passes')
    # 4. locality ablation on the held-out batch: same images / noise / t, attention confined to tiles
    window_passes = {k: diag_lib.noise_level_pass(denoiser.net, *diag_val, diag_ts, noise_scale, t_eps, ctx, band_masks, tile=k,
                                                  desc=f'window ablation, {k}x{k} tiles')
                     for k in window_tiles}
    timer.lap('window ablation')
    # skip pathway: the trunk-only prediction on the same held-out images and noise (what the trunk is trained on; never sampled)
    has_skip = getattr(denoiser.net, 'skip_pathway', False)
    trunk_pass = diag_lib.noise_level_pass(denoiser.net, *diag_val, diag_ts, noise_scale, t_eps, ctx, band_masks, skip_on=False,
                                           desc='noise-level pass, trunk only') if has_skip else None
    # Perceiver tail: its share of the prediction (RMS of the tail's correction / RMS of the final layer's image) and the held-out
    # loss without it, on the same images, noise and t (eager forwards: the toggle would recompile the training graph)
    tail_stats = None
    if getattr(denoiser.net, 'tail', None) is not None:
        net_, (xb, yb) = denoiser.net, diag_val
        g_ = torch.Generator(device=xb.device).manual_seed(0)
        tail_stats = {'share': [], 'v_loss_lin': [], 'v_loss': [], 'attn_own': [], 'attn_near': []}
        nb_ = len(net_.tail.blocks)
        with torch.no_grad(), ctx:
            for t_ in diag_ts.tolist():
                e_ = torch.randn(xb.shape, generator=g_, device=xb.device) * noise_scale
                tt = torch.full((xb.size(0),), t_, device=xb.device)
                z_ = t_ * xb + (1 - t_) * e_
                def run_(off): # in chunks of 256
                    net_.tail_off = off
                    return torch.cat([net_.forward(z_[i:i + 256], tt[i:i + 256], yb[i:i + 256]).float() for i in range(0, len(z_), 256)])
                lin = run_(True)
                net_.tail.record = [] # per-block attention locality, one entry per block per chunk (equal chunks except the last)
                if net_.tail.keys_mode == 'own':
                    net_.tail.mix_record = []
                full_ = run_(False)
                rec_, net_.tail.record = net_.tail.record, None
                if net_.tail.mix_record is not None: # [chunk][block] -> weights per source; mean over chunks
                    mr_, net_.tail.mix_record = net_.tail.mix_record, None
                    w_ = [torch.stack([m[b] for m in mr_]).mean(0) for b in range(nb_)]
                    tail_stats.setdefault('mix_embed', []).append([float(v[0]) for v in w_]) # weight on the input embedding
                    tail_stats.setdefault('mix_depth', []).append([float((v * torch.arange(len(v))).sum() / (len(v) - 1)) for v in w_]) # mean source position, 0 = embedding, 1 = last sublayer
                    tail_stats.setdefault('mix_full', []).append([v.tolist() for v in w_])
                net_.tail_off = False
                for key_, j_ in (('attn_own', 0), ('attn_near', 1)):
                    tail_stats[key_].append([sum(r[j_] for r in rec_[b::nb_]) / len(rec_[b::nb_]) for b in range(nb_)])
                tail_stats['share'].append(((full_ - lin).pow(2).mean().sqrt() / lin.pow(2).mean().sqrt().clamp_min(1e-12)).item())
                for k_, pr in (('v_loss_lin', lin), ('v_loss', full_)):
                    tail_stats[k_].append(((xb - pr) / max(1 - t_, t_eps)).pow(2).mean().item())
        record['tail'] = tail_stats # per noise level: share, losses, attention locality, (own keys) depth-mix weights per source
        timer.lap('tail')
    # quadtree: area per patch level, per noise level, with the router the model trains with
    layout = diag_lib.layout_stats(denoiser.net, *diag_val, diag_ts, noise_scale, ctx) if is_quadtree else None
    # 8. input sensitivity of the sampled prediction (and of the trunk-only one, for comparison on the same z)
    sensitivity = {}
    if diag_sensitivity_images > 0:
        sensitivity['sampled'] = diag_lib.input_sensitivity(denoiser.net, *diag_val, diag_ts, noise_scale, ctx, diag_sensitivity_images, masks=band_masks,
                                                            desc='input sensitivity')
        if has_skip:
            sensitivity['trunk'] = diag_lib.input_sensitivity(denoiser.net, *diag_val, diag_ts, noise_scale, ctx, diag_sensitivity_images,
                                                              skip_on=False, masks=band_masks)
    timer.lap('sensitivity')
    denoiser.train()
    t_labels = [f'{t:.3f}' for t in diag_ts.tolist()]
    for i, tl in enumerate(t_labels):
        for split in ('train', 'val'):
            log[f'noise_loss/{split}_t{tl}'] = passes[split]['v_loss'][i].item()
            log[f'noise_xmse/{split}_t{tl}'] = passes[split]['x_mse'][i].item()
        log[f'noise_gap/t{tl}'] = (passes['val']['v_loss'][i] - passes['train']['v_loss'][i]).item()
        if trunk_pass is not None:
            log[f'noise_loss_trunk/val_t{tl}'] = trunk_pass['v_loss'][i].item()
            log[f'noise_xmse_trunk/val_t{tl}'] = trunk_pass['x_mse'][i].item()
        if tail_stats is not None:
            log[f'tail/share_t{tl}'] = tail_stats['share'][i]
            log[f'tail/loss_gain_t{tl}'] = 1 - tail_stats['v_loss'][i] / max(tail_stats['v_loss_lin'][i], 1e-12) # relative loss reduction from the tail
            # attention locality per tail block: mass on the query's own token / its 3x3 token neighbourhood (uniform attention
            # over the 64 tokens at 128px: 0.016 / ~0.12)
            for b_, (e_, dp_) in enumerate(zip(tail_stats.get('mix_embed', [[]] * (i + 1))[i], tail_stats.get('mix_depth', [[]] * (i + 1))[i])):
                log[f'tail/keymix_embed_b{b_}_t{tl}'] = e_ # (tail_keys='own') the block's depth-mix weight on the input embedding
                log[f'tail/keymix_depth_b{b_}_t{tl}'] = dp_ # and its mean source position (0 embedding .. 1 last sublayer)
            for b_, (own_, near_) in enumerate(zip(tail_stats['attn_own'][i], tail_stats['attn_near'][i])):
                log[f'tail/attn_own_b{b_}_t{tl}'] = own_
                log[f'tail/attn_near_b{b_}_t{tl}'] = near_
        if layout is not None:
            for l, p_ in enumerate(denoiser.net.geo.patches):
                log[f'layout/area_p{p_}_t{tl}'] = layout['area'][i, l].item()
                log[f'layout/xmse_p{p_}_t{tl}'] = layout['x_mse'][i, l].item()
            if not math.isnan(layout['clean_agreement'][i].item()):
                log[f'layout/clean_agree_t{tl}'] = layout['clean_agreement'][i].item()
        for head, sens in sensitivity.items():
            prefix = 'sensitivity' if head == 'sampled' else 'sensitivity_trunk'
            for k in ('copy', 'gain', 'tweedie'):
                log[f'{prefix}/{k}_t{tl}'] = sens[k][i].item()
    pv = passes['val']
    for b in range(pv['attn_entropy'].shape[1] if 'attn_entropy' in pv else 0): # not for PixelDiT
        log[f'attn_entropy/block{b + 1:02d}'] = pv['attn_entropy'][:, b].mean().item()
        log[f'gate_msa/block{b + 1:02d}'] = pv['gate_msa'][:, b].mean().item()
        log[f'gate_mlp/block{b + 1:02d}'] = pv['gate_mlp'][:, b].mean().item()
        log[f'attn_dist/block{b + 1:02d}'] = pv['attn_dist'][:, b].mean().item()
        kv_len, kv_start = getattr(denoiser.net, 'kv_prefix_len', 0), getattr(denoiser.net, 'kv_prefix_start', 0)
        if (arch['in_context_len'] > 0 and b >= arch['in_context_start']) or (kv_len and b >= kv_start): # blocks that see in-context / prefix tokens
            log[f'attn_prefix_mass/block{b + 1:02d}'] = pv['attn_prefix_mass'][:, b].mean().item()
        if getattr(denoiser.net, 'attn_gate', 'none') != 'none' and 'attn_gate_mean' in pv: # gated attention: mean gate (1 = init)
            log[f'attn_gate/block{b + 1:02d}'] = pv['attn_gate_mean'][:, b].mean().item()
    if getattr(denoiser.net, 'kv_prefix_len', 0) and 'attn_prefix_mass' in pv: # KV-prefix: pooling maps, scale and use by depth / t
        net_ = denoiser.net
        mass_blocks = list(range(net_.kv_prefix_start, pv['attn_prefix_mass'].shape[1]))
        mass = pv['attn_prefix_mass'][:, mass_blocks].numpy()
        if getattr(net_, 'kv_prefix_pool', 'none') != 'none':
            attn_w = None
            if net_.kv_prefix_pool_mode == 'attn': # image-averaged weights: one eager forward on held-out images at the middle t
                net_._pool_record = {}
                xb_, yb_ = diag_val[0][:64], diag_val[1][:64]
                tm = float(diag_ts[len(diag_ts) // 2])
                g_ = torch.Generator(device=xb_.device).manual_seed(0)
                zb_ = tm * xb_ + (1 - tm) * torch.randn(xb_.shape, generator=g_, device=xb_.device) * noise_scale
                with torch.no_grad(), ctx:
                    diag_lib.instrumented_forward(net_, zb_, torch.full((len(xb_),), tm, device=xb_.device), yb_)
                attn_w, net_._pool_record = net_._pool_record, None
            ps_ = diag_lib.kv_prefix_pool_stats(net_, diag_ts.tolist(), attn_w)
            for i_, tl in enumerate(t_labels):
                for j_ in range(ps_['scale'].shape[1]):
                    log[f'kvpool/scale_b{net_.kv_prefix_start + j_ + 1:02d}_t{tl}'] = ps_['scale'][i_, j_].item()
            for r_ in range(len(ps_.get('entropy', []))):
                tag = f'b{net_.kv_prefix_start + r_ + 1:02d}' if len(ps_['entropy']) > 1 else 'all'
                log[f'kvpool/entropy_{tag}'] = ps_['entropy'][r_].item()
                log[f'kvpool/area_{tag}'] = ps_['area'][r_].item()
            record['kvpool'] = {'scale': ps_['scale'].tolist(), 'weights': ps_['weights'].tolist() if ps_['weights'] is not None else None}
        else:
            ps_ = {'scale': torch.zeros(len(diag_ts), 0), 'weights': None}
        images['kv_prefix'] = diag_lib.kv_prefix_figure(ps_, diag_ts.tolist(), mass, mass_blocks, net_.kv_prefix_start,
                                                        os.path.join(out_dir, 'diagnostics', f'kv_prefix_{step}.png'), step)
    # relative held-out loss increase when attention can't leave a tile: ~0 means the model doesn't use longer-range context there
    window_increase = {k: (wp['v_loss'] / pv['v_loss'] - 1) for k, wp in window_passes.items()}
    for k, inc in window_increase.items():
        for i, tl in enumerate(t_labels):
            log[f'window_loss_increase/tile{k}_t{tl}'] = inc[i].item()
    if 'attn_res_alpha' in pv:
        # AttnRes: the final layer's mixing weight on the patch embedding per noise level (how much it reads the input
        # directly), and the full layer x source weights at the noisiest, middle and cleanest noise level
        alpha = pv['attn_res_alpha'] # [t, sublayers + final, sources]
        for i, tl in enumerate(t_labels):
            log[f'attn_res_emb_weight/t{tl}'] = alpha[i, -1, 0].item()
        rows, cols = diag_lib.attn_res_labels(arch['depth'], alpha.shape[2])
        images['attn_res_alpha'] = diag_lib.attn_res_figure(alpha.numpy(), rows, cols, t_labels,
                                                            os.path.join(out_dir, 'diagnostics', f'attn_res_alpha_{step}.png'), step)
    if 'skip_ratio' in pv: # skip pathway: RMS of the gated input patches / the trunk output, per noise level
        for i, tl in enumerate(t_labels):
            log[f'skip_ratio/t{tl}'] = pv['skip_ratio'][i, 0].item()
    if 'bypass_ratio' in pv: # gated bottleneck: RMS of the gated full-rank path / the bottleneck path, per noise level
        for i, tl in enumerate(t_labels):
            log[f'bypass_ratio/t{tl}'] = pv['bypass_ratio'][i, 0].item()
    band_labels = [f'band{k}' for k in range(diag_freq_bands)]
    for k, bl in enumerate(band_labels):
        log[f'freq_err/{bl}'] = pv['freq_rel_err'][:, k].mean().item()
        # at the cleanest noise level: model error relative to passing the input through / to the Wiener filter
        # (> 1 = the model loses detail it was given)
        log[f'freq_vs_copy/{bl}'] = (pv['freq_rel_err'][-1, k] / pv['freq_rel_err_copy'][-1, k]).item()
        log[f'freq_vs_wiener/{bl}'] = (pv['freq_rel_err'][-1, k] / pv['freq_rel_err_wiener'][-1, k]).item()
    if quad_sampling is not None: # stability of the layout along sampling, seams, detail per level vs real images
        qs = quad_sampling
        for t_pick in (0.25, 0.5, 0.75, 0.9):
            i = int((qs['t'] - t_pick).abs().argmin())
            log[f'layout/agree_final_t{t_pick:g}'] = qs['agree_final'][i].item()
        log['layout/agree_prev_mean'] = qs['agree_prev'][1:].mean().item() if len(qs['agree_prev']) > 1 else float('nan')
        for k in ('settle_t', 'seam', 'seam_cross', 'seam_real', 'seam_cross_real'):
            log[f'layout/{k}'] = qs[k].item()
        for l, p_ in enumerate(denoiser.net.geo.patches):
            log[f'layout/hf_ratio_p{p_}'] = qs['hf_ratio'][l].item()
    if trajectory is not None: # per t0 and band: sampled-from-t0 error / one-step error (1 = the sampler adds nothing), final spectrum
        for i, t0 in enumerate(trajectory_t0s):
            for k, bl in enumerate(band_labels):
                log[f'trajectory/excess_from_t{t0:g}_{bl}'] = (trajectory['traj_err'][i, k] / trajectory['onestep_err'][i, k]).item()
                log[f'trajectory/spectrum_from_t{t0:g}_{bl}'] = trajectory['traj_spectrum'][i, k].item()
    # 6. sample vs real spectrum, log10 ratio per band (0 = matches real images)
    spec_ratio = torch.log10(spectrum.result() / real_spectrum).cpu()
    for k, bl in enumerate(band_labels):
        log[f'spectrum_log_ratio/{bl}'] = spec_ratio[k].item()
    d = os.path.join(out_dir, 'diagnostics')
    images['freq_err'] = diag_lib.heatmap(pv['freq_rel_err'].numpy(), [f't={tl}' for tl in t_labels], band_labels,
                                          f'held-out relative prediction error by frequency band (iter {step})', os.path.join(d, f'freq_err_{step}.png'))
    if 'attn_entropy' in pv:
        images['attn_entropy'] = diag_lib.heatmap(pv['attn_entropy'].numpy(), [f't={tl}' for tl in t_labels], [f'b{b + 1}' for b in range(pv['attn_entropy'].shape[1])],
                                              f'attention entropy, normalized (iter {step})', os.path.join(d, f'attn_entropy_{step}.png'), log=False)
        images['attn_dist'] = diag_lib.heatmap(pv['attn_dist'].numpy(), [f't={tl}' for tl in t_labels], [f'b{b + 1}' for b in range(pv['attn_dist'].shape[1])],
                                               f'mean attention distance / uniform (iter {step})', os.path.join(d, f'attn_dist_{step}.png'), log=False)
    if window_increase:
        images['window_loss_increase'] = diag_lib.heatmap(
            torch.stack([window_increase[k] for k in window_tiles]).numpy(), [f'tile {k}x{k} ({k * arch["patch_size"]}px)' for k in window_tiles],
            [f't={tl}' for tl in t_labels], f'held-out loss increase with attention confined to tiles (iter {step})',
            os.path.join(d, f'window_loss_increase_{step}.png'), log=False)
    record.update({'iter': step, 'scalars': log, 't': diag_ts.tolist(),
                   'passes': {split: {k: v.tolist() for k, v in p.items()} for split, p in passes.items()},
                   'window_loss_increase': {f'tile{k}': v.tolist() for k, v in window_increase.items()},
                   'trunk_pass': {k: trunk_pass[k].tolist() for k in ('v_loss', 'x_mse', 'freq_rel_err')} if trunk_pass is not None else None,
                   'sensitivity': {head: {k: v.tolist() for k, v in sens.items()} for head, sens in sensitivity.items()},
                   'trajectory': dict({k: v.tolist() for k, v in trajectory.items()}, t0=trajectory_t0s) if trajectory is not None else None,
                   'layout': dict({k: v.tolist() for k, v in layout.items()}, patches=denoiser.net.geo.patches,
                                  sampling={k: v.tolist() for k, v in quad_sampling.items()} if quad_sampling is not None else None)
                             if layout is not None else None})
    with open(os.path.join(d, f'diag_{step}.json'), 'w') as f:
        json.dump(record, f)
    timer.lap('diagnostic plots / json')
    log['diag_minutes'] = (time.time() - t_start) / 60
    return out['fid'], log, images

@torch.no_grad()
def save_samples(step):
    # one sample for each of 64 evenly spaced classes, fixed noise so grids are comparable over training and across CFG scales:
    # {out_dir}/samples/samples_{step}.png at fid_cfg, samples/samples_{step}_cfg{g}.png at sample_cfg
    labels = torch.linspace(0, num_classes - 1, 64).long().to(device)
    settings = [(fid_cfg, (fid_interval_min, fid_interval_max), '')]
    if sample_cfg > 0:
        settings.append((sample_cfg, (sample_interval_min, sample_interval_max), f'_cfg{sample_cfg:g}'))
    names = [class_names[i] for i in labels.tolist()]
    if is_gauss: # the live (training) weights' geometry on held-out images, before switching to the sampling weights
        global geo_val, geo_stats_x
        if 'geo_val' not in globals(): # 6 held-out images drawn, 256 for the geometry statistics
            gv = MemmapImages(os.path.join(data_dir, 'val'))
            geo_val = to_model_input(gv.get(spaced(len(gv), 6))[0], flip=False, device=device)
            geo_stats_x = to_model_input(gv.get(spaced(len(gv), 256))[0], flip=False, device=device)
        was = denoiser.training
        denoiser.eval()
        geo_t = save_geometry_live(denoiser.net, geo_val, None, os.path.join(samples_dir, f'geometry_{step}.png'), noise_scale, x_stats=geo_stats_x)
        denoiser.train(was)
        with open(os.path.join(out_dir, 'geometry_vs_t.jsonl'), 'a') as fh: # geometry vs t over training, for plotting
            fh.write(json.dumps({'iter': step, 'stats': {f'{t:.3f}': v for t, v in geo_t.items()}}) + '\n')
        if wandb_log:
            wandb.log({f'geometry_t/{k}_t{t:.2f}': v for t, st in geo_t.items() for k, v in st.items()
                       if k in ('offset_mean', 'scale_p5', 'scale_p95', 'aspect_p50', 'aspect_p95', 'rotation_p95', 'outside_frame', 'scale_within', 'scale_between',
                                'rotation_mean', 'rotation_same_sign', 'rotation_within')}, step=step)
    with ema_weights(denoiser, 1):
        denoiser.eval()
        for cfg, interval, suffix in settings:
            denoiser.cfg_scale, denoiser.cfg_interval = cfg, interval
            denoiser.steps, denoiser.method, denoiser.eta = num_sampling_steps, sampling_method, sampling_eta
            if is_quadtree: # record the layouts, for the boundary overlays
                denoiser.net.record_layouts(True)
            with torch.random.fork_rng(devices=[device] if device_type == 'cuda' else []):
                torch.manual_seed(0)
                with ctx:
                    x = denoiser.generate(labels)
            save_labeled_grid(x, names, os.path.join(samples_dir, f'samples_{step}{suffix}.png'))
            if is_quadtree:
                save_layout_grids(denoiser.net, x, names, os.path.join(samples_dir, f'samples_{step}{suffix}'), denoiser.net.router.history)
                denoiser.net.record_layouts(False)
            if is_gauss: # the token frames at the end of sampling, drawn on the samples
                save_geometry_grid(denoiser.net, x, names, os.path.join(samples_dir, f'samples_{step}{suffix}_geometry.png'))
        denoiser.train()

def save_phema_snapshots():
    # one file per power EMA at this step: a full denoiser state dict (parameters = that EMA, buffers = the live model's)
    # plus what posthoc_ema.py needs to weight and rebuild it
    d = os.path.join(out_dir, 'phema')
    os.makedirs(d, exist_ok=True)
    store = torch.bfloat16 if phema_dtype == 'bfloat16' else torch.float32
    base = denoiser.state_dict()
    names = [n for n, _ in denoiser.named_parameters()]
    for std, ema in zip(phema.stds, phema.emas):
        sd = dict(base)
        sd.update({n: e.detach().to('cpu', store) for n, e in zip(names, ema)})
        path = os.path.join(d, f'phema-{iter_num:08d}-{std:.3f}.pt')
        torch.save({'t': iter_num, 'std': std, 'model': sd, 'params': names, 'denoiser_args': denoiser_args, 'epoch': iter_num / iters_per_epoch},
                   path + '.tmp')
        os.replace(path + '.tmp', path)

def save_checkpoint():
    ema1, ema2 = ema_state_dicts(denoiser)
    checkpoint = {
        'model': denoiser.state_dict(),
        'model_ema1': ema1,
        'model_ema2': ema2,
        'projector': projector.state_dict() if projector is not None else None,
        'masker': masker.state_dict() if masker is not None else None,
        'loss_weighting': loss_weighter.state_dict() if loss_weighter is not None else None,
        'disp_balancer': disp_balancer.state_dict() if disp_balancer is not None else None,
        'optimizer': optimizer.state_dict(),
        'denoiser_args': denoiser_args,
        'iter_num': iter_num,
        'epoch': iter_num / iters_per_epoch,
        'best_fid': best_fid,
        'config': config,
        'wandb_run_id': wandb_run_id,
        'train_seconds': train_seconds,
        'phema': phema.state() if phema is not None else None,
    }
    if extra_ema is not None:
        checkpoint['fixed_ema_9998'] = extra_ema
        if iter_num in fixed_exports:
            # Export independent EMA1-format files so eval_jit doesn't load all copies.
            for tag, weights in [('9996', ema2), ('9998', dict(denoiser.state_dict()))]:
                if tag == '9998':
                    weights.update(zip(dict(denoiser.named_parameters()), extra_ema))
                target = os.path.join(out_dir, f'fixed_{tag}_{iter_num}.pt')
                torch.save(dict(model_ema1=weights, denoiser_args=denoiser_args, iter_num=iter_num,
                                epoch=iter_num / iters_per_epoch, config=config), target + '.tmp')
                os.replace(target + '.tmp', target)
    if (keep_iters and iter_num % keep_iters == 0) or iter_num in keep_at or (keep_ckpt_at_eval and (iter_num % eval_iters == 0 or iter_num == max_iters)):
        # milestone for eval_jit.py / eval_linear.py: the EMA1 weights and what's needed to rebuild the model
        milestone = os.path.join(out_dir, f'ckpt_{iter_num}.pt')
        torch.save({'model_ema1': ema1, 'denoiser_args': denoiser_args, 'iter_num': iter_num, 'epoch': iter_num / iters_per_epoch,
                    'config': config}, milestone + '.tmp')
        os.replace(milestone + '.tmp', milestone)
    # Commit the resume point last, once its eval files are complete.
    t_save = time.time()
    tmp_path = os.path.join(out_dir, 'ckpt.pt.tmp')
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, os.path.join(out_dir, 'ckpt.pt'))
    print(f"saved checkpoint to {out_dir} at iter {iter_num} (epoch {iter_num / iters_per_epoch:.2f}) in {time.time() - t_save:.1f}s")

# logging
if ddp.primary and wandb_log:
    import wandb
    if wandb_run_id is None:
        wandb_run_id = uuid.uuid4().hex[:8] # stored in the checkpoint so a resumed run continues the same wandb run
    wandb.init(project=wandb_project, name=wandb_run_name, group=dataset, config=config, id=wandb_run_id, resume='allow')

eval_iters = eval_every_epochs * iters_per_epoch
from jit_common import fid_history, converged
# the convergence rule's curve: the in-loop guided FID (what the study decides on) when it is measured, else the unguided FID
fid_hist = ([(int(round(e * FULL_TRAIN / effective_batch_size)), v) for e, v in predict_fid.history(out_dir, 'val/guided_fid')] if guided_eval else
            fid_history(out_dir)) if ddp.primary and converge_tol > 0 else []
fid_hist = [h for h in fid_hist if h[0] <= iter_num] # the evals so far (resume)
if ddp.primary and iter_num > 0 and os.path.isdir(os.path.join(out_dir, 'diagnostics')): # the prediction histories and the last guided scale
    _cut = iter_num * effective_batch_size / FULL_TRAIN + 1e-9
    hist_fid[:] = [h for h in predict_fid.history(out_dir, 'val/fid') if h[0] <= _cut]
    hist_gfid[:] = [h for h in predict_fid.history(out_dir, 'val/guided_fid') if h[0] <= _cut]
    _cfgs = [h for h in predict_fid.history(out_dir, 'val/guided_cfg') if h[0] <= _cut]
    guided_cfg_prev = _cfgs[-1][1] if _cfgs else None
settle_preds = [p for p in (predict_fid.predict(hist_gfid[:i], settle_target_epochs, pred_floor()) for i in range(1, len(hist_gfid) + 1))]
save_iters = max(1, save_every_epochs * iters_per_epoch)
keep_iters = keep_ckpt_every_epochs * iters_per_epoch

# training loop
def training_loss(X, Y, global_microstep):
    loss_repa = loss_disp = None
    with ctx:
        loss_parts = {}
        if masker is None and not (encoder is not None and repa_adapter == 'mta') and not skip_stop_grad and loss_weighter is None and not token_sizes and ex_slot is None:
            draws = input_streams.diffusion(global_microstep) if replay_inputs else None
            loss_fm = denoiser(X, Y, streams=draws, shard=ddp if ddp.active else None) if replay_inputs else denoiser(X, Y)
            loss_parts['skip'] = loss_fm
        else:
            if replay_inputs:
                raise ValueError('replay_inputs requires the standard JiT loss')
            # same loss, but exposing this forward's t / dropped labels (the PixelREPA adapter is conditioned on them)
            # and, with skip_stop_grad, adding the trunk-only prediction's loss
            token_mask = masker.sample(len(X), mask_ratio, mask_prob, device) if masker is not None else None
            # two token sizes: each path backpropagates right after its forward (peak memory = the larger path)
            path_backward = (lambda l: (l / gradient_accumulation_steps).backward()) if token_sizes else None
            # two token sizes + Dispersive Loss: each forward's term, from that forward's captured blocks
            path_disp = (lambda: sum(dispersive_loss(ddp.global_features(c.out, disp_pool), disp_temp, disp_kind, pool=disp_pool, group=disp_group) for c in disp_captures) / len(disp_captures)) \
                if token_sizes and disp_captures else None
            loss_fm, t_used, y_used = flow_loss(denoiser, X, Y, masker, token_mask, mask_weighting, return_aux=True, parts=loss_parts,
                                                weighter=loss_weighter, backward=path_backward,
                                                net_kwargs={'exemplar_exclude': EX_AUX} if ex_slot is not None else None,
                                                path_aux=(lambda: disp_weight * path_disp()) if path_disp else None)
        loss = loss_fm
        if encoder is not None:
            target = encoder(X, grid)
            if repa_adapter == 'mlp':
                loss_repa = repa_loss(capture.out, target, projector)
            else:
                loss_repa = mta_loss(capture.out, target, projector, t_used, y_used)
            loss = loss + repa_coeff * loss_repa
        if disp_captures and token_sizes: # added (and backpropagated) per path inside flow_loss
            loss_disp = loss_parts['aux'] / disp_weight
        elif disp_captures:
            loss_disp = sum(dispersive_loss(ddp.global_features(c.out, disp_pool), disp_temp, disp_kind, pool=disp_pool, group=disp_group) for c in disp_captures) / len(disp_captures)
            loss = loss + disp_weight * loss_disp
        loss = loss / gradient_accumulation_steps # scale the loss to account for gradient accumulation
    return loss, loss_parts, loss_repa, loss_disp


if loss_weighter is not None:
    loss_weighter.distributed_training = ddp.active
train_step = ddp.wrap(training_loss, denoiser, projector, masker, loss_weighter,
                      dynamic=bool(kv_prefix_len or skip_stop_grad or masker is not None or projector is not None))
if ddp.active:
    torch.manual_seed(1337 + seed + 7919*iter_num + 104729*ddp.rank)
    sampler = PixelShard(sampler, ddp)
if data_workers > 0:
    prefetcher = Prefetcher(data, sampler, device, flip=True, workers=data_workers, depth=data_prefetch, aux=ex_slot)
X, Y = get_batch(iter_num * gradient_accumulation_steps) # first unconsumed batch
t0 = time.time()
data_seconds = 0.0 # per step: host time spent in get_batch (reset every iteration)
local_iter_num = 0 # number of iterations in the lifetime of this process
win_seconds, win_iters = 0.0, 0
while True:

    # determine and set the learning rate for this iteration
    lr_now = get_lr(iter_num)
    for param_group in optimizer.param_groups:
        param_group['lr'] = param_group['peak_lr'] * lr_now / lr

    # FID eval of EMA weights
    due_eval = (eval_only or (iter_num > 0 and local_iter_num > 0 and (iter_num % eval_iters == 0 or iter_num == max_iters or iter_num in keep_at)))
    if due_eval and ddp.primary:
        fid, eval_log, eval_images = evaluate(iter_num)
        save_samples(iter_num)
        eval_timer.lap('sample grids')
        progress_gifs = {}
        if progress_gif:
            try: # animation must never stop training
                progress_gifs = make_progress_gifs(out_dir)
            except Exception as e:
                print(f"warning: progress gif failed ({type(e).__name__}: {e}); training continues")
            eval_timer.lap('progress gifs')
        trend_images = {}
        if trend_plots and diag:
            try: # plotting must never stop training
                plot_trends.VERBOSE = False
                trend_images = plot_trends.make_run_figures(out_dir)
            except Exception as e:
                print(f"warning: trend plots failed ({type(e).__name__}: {e}); training continues")
            eval_timer.lap('trend plots')
        eval_log.update({f"eval_minutes/{k.replace(' / ', '_').replace(' ', '_')}": v for k, v in eval_timer.times.items()})
        print(eval_timer.summary())
        best_fid = min(best_fid, fid)
        if settle_tol > 0:
            settle_preds.append(eval_log.get('pred/guided_at_target'))
            _ep = iter_num * effective_batch_size / FULL_TRAIN
            _p = settle_preds[-1]
            _why = None
            if _ep >= settle_max_epochs - 1e-6:
                _why = f'reached {settle_max_epochs:g} epochs'
            elif _ep >= settle_min_epochs - 1e-6 and predict_fid.settled(settle_preds, settle_tol, settle_patience):
                _why = f'guided prediction settled ({_p:.2f})'
            elif _ep >= settle_min_epochs - 1e-6 and settle_kill > 0 and _p is not None and _p > settle_kill:
                _why = f'guided prediction {_p:.2f} above the search best x margin ({settle_kill:.2f})'
            print(f"settle check: predicted guided FID at epoch {settle_target_epochs:g}: {_p}" + (f" -> stopping: {_why}" if _why else ""))
            if _why: # (the candidate's end, whether by the rule or at its cap: the search reads settled.json)
                max_iters = min(max_iters, iter_num)
                with open(os.path.join(out_dir, 'settled.json'), 'w') as _f:
                    json.dump({'iter': iter_num, 'epochs': _ep, 'reason': _why, 'pred_guided': _p, 'pred_fid': eval_log.get('pred/fid_at_target'),
                               'preds': settle_preds}, _f, indent=1)
        if converge_tol > 0 and (not guided_eval or eval_log.get('val/guided_fid') is not None):
            fid_hist.append((iter_num, float(eval_log['val/guided_fid'] if guided_eval else fid)))
            _conv, _detail = converged(fid_hist, converge_tol, converge_window, converge_patience, converge_min_epochs * iters_per_epoch)
            if _detail:
                print(f"convergence check: {_detail}" + (" -> converged, stopping" if _conv else ""))
            if _conv and iter_num < max_iters:
                max_iters = iter_num # this step's checkpoint, snapshots and the loop's exit follow as for the planned end
                with open(os.path.join(out_dir, 'converged.json'), 'w') as _f:
                    json.dump({'iter': iter_num, 'epoch': iter_num / iters_per_epoch, 'detail': _detail, 'tol': converge_tol,
                               'window': converge_window, 'patience': converge_patience}, _f, indent=1)
        extra = ''.join(f", {k.split('/')[-1]} {eval_log[k]:.3f}" for k in ('val/fd_dino', 'val/precision', 'val/recall', 'val/fid_raw', 'mem/nn_ratio') if k in eval_log)
        loss_str = ', '.join(f"{k.split('/')[-1].replace('_', ' ')} {eval_log[k]:.4f}" for k in ('eval/train_loss', 'eval/val_loss') if k in eval_log)
        print(f"iter {iter_num} (epoch {iter_num / iters_per_epoch:.2f}): {loss_str}, FID-{fid_num_images / 1000:g}k {fid:.2f}, IS {eval_log['val/is']:.1f} (cfg {fid_cfg}){extra}")
        alloc = getattr(denoiser.net, 'alloc', None)
        if alloc is not None: # the token allocation: fine tokens' relative gain and how often each noise range trains them
            gain = alloc.gain().tolist(); tot = alloc.count.sum(0).clamp_min(1)
            share = (alloc.count[1] / tot).tolist()
            edges = [(lo, hi) for lo, hi in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0))]
            centres = torch.sigmoid(torch.linspace(-alloc.logit_range, alloc.logit_range, alloc.bins + 1)[:-1] + alloc.logit_range / alloc.bins).tolist()
            summ = []
            for lo, hi in edges:
                ix = [i for i, c in enumerate(centres) if lo <= c < hi]
                if ix:
                    summ.append(f"t {lo:.1f}-{hi:.1f}: gain {sum(gain[i] for i in ix) / len(ix):+.3f}, fine share so far {sum(share[i] for i in ix) / len(ix):.2f}")
                    eval_log[f'alloc/gain_t{lo:.1f}'] = sum(gain[i] for i in ix) / len(ix)
                    eval_log[f'alloc/fine_share_t{lo:.1f}'] = sum(share[i] for i in ix) / len(ix)
            print('token allocation: ' + '; '.join(summ))
        if loss_weighter is not None: # the learned per-level weights / per-level normalization factors
            lw = loss_weighter.summary()
            eval_log.update({f'loss_weighting/{k}': v for k, v in lw.items()})
            print('loss weighting: ' + ', '.join(f'{k} {v:.3g}' for k, v in lw.items()))
        if wandb_log:
            wandb.log({
                "iter": iter_num,
                "epoch": iter_num / iters_per_epoch,
                "train_hours": train_seconds / 3600,
                **eval_log,
                **{f"diag_img/{k}": wandb.Image(v) for k, v in eval_images.items()},
                **{f"trends/{k}": wandb.Image(v) for k, v in trend_images.items()},
                **{f"samples/progress{k}": wandb.Video(v, format='gif') for k, v in progress_gifs.items()},
            }, step=iter_num)
        t0 = time.time() # don't count eval time in the next iteration's timing

    if due_eval and ddp.active:
        max_iters = ddp.sync_limit(max_iters)
        t0 = time.time()
    if eval_only:
        break

    if phema is not None and iter_num > 0 and local_iter_num > 0 and (iter_num % phema_iters == 0 or iter_num == max_iters or iter_num in keep_at or iter_num % eval_iters == 0):
        if ddp.primary:
            save_phema_snapshots()
    if iter_num > 0 and local_iter_num > 0 and (iter_num % save_iters == 0 or iter_num == max_iters or (keep_iters and iter_num % keep_iters == 0) or iter_num in keep_at or iter_num % eval_iters == 0):
        if ddp.primary:
            save_checkpoint()
        ddp.barrier()
        t0 = time.time() # don't count the save in the next iteration's timing

    # termination conditions
    if iter_num >= max_iters:
        break

    # forward backward update, with optional gradient accumulation to simulate larger batch size
    data_seconds = 0.0
    timing = phase_timing > 0 and 5 <= local_iter_num < 5 + phase_timing
    if ddp.primary and profile_steps > 0 and local_iter_num == 5:
        from torch.profiler import profile as _profile, ProfilerActivity
        profiler = _profile(activities=[ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device_type == 'cuda' else []), record_shapes=False)
        profiler.__enter__()
    def tick(name): # phase_timing: synchronized wall time per phase
        if timing:
            if device_type == 'cuda':
                torch.cuda.synchronize()
            now = time.perf_counter()
            phase_acc[name] = phase_acc.get(name, 0.0) + now - phase_clock[0]
            phase_clock[0] = now
    if timing:
        if device_type == 'cuda':
            torch.cuda.synchronize()
        phase_clock[0] = time.perf_counter()
    logged_loss = 0.0
    for micro_step in range(gradient_accumulation_steps):
        global_microstep = iter_num * gradient_accumulation_steps + micro_step
        with ddp.accumulate(train_step, micro_step, gradient_accumulation_steps):
            loss, loss_parts, loss_repa, loss_disp = train_step(X, Y, global_microstep)
            if iter_num % log_interval == 0:
                logged_loss += loss_parts['skip'].detach() / gradient_accumulation_steps
            tick('forward')
            # immediately fetch the next batch while the GPU works on the forward pass
            t_data = time.time()
            X, Y = get_batch(global_microstep + 1)
            data_seconds += time.time() - t_data # host time reading the next batch (the GPU only overlaps it with the forward)
            tick('data')
            if not token_sizes: # (already backpropagated per path)
                loss.backward()
            tick('backward')
        # 4. optimization health: grad norms and update/weight ratios per block (only on logging iterations)
    log_opt = diag_opt_stats and iter_num % log_interval == 0
    if log_opt:
        named = [(n, p) for n, p in denoiser.named_parameters() if p.requires_grad]
        grad_norms = diag_lib.grouped_norms((n, p.grad) for n, p in named)
        weights_before = [(n, p.detach().clone()) for n, p in named]
    # clip the gradient
    if grad_clip != 0.0:
        torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
    tick('log stats / clip')
    optimizer.step()
    tick('optimizer')
    if log_opt:
        update_norms = diag_lib.grouped_norms((n, p.detach() - w) for (n, p), (_, w) in zip(named, weights_before))
        weight_norms = diag_lib.grouped_norms(weights_before)
        del weights_before
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)
    denoiser.update_ema(iter_num)
    if extra_ema is not None:
        with torch.no_grad():
            torch._foreach_lerp_(extra_ema, list(denoiser.parameters()), 0.0002)
    if phema is not None:
        phema.update(denoiser.parameters(), iter_num + 1) # t = optimizer steps taken, counting this one
    tick('ema')
    if ddp.primary and profile_steps > 0 and local_iter_num == 4 + profile_steps:
        if device_type == 'cuda':
            torch.cuda.synchronize()
        profiler.__exit__(None, None, None)
        sort_key = 'self_cuda_time_total' if device_type == 'cuda' else 'self_cpu_time_total'
        print(f"profile over {profile_steps} training steps (top ops by GPU self time):\n" +
              profiler.key_averages().table(sort_by=sort_key, row_limit=30, max_name_column_width=70), flush=True)
        profiler.export_chrome_trace(os.path.join(out_dir, 'profile_trace.json'))
        print(f"trace: {os.path.join(out_dir, 'profile_trace.json')}", flush=True)
    if timing and local_iter_num == 4 + phase_timing:
        tot = sum(phase_acc.values())
        print(f"phase timing over {phase_timing} steps (GPU synchronized per phase, ms/step): " +
              ', '.join(f"{k} {v / phase_timing * 1e3:.0f}" for k, v in phase_acc.items()) +
              f"; total {tot / phase_timing * 1e3:.0f} ms = {effective_batch_size * phase_timing / tot:.0f} img/s", flush=True)

    if local_iter_num == 1 and compile and compile_mode == 'blocks' and hasattr(denoiser.net, 'blocks'):
        # compile health check: the blocks' branches must have compiled graphs, or every block runs op by op (silently)
        try:
            from torch._dynamo.eval_frame import _debug_get_cache_entry_list
            from model_jit import JiTBlock
            counts = {}
            for nm in ('attn_branch', 'mlp_branch'):
                fn = getattr(JiTBlock, nm)
                code = getattr(fn, '_torchdynamo_orig_callable', getattr(fn, '__wrapped__', fn)).__code__
                counts[nm] = len(_debug_get_cache_entry_list(code))
            msg = ', '.join(f'{k} {v} compiled graph(s)' for k, v in counts.items())
            if min(counts.values()) == 0:
                print(f"WARNING compile check: {msg}: the block branches are running UNCOMPILED (op by op: much slower, more memory)", flush=True)
            else:
                print(f"compile check: {msg}", flush=True)
        except Exception as e:
            print(f"compile check: could not inspect ({type(e).__name__}: {e})", flush=True)

    # timing and logging
    if ddp.active and device_type == 'cuda' and iter_num % log_interval == 0:
        torch.cuda.synchronize()
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    train_seconds += dt
    win_seconds += dt; win_iters += 1 # (the logged rate: every iteration since the last log line, eval / save time excluded)
    if iter_num % log_interval == 0:
        # Log the global optimizer batch, including all accumulation steps.
        # with skip_stop_grad, the logged loss is the with-skip prediction's (comparable to other runs); the trunk's separately
        lossf = ddp.mean(logged_loss).item()
        loss_trunkf = ddp.mean(loss_parts['trunk']).item() if 'trunk' in loss_parts else None
        if encoder is not None:
            loss_repa = ddp.mean(loss_repa)
        if not math.isfinite(lossf):
            raise RuntimeError(f"loss is {lossf} at iter {iter_num}, stopping")
        imgs_per_sec = effective_batch_size * win_iters / win_seconds # averaged over the iterations since the last log line
        dt = win_seconds / win_iters
        win_seconds, win_iters = 0.0, 0
        repa_str = (f", repa {loss_repa.item():.4f}" if encoder is not None else "") + (f", disp {loss_disp.item():.4f}" if disp_captures else "")
        if disp_captures and disp_kind == 'infonce_l2':
            # pinned at the floor log(1/B): every pair looks maximally far apart for tau, so the term gives no gradient, and the
            # network got there by growing its features (the plain form isn't scale-invariant). 10 logged steps in a row there: stop.
            # Not applied to infonce_l2n: its best value (all pairs orthogonal) is the loss's goal, reached by spreading content or
            # by carrying noise alike, so only FID / the probes can tell; a 2026-11-03 guard on it stopped pooled runs at ~1.6 epochs
            k_fine = round(fine_frac * batch_size) if token_sizes else 0 # two token sizes: the term averages two sub-batches' floors
            best = lambda n: math.log(1.0 / min(n, disp_group or n)) # every pair maximally far (within a group, with --disp_group)
            floor = best(batch_size) if not k_fine else ((batch_size - k_fine) * best(batch_size - k_fine) + k_fine * best(k_fine)) / batch_size
            disp_pinned = disp_pinned + 1 if loss_disp.item() < floor + 0.05 else 0
            if disp_pinned >= 10:
                print(f"dispersive loss pinned at its best possible value {floor:.2f} for 10 logged steps (no gradient): stopping. "
                  + "Use a scale-invariant form (--disp_kind=infonce_l2n)", flush=True)
                sys.exit(3) # (exit code 3: stopped by this guard, a finished negative result rather than a crash)
        grad_str = f", grad norm {math.sqrt(sum(v ** 2 for v in grad_norms.values())):.4f}" if log_opt else ""
        trunk_str = f", trunk-only loss {loss_trunkf:.4f}" if loss_trunkf is not None else ""
        geo_stats = denoiser.net.geometry_stats() if is_gauss else {} # the training batch's token geometry
        g_ = geo_stats
        geo_str = (f", geometry: offset mean {g_['offset_mean']:.3f} / p95 {g_['offset_p95']:.3f}, scale p5/p50/p95 {g_['scale_p5']:.2f}/"
                   f"{g_['scale_p50']:.2f}/{g_['scale_p95']:.2f} [{g_['scale_min']:.2f}, {g_['scale_max']:.2f}]"
                   + f", log-scale std within/between images {g_['scale_within']:.3f}/{g_['scale_between']:.3f}"
                   + f", elongation p50/p95 {g_['aspect_p50']:.2f}/{g_['aspect_p95']:.2f}"
                   + (f", |rotation| p50/p95/max {g_['rotation_p50']:.1f}/{g_['rotation_p95']:.1f}/{g_['rotation_max']:.1f}deg, signed mean "
                      f"{g_['rotation_mean']:+.1f}deg, same sign {g_['rotation_same_sign']:.0%}, within-image std {g_['rotation_within']:.1f}deg"
                      if denoiser.net.max_rotation > 0 else '')) if g_ else ""
        print(f"iter {iter_num} (epoch {iter_num / iters_per_epoch:.2f}): loss {lossf:.4f}{trunk_str}{repa_str}{grad_str}{geo_str}, time {dt*1000:.2f}ms "
              f"(data {data_seconds*1000:.0f}ms), {imgs_per_sec:.0f} img/s" + (f", {imgs_per_sec * tokens_per_img / 1e3:.0f}k tok/s" if tokens_per_img else ""))
        if ddp.primary and wandb_log:
            log = {
                "iter": iter_num,
                "epoch": iter_num / iters_per_epoch,
                "train_hours": train_seconds / 3600,
                "train/loss": lossf,
                **({"train/loss_trunk": loss_trunkf} if loss_trunkf is not None else {}),
                "lr": lr_now,
                "imgs_per_sec": imgs_per_sec,
                **({"tokens_per_sec": imgs_per_sec * tokens_per_img} if tokens_per_img else {}),
                "data_ms": data_seconds * 1000,
            }
            if optimizer_type == 'muon':
                log["lr_muon"] = peak_muon_lr * lr_now / lr
            if encoder is not None:
                log["train/repa_loss"] = loss_repa.item()
            if disp_captures:
                log["train/disp_loss"] = loss_disp.item()
            if disp_balancer is not None: # each branch's running gradient norm at the block, before scaling
                log.update({f"train/balance_norm_{k}": v for k, v in disp_balancer.avg_norms().items()})
            log.update({f"geometry/{k}": v for k, v in geo_stats.items()})
            if log_opt:
                log["grad_norm/total"] = math.sqrt(sum(v ** 2 for v in grad_norms.values()))
                log.update({f"grad_norm/{k}": v for k, v in grad_norms.items()})
                log.update({f"update_ratio/{k}": update_norms[k] / (weight_norms[k] + 1e-12) for k in update_norms})
                log.update({f"weight_norm/{k}": v for k, v in weight_norms.items()})
            wandb.log(log, step=iter_num)
        # same stats to a local file, for plot_trends.py (independent of wandb)
        record = {'iter': iter_num, 'epoch': iter_num / iters_per_epoch, 'images': iter_num * effective_batch_size,
                  'loss': lossf, 'lr': lr_now, 'imgs_per_sec': imgs_per_sec, 'data_ms': data_seconds * 1000}
        if loss_trunkf is not None:
            record['loss_trunk'] = loss_trunkf
        record.update({f'geometry_{k}': v for k, v in geo_stats.items()})
        if encoder is not None:
            record['repa_loss'] = loss_repa.item()
        if disp_captures:
            record['disp_loss'] = loss_disp.item()
        if disp_balancer is not None:
            record.update({f'balance_norm_{k}': v for k, v in disp_balancer.avg_norms().items()})
        if optimizer_type == 'muon':
            record['lr_muon'] = peak_muon_lr * lr_now / lr
        if log_opt:
            record['grad_norm'] = grad_norms
            record['update_ratio'] = {k: update_norms[k] / (weight_norms[k] + 1e-12) for k in update_norms}
            record['weight_norm'] = weight_norms # the ratio's denominator: a large ratio can just mean small weights
        if ddp.primary:
            with open(os.path.join(out_dir, 'train_log.jsonl'), 'a') as f:
                f.write(json.dumps(record) + '\n')
    iter_num += 1
    local_iter_num += 1

ddp.close()
print(f"done. best FID-{fid_num_images / 1000:g}k {best_fid:.2f}. final eval with:\n$ python eval_jit.py --ckpt={os.path.join(out_dir, 'ckpt.pt')} --data_dir={data_dir}")
