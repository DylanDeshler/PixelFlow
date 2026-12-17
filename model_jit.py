# Vendored from https://github.com/LTH14/JiT (commit cbc743a, MIT license, see LICENSE_JiT).
# Local changes: attn_bias is created on query.device instead of via .cuda(), so the model runs on any device;
# optional Attention Residuals (attn_res, see AttnResState), adaLN-single (adaln_single), a gated bottleneck
# (gated_bottleneck, see GatedBottleneckPatchEmbed), a skip pathway (skip_pathway, see SkipEmbed), DC-AE style conv
# stem / head (dcae_stem / dcae_head, see DCAEBranch), overlapping patches (patch_overlap; head_overlap for the output only) and LayerNorm in place of
# every RMSNorm (layernorm), all off by default, in which case the model is unchanged.
# --------------------------------------------------------
# References:
# SiT: https://github.com/willisma/SiT
# Lightning-DiT: https://github.com/hustvl/LightningDiT
# --------------------------------------------------------
import copy
import torch
import torch.nn as nn
import torch.utils.checkpoint
import math

import numpy as np
import torch.nn.functional as F
from util.model_util import VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, get_2d_sincos_pos_embed_from_grid, RMSNorm, rotate_half


class LayerNorm(nn.Module):
    """
    LayerNorm with a learnable gain and bias, computed in fp32 and returned in the input's dtype like JiT's RMSNorm
    (nn.LayerNorm under autocast returns fp32, which would promote whatever it feeds). Same eps attribute name as RMSNorm.
    """
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        return F.layer_norm(x.float(), self.weight.shape, self.weight, self.bias, self.variance_epsilon).to(x.dtype)


def make_norm(dim, layernorm=False):
    # every norm in the network: RMSNorm (JiT), or LayerNorm with layernorm=True
    return LayerNorm(dim, eps=1e-6) if layernorm else RMSNorm(dim, eps=1e-6)


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class BottleneckPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, pca_dim=768, embed_dim=768, bias=True, overlap=0):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        # overlap (patch_overlap): each token also sees `overlap` pixels of its neighbours on every side
        k = (patch_size[0] + 2 * overlap, patch_size[1] + 2 * overlap)
        self.proj1 = nn.Conv2d(in_chans, pca_dim, kernel_size=k, stride=patch_size, padding=overlap, bias=False)
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)
        return x


class GatedBottleneckPatchEmbed(BottleneckPatchEmbed):
    """
    JiT's low-rank bottleneck patch embedding plus a full-rank one behind a gate from the conditioning (time + class):
        embedding = proj2(proj1(patch)) + gate(c) * bypass(patch)
    The gate (computed by JiT.bottleneck_gate, zero-initialized) starts closed, i.e. exactly JiT's bottleneck, and can
    open where the input's fine detail is worth having (low noise) while staying shut where the patch is mostly noise.
    Both terms are linear in the patch, so this is one linear embedding whose rank depends on c, not two copies of it.
    Computed inside the embedder so token masking (a hook on its output) replaces the whole embedding.
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, pca_dim=768, embed_dim=768, bias=True, overlap=0):
        super().__init__(img_size, patch_size, in_chans, pca_dim, embed_dim, bias, overlap)
        self.bypass = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)

    def bypass_tokens(self, x):
        return self.bypass(x).flatten(2).transpose(1, 2)

    def forward(self, x, gate=None):
        out = super().forward(x)
        if gate is None:
            return out
        return out + gate.unsqueeze(1) * self.bypass_tokens(x)


class DCAEBranch(nn.Module):
    """
    Residual conv branch of a DC-AE style resampling layer (Chen et al. 2024, Deep Compression Autoencoder). At JiT's
    widths every DC-AE shortcut is an exact reshape (3 * 4^2 = 48, 48 * 4^2 = 768 = one 16px patch), so a DC-AE layer
    is shuffle(x + branch(x)) and the branch is a residual at one resolution:
        x + gate(c) * conv_k2(SiLU(conv3x3(modulate(RMSNorm_channels(x), shift(c), scale(c)))))   channels -> width -> channels
    adaLN modulation from the conditioning with a zero-initialized gate, so the branch starts as the identity.
    norm: 'channel' normalizes each pixel across its channels (RMSNorm, or LayerNorm with layernorm). For the 3-channel
    full-resolution branch that keeps only each pixel's colour direction and throws away its brightness. 'group' is
    GroupNorm over channel groups and space (gcd(32, channels) groups, as DC-AE's GroupNorm(32) where it divides), which
    keeps relative brightness.
    """
    def __init__(self, channels, width, kernel2, cond_dim, layernorm=False, norm='channel'):
        super().__init__()
        assert norm in ('channel', 'group'), f'dcae_norm must be channel or group, got {norm}'
        self.group_norm = norm == 'group'
        self.norm = nn.GroupNorm(math.gcd(32, channels), channels, eps=1e-6) if self.group_norm else make_norm(channels, layernorm)
        self.conv1 = nn.Conv2d(channels, width, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(width, channels, kernel_size=kernel2, padding=kernel2 // 2)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, 3 * channels, bias=True))

    def forward(self, x, c):
        shift, scale, gate = self.modulation(c).to(x.dtype).chunk(3, dim=-1)
        if self.group_norm: # NCHW, computed in fp32 and returned in x's dtype like the other norms
            h = self.norm(x.float()).to(x.dtype) * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        else:
            h = (self.norm(x.permute(0, 2, 3, 1)) * (1 + scale[:, None, None]) + shift[:, None, None]).permute(0, 3, 1, 2)
        h = self.conv2(F.silu(self.conv1(h)))
        return x + gate[:, :, None, None] * h


class DCAEStem(nn.Module):
    """
    DC-AE downsampling (the conv runs at the higher resolution of each stage) in front of JiT's patch embedding:
    a branch at full resolution (3 ch), PixelUnshuffle(4), a branch at the 4px level (48 ch), PixelShuffle(4) back to an
    image for the (unchanged) bottleneck patch embedding, which does the last 4 -> 16 step.
    """
    def __init__(self, in_chans, width, kernel2, cond_dim, layernorm=False, norm='channel'):
        super().__init__()
        self.full = DCAEBranch(in_chans, max(8, width // 4), kernel2, cond_dim, layernorm, norm) # 3 channels at full resolution: kept narrow
        self.quarter = DCAEBranch(in_chans * 16, width, kernel2, cond_dim, layernorm, norm)

    def forward(self, x, c):
        x = self.full(x, c)
        return F.pixel_shuffle(self.quarter(F.pixel_unshuffle(x, 4), c), 4)


class DCAEHead(nn.Module):
    """
    DC-AE upsampling (the conv runs at the lower resolution of each stage) on the predicted image: a branch at the token
    level (768 ch, one 16px patch per position), PixelShuffle(4), a branch at the 4px level (48 ch), PixelShuffle(4).
    """
    def __init__(self, in_chans, patch_size, width, kernel2, cond_dim, layernorm=False, norm='channel'):
        super().__init__()
        assert patch_size == 16, 'dcae_head is built for 16px patches (two 4x stages)'
        self.token = DCAEBranch(in_chans * 256, width, kernel2, cond_dim, layernorm, norm)
        self.quarter = DCAEBranch(in_chans * 16, width, kernel2, cond_dim, layernorm, norm)

    def forward(self, img, c):
        t16 = self.token(F.pixel_unshuffle(F.pixel_unshuffle(img, 4), 4), c) # two-stage ordering, so the shuffles invert
        return F.pixel_shuffle(self.quarter(F.pixel_shuffle(t16, 4), c), 4)


class SkipEmbed(nn.Module):
    """
    Skip pathway: a full-rank patch embedding of the noisy input that bypasses the trunk entirely and is added, behind
    a gate from the conditioning (JiT.skip_gate, zero-initialized), to the trunk's output just before the final layer
    (and the optional skip_head blocks). The trunk only ever sees the bottlenecked embedding, at every noise level, so
    it can't solve low-noise steps by editing the input locally; the input's fine detail is available only at the
    output stage. A separate module so token masking can blank masked patches here too (masking.TokenMasker).
    """
    def __init__(self, patch_size, in_chans, embed_dim):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size, bias=False)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


def resolve_skip_inject(skip_inject_block, depth):
    # skip_inject_block: 0 -> after the last block, k > 0 -> after block k, -k -> before the last k blocks
    after = depth if skip_inject_block == 0 else (depth + skip_inject_block if skip_inject_block < 0 else skip_inject_block)
    assert 1 <= after <= depth, f'skip_inject_block {skip_inject_block} is outside the {depth}-block trunk'
    return after


class SkipDecoderBlock(nn.Module):
    """
    One block of the skip pixel decoder. x: decoder tokens [B, L, n, dim] (n per patch); s: the patch's conditioning
    token [B, L, cond_dim]. Every token gets its own shift / scale / gate from its patch's conditioning token (PixelDiT's
    pixel-wise adaLN, optionally through a rank-`rank` bottleneck), then a SwiGLU MLP behind the gate. conv: a 3x3 conv
    over neighbouring tokens before the MLP, the only path that crosses patch boundaries.
    modulation=False: a plain residual MLP block (norm -> MLP -> residual, MLP output zero-initialized), no conditioning.
    """
    def __init__(self, n_tokens, dim, cond_dim, rank=0, conv=False, mlp_ratio=4.0, layernorm=False, modulation=True):
        super().__init__()
        self.n, self.dim = n_tokens, dim
        self.norm = make_norm(dim, layernorm)
        self.mlp = SwiGLUFFN(dim, int(dim * mlp_ratio))
        if modulation:
            out = n_tokens * 3 * dim
            proj = [nn.Linear(cond_dim, rank, bias=False), nn.Linear(rank, out)] if rank else [nn.Linear(cond_dim, out)]
            self.modulation = nn.Sequential(nn.SiLU(), *proj)
        else:
            self.modulation = None
        self.conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1) if conv else None

    def forward(self, x, s, decoder):
        if self.modulation is None:
            h, gate = self.norm(x), 1.0
        else:
            B, L = x.shape[:2]
            shift, scale, gate = self.modulation(s).to(x.dtype).view(B, L, self.n, 3, self.dim).unbind(3)
            h = self.norm(x) * (1 + scale) + shift
        if self.conv is not None:
            h = decoder.from_grid(self.conv(decoder.to_grid(h)))
        return x + gate * self.mlp(h)


class SkipPixelDecoder(nn.Module):
    """
    skip_decoder='pixel' / 'subpatch': the with-skip branch's decoder, replacing its linear final layer. Tokens are units
    of unit x unit pixels (unit 1: one per pixel; unit 4: one per 4x4 pixel block, 16 per 16px patch). It follows the
    linear skip decoder (skip_final_layer) and adds PixelDiT's per-token modulation on top:
        tokens = readout(norm(h))  +  gate(c) * embed(noisy pixels)      readout: a linear decode of each patch's
                                                                          trunk token into its decoder tokens
        tokens = [norm -> per-token shift / scale -> MLP -> per-token gate -> residual] x blocks
        prediction = out(norm(tokens))
    The trunk's content arrives directly through the readout (with only modulation, the decoder first learns a local
    denoiser of each unit's noisy pixels and the content path is slow to form). The noisy pixels come in behind a
    zero-initialized gate from c (time + class), as the skip pathway's. Each block's per-token modulation comes from the
    conditioning token of the unit's patch: the detached trunk output + the timestep embedding, or with attnres an
    AttnRes mix of the detached trunk sources with a learned query per block. With blocks=0 it is the linear skip
    decoder at unit granularity. With skip_stop_grad its loss never reaches the trunk.
    """
    def __init__(self, input_size, patch_size, in_chans, unit, dim, blocks, cond_dim, rank=0, conv=False, attnres=False,
                 layernorm=False, modulation=True):
        super().__init__()
        assert modulation or not attnres, 'skip_decoder_attnres drives the per-token modulation: it needs skip_decoder_modulation'
        self.modulation = modulation
        assert patch_size % unit == 0, f'patch size {patch_size} must be a multiple of the decoder unit {unit}'
        self.p, self.u, self.g = patch_size, unit, input_size // patch_size
        self.s = patch_size // unit # tokens per patch side
        raw = in_chans * unit * unit
        self.embed = nn.Linear(raw, dim)
        self.readout_norm = make_norm(cond_dim, layernorm)
        self.readout = nn.Linear(cond_dim, self.s * self.s * dim) # trunk token -> its decoder tokens' starting state
        self.input_gate = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, dim)) # on the embedded noisy pixels, from c
        self.blocks = nn.ModuleList([SkipDecoderBlock(self.s * self.s, dim, cond_dim, rank, conv, layernorm=layernorm, modulation=modulation)
                                     for _ in range(blocks)])
        self.norm = make_norm(dim, layernorm)
        self.out = nn.Linear(dim, raw)
        if attnres: # one depth-mixing query (and key norm) per block, zero-initialized: uniform over the sources at first
            self.queries = nn.ParameterList([nn.Parameter(torch.zeros(cond_dim)) for _ in range(blocks)])
            self.key_norms = nn.ModuleList([make_norm(cond_dim, layernorm) for _ in range(blocks)])

    def tokens(self, img):
        # [B, C, H, W] -> [B, L, s*s, C*u*u]: patches row-major, tokens row-major within a patch, (C, u, u) within a token
        B, C, H, W = img.shape
        g, s, u = self.g, self.s, self.u
        x = img.reshape(B, C, g, s, u, g, s, u).permute(0, 2, 5, 3, 6, 1, 4, 7)
        return x.reshape(B, g * g, s * s, C * u * u)

    def image(self, x):
        # inverse of tokens
        B, C = x.shape[0], x.shape[-1] // (self.u * self.u)
        g, s, u = self.g, self.s, self.u
        x = x.reshape(B, g, g, s, s, C, u, u).permute(0, 5, 1, 3, 6, 2, 4, 7)
        return x.reshape(B, C, g * s * u, g * s * u)

    def to_grid(self, h):
        # [B, L, s*s, d] -> [B, d, g*s, g*s] (the image-shaped grid of tokens, for the conv)
        B, d = h.shape[0], h.shape[-1]
        g, s = self.g, self.s
        return h.reshape(B, g, g, s, s, d).permute(0, 5, 1, 3, 2, 4).reshape(B, d, g * s, g * s)

    def from_grid(self, h):
        B, d = h.shape[:2]
        g, s = self.g, self.s
        return h.reshape(B, d, g, s, g, s).permute(0, 2, 4, 3, 5, 1).reshape(B, g * g, s * s, d)

    def initial_tokens(self, img, h, c):
        # (readout of the trunk tokens, gated embedded noisy pixels), each [B, L, s*s, dim]
        B, L = h.shape[:2]
        readout = self.readout(self.readout_norm(h)).view(B, L, self.s * self.s, -1)
        gated = self.input_gate(c)[:, None, None, :] * self.embed(self.tokens(img))
        return readout, gated

    def forward(self, img, h, c, conds):
        # img: the raw noisy image [B, C, H, W]; h: the trunk's output tokens [B, L, cond_dim]; c: the conditioning
        # vector [B, cond_dim]; conds: one per-token conditioning tensor [B, L, cond_dim] per block
        readout, gated = self.initial_tokens(img, h, c)
        x = readout + gated.to(readout.dtype)
        for block, s in zip(self.blocks, conds):
            x = block(x, s, self)
        return self.image(self.out(self.norm(x)))


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256, t_scale=1.0):
        super().__init__()
        self.t_scale = t_scale # t is multiplied by this before the sinusoids (DiT feeds integer steps 0..999; JiT / SiT feed t in [0, 1])
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t * self.t_scale if self.t_scale != 1.0 else t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings


def scaled_dot_product_attention(query, key, value, dropout_p=0.0) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1))
    attn_bias = torch.zeros(query.size(0), 1, L, S, dtype=query.dtype, device=query.device)

    with torch.cuda.amp.autocast(enabled=False):
        attn_weight = query.float() @ key.float().transpose(-2, -1) * scale_factor
    attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_norm=True, attn_drop=0., proj_drop=0., layernorm=False, gate='none'):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # gate (attn_gate): Y = SDPA(...) * 2 sigmoid(x W_g + b), per head ('head') or per channel ('elem'), from each token's own
        # attention input (Qiu et al. 2025, gated attention): a head can switch off per token, so it needn't park attention
        # on a sink. W_g and b start at zero, so the gate starts at exactly 1 (the model starts as without it)
        assert gate in ('none', 'head', 'elem'), f"attn_gate must be none, head or elem, got {gate}"
        self.gate_mode = gate
        if gate != 'none':
            self.gate = nn.Linear(dim, num_heads if gate == 'head' else dim, bias=True)

        self.q_norm = make_norm(head_dim, layernorm) if qk_norm else nn.Identity()
        self.k_norm = make_norm(head_dim, layernorm) if qk_norm else nn.Identity()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.impl = 'sdpa' # implementation only (no parameters): 'sdpa' (fused, default) or 'jit', set by JiT.set_attn_impl
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def prefix_kv(self, prefix):
        # kv_prefix: keys / values of the prefix tokens [B, P, C] (already normed and modulated): this layer's own key and
        # value projections and key norm, no rotation (like JiT's in-context tokens), no queries
        B, P, C = prefix.shape
        kv = F.linear(prefix, self.qkv.weight[C:], self.qkv.bias[C:] if self.qkv.bias is not None else None)
        k, v = kv.reshape(B, P, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        return self.k_norm(k), v

    def gate_values(self, x):
        # [B, H, N, 1] (head) or [B, H, N, head_dim] (elem) multipliers for SDPA's output, 1 at init
        B, N, C = x.shape
        g = 2 * torch.sigmoid(self.gate(x))
        if self.gate_mode == 'head':
            return g.transpose(1, 2).unsqueeze(-1)
        return g.reshape(B, N, self.num_heads, C // self.num_heads).transpose(1, 2)

    def forward(self, x, rope, prefix=None):
        B, N, C = x.shape
        x_in = x # the gate reads each token's attention input
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = rope(q)
        k = rope(k)
        if prefix is not None: # kv_prefix: extra keys / values only
            kp, vp = self.prefix_kv(prefix)
            k, v = torch.cat([kp, k], dim=2), torch.cat([vp, v], dim=2)

        if self.impl == 'sdpa': # PyTorch's fused kernel (flash / memory-efficient): never stores the N x N weights
            x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        else: # JiT's own: the full attention matrix in float32 (memory grows with N^2, saved for backward)
            x = scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        if self.gate_mode != 'none':
            x = x * self.gate_values(x_in).to(x.dtype)

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        drop=0.0,
        bias=True
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))


class FinalLayer(nn.Module):
    """
    The final layer of JiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels, adaln_single=False, layernorm=False):
        super().__init__()
        self.norm_final = make_norm(hidden_size, layernorm)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaln_single = adaln_single
        if adaln_single:
            # PixArt-alpha's final layer: a learned table plus the conditioning itself, no projection
            self.scale_shift_table = nn.Parameter(torch.randn(2, hidden_size) / hidden_size ** 0.5)
        else:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 2 * hidden_size, bias=True)
            )

    def modulation(self, c):
        if self.adaln_single:
            return (self.scale_shift_table[None] + F.silu(c)[:, None]).unbind(1)
        return self.adaLN_modulation(c).chunk(2, dim=1)

    @torch.compile
    def forward(self, x, c):
        shift, scale = (m.to(x.dtype) for m in self.modulation(c)) # adaln_single's fp32 table would promote x otherwise
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class TailBlock(nn.Module):
    """
    One block of the Perceiver tail: the queries cross-attend to the trunk's tokens (no query-query attention), then a
    SwiGLU MLP (mlp_ratio 0: none, attention only); adaLN-Zero from the conditioning (shift / scale / gate per branch, zero at init). Keys and values are
    projected from the trunk tokens (normalized once by the tail), queries live at the tail's own width.
    """
    def __init__(self, dim, kv_dim, num_heads, cond_dim, mlp_ratio=4.0, layernorm=False, head_dim=0):
        # head_dim: per-head width (0 = dim / num_heads); the attention's inner width num_heads x head_dim can exceed dim,
        # so heads can be added without widening the queries (keys / values come from the 64 trunk tokens: cheap)
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = head_dim or dim // num_heads
        inner = num_heads * head_dim
        self.norm1 = make_norm(dim, layernorm)
        self.q = nn.Linear(dim, inner, bias=True)
        self.kv = nn.Linear(kv_dim, 2 * inner, bias=True)
        self.q_norm, self.k_norm = make_norm(head_dim, layernorm), make_norm(head_dim, layernorm)
        self.proj = nn.Linear(inner, dim)
        self.has_mlp = mlp_ratio > 0
        if self.has_mlp:
            self.norm2 = make_norm(dim, layernorm)
            self.mlp = SwiGLUFFN(dim, int(dim * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, (6 if self.has_mlp else 3) * dim, bias=True))

    def modulation(self, c):
        # the six adaLN vectors [B, dim] (computed once per forward, shared by every query chunk)
        return self.adaLN_modulation(c).chunk(6 if self.has_mlp else 3, dim=1)

    def keys(self, kv, rope_k):
        # keys and values from the (normalized) trunk tokens, [B, H, K, head_dim] each: once per forward, shared by every chunk
        B, K, _ = kv.shape
        H, hd = self.num_heads, self.head_dim
        k, v = self.kv(kv).reshape(B, K, 2, H, hd).permute(2, 0, 3, 1, 4)
        return rope_k(self.k_norm(k)), v

    def forward(self, x, k, v, mod, cos, sin, stats=None, masks=None):
        # x: queries [B, Q, dim] (all of them or one chunk); cos / sin: the queries' RoPE rows; masks: their [Q, K] rows
        B, Q, D = x.shape
        H, hd = self.num_heads, self.head_dim
        mod = [m.to(x.dtype) for m in mod]
        shift1, scale1, gate1 = mod[:3]
        q = self.q_norm(self.q(modulate(self.norm1(x), shift1, scale1)).reshape(B, Q, H, hd).transpose(1, 2))
        q = q * cos + rotate_half(q) * sin
        if stats is not None: # diagnostics (eager): attention mass on the query's own token and its 3x3 token neighbourhood
            w = torch.softmax(q.float() @ k.float().transpose(-1, -2) * hd ** -0.5, dim=-1) # [B, H, Q, K]
            own, near = masks
            stats.append(((w * own).sum(-1).mean().item(), (w * near).sum(-1).mean().item()))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, Q, H * hd)
        x = x + gate1.unsqueeze(1) * self.proj(a)
        if self.has_mlp:
            shift2, scale2, gate2 = mod[3:]
            x = x + gate2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift2, scale2))
        return x


class PerceiverTail(nn.Module):
    """
    tail_blocks > 0: a Perceiver-IO-style decoder added to JiT's prediction as a residual, giving every output pixel the
    whole image's tokens instead of only its own patch's (the final layer decodes each patch linearly from one token).
    Queries tile the image in query_patch^2 sub-patches (input_size / query_patch per side); each starts from an embedding of
    the linear prediction's sub-patch plus a fixed sin-cos position, cross-attends to the trunk's output tokens in TailBlocks
    (2D RoPE on queries and keys at their image positions, in token units), and its last layer (zero-initialized) writes a
    query_patch^2 correction: x_pred = x_lin + tail. At init the model is exactly JiT. The tail reads only the trunk (and the
    prediction made from it), never the noisy input; it is trained end to end with everything else.
    """
    def __init__(self, input_size, patch_size, query_patch, dim, num_blocks, num_heads, hidden_size, out_channels,
                 mlp_ratio=4.0, layernorm=False, keys='shared', prefix=0, head_dim=0, query_pos='sincos'):
        # query_pos: each query's position token, added to its x_lin embedding: 'sincos' (fixed table), 'learned' (an
        # independent trainable token per query, normal(0.02) init) or 'learned_sincos' (trainable, initialized from sin-cos)
        # mlp_ratio: the tail blocks' SwiGLU width (x dim); 0 = attention only (most of the tail's FLOPs are its MLP).
        # keys: 'shared' (every block reads the tokens the final layer reads: with full AttnRes, the final layer's depth mix)
        # or 'own' (full AttnRes only: each block builds its keys / values from its own depth mix of the trunk, a zero-
        # initialized query (uniform over depths at init) + key norm, so it needn't share the final layer's choice of depths).
        # prefix: in-context tokens at the front of the trunk's sources (dropped from the keys)
        super().__init__()
        assert patch_size % query_patch == 0, f'tail_query_patch ({query_patch}) must divide patch_size ({patch_size})'
        hd = head_dim or dim // num_heads
        assert (head_dim or dim % num_heads == 0) and hd % 4 == 0, f'tail_dim {dim}, tail_heads {num_heads}, tail_head_dim {head_dim}: head dim must be a multiple of 4 (2D RoPE)'
        self.qp, self.out_channels = query_patch, out_channels
        nq, nk = input_size // query_patch, input_size // patch_size
        q_coords = token_coords(nq, query_patch, patch_size) # in token units, centred on their pixels
        assert query_pos in ('sincos', 'learned', 'learned_sincos'), f"tail_query_pos must be sincos, learned or learned_sincos, got {query_pos}"
        self.query_pos = query_pos
        table = torch.from_numpy(sincos_at(dim, q_coords)).float().unsqueeze(0) # [1, Q, dim]
        if query_pos == 'sincos':
            self.register_buffer('pos', table, persistent=False)
        else: # one token per query position, not shared (initialized in zero_init, after JiT's weight init)
            self.pos = nn.Parameter(table.clone())
        self.rope_q = RopeAt(hd // 2, q_coords)
        self.rope_k = RopeAt(hd // 2, np.arange(nk, dtype=np.float64))
        self.embed = nn.Linear(query_patch * query_patch * out_channels, dim, bias=True)
        self.kv_norm = make_norm(hidden_size, layernorm)
        assert keys in ('shared', 'own'), f"tail_keys must be shared or own, got {keys}"
        self.keys_mode, self.prefix = keys, prefix
        if keys == 'own':
            self.key_queries = nn.ParameterList([nn.Parameter(torch.zeros(hidden_size)) for _ in range(num_blocks)])
            self.key_mix_norms = nn.ModuleList([make_norm(hidden_size, layernorm) for _ in range(num_blocks)])
        self.mix_record = None # diagnostics: a list -> each block's depth-mix weights (keys 'own')
        self.mix_base = None # (keys 'own') index of the first tail key mix among the AttnRes queries, set by JiT: 2 * depth + 1
        self.blocks = nn.ModuleList([TailBlock(dim, hidden_size, num_heads, hidden_size, mlp_ratio, layernorm, head_dim) for _ in range(num_blocks)])
        self.norm_final = make_norm(dim, layernorm)
        self.final_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * dim, bias=True))
        self.out = nn.Linear(dim, query_patch * query_patch * out_channels, bias=True)
        # diagnostics: each query's own token and its 3x3 token neighbourhood among the keys ([Q, K] masks); record = a list
        # turns on per-block attention statistics in eager forwards (TailBlock.forward)
        qi = torch.arange(nq) * query_patch // patch_size # token row / column of each query row / column
        qr, qc = qi[:, None].expand(nq, nq).reshape(-1), qi[None, :].expand(nq, nq).reshape(-1)
        kr, kc = torch.arange(nk)[:, None].expand(nk, nk).reshape(-1), torch.arange(nk)[None, :].expand(nk, nk).reshape(-1)
        dr, dc = (qr[:, None] - kr[None]).abs(), (qc[:, None] - kc[None]).abs()
        self.register_buffer('own_mask', ((dr == 0) & (dc == 0)).float(), persistent=False)
        self.register_buffer('near_mask', ((dr <= 1) & (dc <= 1)).float(), persistent=False)
        self.record = None
        self.checkpoint = False # implementation only: run the queries in chunks, each recomputed in the backward (see forward)
        self.chunks = 8

    def zero_init(self):
        # adaLN-Zero gates and a zero output layer: the tail adds exactly 0 at init. Learned query positions get their
        # init here too (JiT's initialize_weights only touches Linear layers)
        if self.query_pos == 'learned':
            nn.init.normal_(self.pos, std=0.02)
        for b in self.blocks:
            nn.init.constant_(b.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(b.adaLN_modulation[-1].bias, 0)
        for m in (self.final_modulation[-1], self.out):
            nn.init.constant_(m.weight, 0)
            nn.init.constant_(m.bias, 0)

    def patchify(self, img):
        # [N, C, H, W] -> [N, (H / qp)^2, qp * qp * C], the inverse of JiT.unpatchify
        N, C, H, W = img.shape
        p, h = self.qp, H // self.qp
        return torch.einsum('nchpwq->nhwpqc', img.reshape(N, C, h, p, h, p)).reshape(N, h * h, p * p * C)

    def unpatchify(self, x):
        N, L, _ = x.shape
        p, h, C = self.qp, int(L ** 0.5), self.out_channels
        return torch.einsum('nhwpqc->nchpwq', x.reshape(N, h, h, p, p, C)).reshape(N, C, h * p, h * p)

    def run_chunk(self, xp, pos, cos, sin, keys, mods, final_mod, own=None, near=None):
        # one chunk of queries through every block and the output layer: xp = the linear prediction's sub-patches [B, q, qp*qp*C]
        q = self.embed(xp) + pos.to(xp.dtype)
        for b, (k, v), mod in zip(self.blocks, keys, mods):
            q = b(q, k, v, mod, cos, sin, self.record, (own, near))
        shift, scale = (m.to(q.dtype) for m in final_mod)
        return self.out(modulate(self.norm_final(q), shift, scale))

    def forward(self, tokens, x_lin, c, res=None):
        # tokens: the trunk's output tokens (what the final layer reads) [N, L, hidden]; x_lin: the final layer's image.
        # Queries never attend to each other, so given the keys / values (computed once) each query's path is independent:
        # with checkpoint, the queries run in `chunks` chunks, each recomputed in the backward, so only one chunk's
        # activations are ever alive (checkpointing whole blocks would bring a full block's back at the start of the backward,
        # on top of the trunk's). Same result either way.
        xp = self.patchify(x_lin)
        if self.keys_mode == 'own':
            assert res is not None, "tail_keys='own' needs the AttnRes state"
            mixes = [res.mix(self.mix_base + b)[:, self.prefix:] for b in range(len(self.blocks))] # (AttnResState: extra queries)
            if self.mix_record is not None:
                self.mix_record.append([res.mix_weights(q, n).cpu() for q, n in zip(self.key_queries, self.key_mix_norms)])
            keys = [b.keys(self.kv_norm(m), self.rope_k) for b, m in zip(self.blocks, mixes)]
        else:
            kv = self.kv_norm(tokens)
            keys = [b.keys(kv, self.rope_k) for b in self.blocks]
        mods = [b.modulation(c) for b in self.blocks]
        final_mod = self.final_modulation(c).chunk(2, dim=1)
        cos, sin = self.rope_q.freqs_cos, self.rope_q.freqs_sin
        if not (self.checkpoint and torch.is_grad_enabled()):
            return self.unpatchify(self.run_chunk(xp, self.pos, cos, sin, keys, mods, final_mod, self.own_mask, self.near_mask))
        Q = xp.shape[1]
        size = -(-Q // self.chunks)
        outs = [torch.utils.checkpoint.checkpoint(self.run_chunk, xp[:, i:i + size], self.pos[:, i:i + size], cos[i:i + size], sin[i:i + size],
                                                  keys, mods, final_mod, use_reentrant=False) for i in range(0, Q, size)]
        return self.unpatchify(torch.cat(outs, dim=1))


class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0, adaln_single=False, layernorm=False, attn_gate='none'):
        super().__init__()
        self.norm1 = make_norm(hidden_size, layernorm)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True,
                              attn_drop=attn_drop, proj_drop=proj_drop, layernorm=layernorm, gate=attn_gate)
        self.norm2 = make_norm(hidden_size, layernorm)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        self.adaln_single = adaln_single
        if adaln_single:
            # adaLN-single (PixArt-alpha): the 6 modulation vectors come from one projection shared by all blocks
            # (JiT.t_block), plus this block's learned table
            self.scale_shift_table = nn.Parameter(torch.randn(6, hidden_size) / hidden_size ** 0.5)
        else:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(hidden_size, 6 * hidden_size, bias=True)
            )

    def modulation(self, c):
        """
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp), each [N, hidden]. c is the conditioning
        vector [N, hidden], or with adaln_single the shared projection of it [N, 6 * hidden].
        """
        if self.adaln_single:
            # back to c's dtype (bf16 under autocast, like a Linear's output): the fp32 table would otherwise promote the
            # modulation, and with it every gated branch output / AttnRes source, to fp32
            return (self.scale_shift_table[None] + c.view(c.shape[0], 6, -1)).to(c.dtype).unbind(1)
        return self.adaLN_modulation(c).chunk(6, dim=-1)

    def forward(self, x, c, feat_rope=None, res=None, index=None, prefix=None):
        # prefix (kv_prefix): tokens [B, P, D] whose keys / values the patches can attend to, normed and modulated like x
        if res is None:
            return self.forward_residual(x, c, feat_rope, prefix)
        return self.forward_attn_res(x, c, feat_rope, res, index, prefix)

    @torch.compile
    def forward_residual(self, x,  c, feat_rope=None, prefix=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.modulation(c)
        p = modulate(self.norm1(prefix), shift_msa, scale_msa) if prefix is not None else None
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope, prefix=p)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x

    @torch.compile
    def attn_branch(self, x, c, feat_rope=None, prefix=None):
        shift_msa, scale_msa, gate_msa = self.modulation(c)[:3]
        p = modulate(self.norm1(prefix), shift_msa, scale_msa) if prefix is not None else None
        return gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope, prefix=p)

    @torch.compile
    def mlp_branch(self, x, c):
        shift_mlp, scale_mlp, gate_mlp = self.modulation(c)[3:]
        return gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))

    def forward_attn_res(self, x, c, feat_rope, res, index, prefix=None):
        """
        x: this block's attention input (already depth-mixed). Returns the next block's attention input (the final
        layer's input for the last block), so forward hooks see the representation the network actually passes on.
        """
        res.add(self.attn_branch(x, c, feat_rope, prefix))
        res.add(self.mlp_branch(res.mix(2 * index + 1), c))
        return res.mix(2 * index + 2)


class _DepthMix(torch.autograd.Function):
    """
    h = sum_i alpha_i v_i over S sources, accumulated in place (one read of each source, no stacked copy), saving only
    alpha and references to the sources, which autograd keeps anyway. alpha: [S, B, T]; sources: S tensors [B, T, D].
    """
    @staticmethod
    def forward(ctx, alpha, *sources):
        ctx.save_for_backward(alpha, *sources)
        a = alpha.unsqueeze(-1).to(sources[0].dtype)
        h = sources[0] * a[0]
        for i in range(1, len(sources)):
            h.addcmul_(sources[i], a[i])
        return h

    @staticmethod
    def backward(ctx, grad):
        alpha, *sources = ctx.saved_tensors
        grad_alpha = torch.stack([torch.linalg.vecdot(v, grad.to(v.dtype)) for v in sources]).to(alpha.dtype) # [S, B, T]
        a = alpha.unsqueeze(-1).to(grad.dtype)
        return (grad_alpha, *(grad * a[i] for i in range(len(sources))))


# compile_mode='blocks' (JiT.use_block_compile): the AttnRes mixing as a few small compiled functions instead of being unrolled
# into one whole-model graph, whose mixing terms grow with the square of the number of sublayers (a 20-30 minute compile at
# depth 18). Each is compiled once per source count that occurs (a handful), so compile time grows ~linearly with depth,
# and each keeps the fused access pattern: a chunk's k mixes read every older source once.
def _attnres_logits(v, keys, eps: float, centered: bool):
    ms = torch.linalg.vecdot(v, v).unsqueeze(-1).float() / v.shape[-1]
    dots = (v @ keys.transpose(-1, -2).to(v.dtype)).float()
    if not centered:
        return dots * torch.rsqrt(ms + eps)
    mean = v.float().mean(-1, keepdim=True)
    ksum = keys.float().sum(-1)
    ksum = ksum[:, None, :] if ksum.dim() == 2 else ksum
    return (dots - mean * ksum) * torch.rsqrt(ms - mean ** 2 + eps)

def _attnres_chunk(z, *sources):
    # z: [S, B, T, k] logits of the k sublayers of a chunk over the S sources existing at its start -> the k partial mixes
    # [k, B, T, D] (each normalized over these sources) and their logsumexp [B, T, k]
    alpha = z.softmax(0)
    dt = sources[0].dtype
    A = torch.stack([sum(alpha[i, ..., j].unsqueeze(-1).to(dt) * v for i, v in enumerate(sources)) for j in range(z.shape[-1])])
    return A, torch.logsumexp(z, 0)

def _attnres_fold(lse, A, z_new, *new):
    # merge a chunk's partial mix (logsumexp lse [B, T], mix A [B, T, D]) with its newer sources (logits z_new [n, B, T])
    w = torch.cat([lse.unsqueeze(0), z_new]).softmax(0)
    dt = A.dtype
    return w[0].unsqueeze(-1).to(dt) * A + sum(w[i + 1].unsqueeze(-1).to(dt) * v for i, v in enumerate(new))

def _attnres_mix(z, *sources):
    # plain mix: z [S, B, T] logits over S sources
    alpha = z.softmax(0)
    return sum(alpha[i].unsqueeze(-1).to(v.dtype) * v for i, v in enumerate(sources))

_ATTNRES_COMPILED = {}
def _attnres_fn(name):
    if name not in _ATTNRES_COMPILED:
        fn = {'logits': _attnres_logits, 'chunk': _attnres_chunk, 'fold': _attnres_fold, 'mix': _attnres_mix}[name]
        _ATTNRES_COMPILED[name] = torch.compile(fn)
    return _ATTNRES_COMPILED[name]


class AttnResState:
    """
    Attention Residuals (Kimi Team 2026, arXiv 2603.15031): instead of the fixed sum h_l = h_1 + sum_i f_i(h_i), the
    input of every sublayer l (each attention and each MLP counts as one) is a softmax mix over depth,
        h_l = sum_i alpha_{i->l} v_i,  alpha_{i->l} = softmax_i(w_l . RMSNorm(v_i)),
    with one learned pseudo-query w_l per sublayer, initialized to zero (uniform mixing at the start of training).
    Sources v_i: the patch embedding, then
        full    every sublayer output
        block   (Block AttnRes) the sum of the sublayer outputs of each completed block of block_size JiT blocks, plus
                the running partial sum of the current block
    The final layer reads a mix with its own query. In JiT the sublayer outputs are the adaLN-gated branch outputs.
    In-context class tokens: when they are prepended, the embedding source gets the class tokens at those positions
    and earlier sources get zeros (those positions had no earlier outputs), matching what the plain residual stream holds.

    Efficiency: w_l . RMSNorm(v) = (v . (g_l * w_l)) / rms(v). The queries are parameters, so when a source is created its
    logits for every sublayer are one matmul against all the (g_l * w_l) at once, and a mix only gathers them (as the
    paper's two-phase computation does). The weighted sum is accumulated in place in eager mode (_DepthMix) and left to
    the compiler's fusion under whole-model compile. Nothing [S, B, T, D]-sized is saved for backward.

    Chunked mixing (full only, net.attn_res_chunk = k > 1): the mixes are memory-bound (sublayer l reads all l sources, so
    a forward reads ~(2 depth)^2 / 2 activation tensors). With chunks of k consecutive sublayers, the k mixes over the
    sources that exist at the chunk's start are computed in one pass (each source read once, k unnormalized partial sums
    with their max and sum of exponentials, as in an online softmax); each sublayer then folds in only the sources created
    inside its chunk. The same result up to rounding, with ~k x less traffic on the older sources. Changes no parameters.
    """
    def __init__(self, net, emb, c=None):
        """
        c: the conditioning vector [B, D], needed with attn_res_adaln: adaLN on the queries,
        w_l(c) = w_l * (1 + scale(c)) + shift(c), from one zero-initialized projection shared by all of them (as in
        adaLN-single). On the key side the shift would cancel in the softmax over sources, so it goes on the query.
        """
        self.queries, self.norms = list(net.attn_res_queries), list(net.attn_res_norms)
        tail = getattr(net, 'tail', None)
        if tail is not None and tail.keys_mode == 'own': # the tail's key-mix queries ride along as extra columns after the
            # final layer's (index 2 * depth + 1 + b): scored in the same matmul as every source is created, mixed in the same
            # chunked pass as the final layer's mix
            self.queries += list(tail.key_queries)
            self.norms += list(tail.key_mix_norms)
        self.eps = self.norms[0].variance_epsilon
        self.centered = isinstance(self.norms[0], LayerNorm) # LayerNorm keys: scores need the mean subtracted
        self.group = 1 if net.attn_res == 'full' else 2 * net.attn_res_block_size # sublayers per source
        self.keys = self.make_keys(net, c)
        self.sources, self.logits = [], [] # completed sources and their logits for every sublayer [B, T, 2 * depth + 1]
        self.partial = None
        self.count = 0
        self.weights = None # {sublayer: mean mixing weight per source [S]} when recording (diagnostics only)
        self.chunk = getattr(net, 'attn_res_chunk', 1) if self.group == 1 else 1
        self.compiled = getattr(net, 'compile_blocks', False) # compile_mode='blocks': mixing through the small compiled helpers
        self.kernel = getattr(net, 'attn_res_kernel', False) # (outside compiled graphs) the fused Triton multi-mix, attnres_kernel.py
        self._pre = None # chunked mixing: the current chunk's partial mixes over the sources that existed at its start
        self._append(emb)

    def make_keys(self, net, c):
        gains = torch.stack([n.weight for n in self.norms]) # [2 * depth + 1 (+ tail key mixes), D]
        queries = torch.stack(self.queries)
        if net.attn_res_adaln:
            shift, scale = net.attn_res_modulation(c).unsqueeze(1).chunk(2, dim=-1) # [B, 1, D] each
            queries = queries * (1 + scale) + shift # [B, 2 * depth + 1, D]
        return gains * queries # the key norm's gain folded into the queries: [2 * depth + 1, D] or per sample [B, ., D]

    def detached(self, net, c):
        """
        Copy whose sources (and running block sum) are cut from the autograd graph, for a second branch that continues
        from the same state without sending gradient back into what produced it (skip_stop_grad). Scores are recomputed
        so later layers' queries still learn from the copy; c is the (detached) conditioning for attn_res_adaln.
        """
        new = copy.copy(self)
        new.keys = new.make_keys(net, c)
        new.sources = [s.detach() for s in self.sources]
        new.logits = [new._logits(s, new.keys) for s in new.sources]
        new.partial = self.partial.detach() if self.partial is not None else None
        new.weights = None
        new._pre = None
        return new

    def _logits(self, v, keys):
        # v: [B, T, D] -> w . RMSNorm(v) for each row of keys, fp32 [B, T, K]
        if self.compiled and not torch.compiler.is_compiling():
            return _attnres_fn('logits')(v, keys, self.eps, self.centered)
        ms = torch.linalg.vecdot(v, v).unsqueeze(-1).float() / v.shape[-1] # mean square, [B, T, 1]
        dots = (v @ keys.transpose(-1, -2).to(v.dtype)).float()
        if not self.centered:
            return dots * torch.rsqrt(ms + self.eps)
        # w . LayerNorm(v) = (v . u - mean(v) sum(u)) / std(v) + w . b, with u = g * w; w . b is the same for every source,
        # so it cancels in the softmax over sources and is left out
        mean = v.float().mean(-1, keepdim=True)
        ksum = keys.float().sum(-1)
        ksum = ksum[:, None, :] if ksum.dim() == 2 else ksum
        return (dots - mean * ksum) * torch.rsqrt(ms - mean ** 2 + self.eps)

    def _append(self, v):
        self.sources.append(v)
        self.logits.append(self._logits(v, self.keys))

    def add(self, out):
        self.partial = out if self.partial is None else self.partial + out
        self.count += 1
        if self.count == self.group:
            self._append(self.partial)
            self.partial, self.count = None, 0

    def _mix_chunked(self, l):
        # see the class docstring: one pass over the older sources per chunk of sublayers, then the chunk's own sources.
        # Each partial mix is normalized over its own sources (softmax) and carries their logsumexp, so merging is
        # h = (e^lse_old A + sum_new e^z v) / (e^lse_old + sum_new e^z), done as a softmax over [lse_old, z_new]
        pre, dt = self._pre, self.sources[0].dtype
        if pre is None or not (pre['start'] <= l < pre['start'] + len(pre['A'])):
            cols = list(range(l, min(l + self.chunk, self.logits[0].shape[-1])))
            z = torch.stack([c[..., cols] for c in self.logits]) # [S, B, T, k] fp32
            if self.kernel and not torch.compiler.is_compiling():
                from attnres_kernel import multi_mix
                A = list(multi_mix(z.softmax(0), self.sources).unbind(0)) # [k] x [B, T, D], each source read once
                lse = torch.logsumexp(z, 0)
            elif self.compiled and not torch.compiler.is_compiling():
                A, lse = _attnres_fn('chunk')(z, *self.sources)
                A = list(A.unbind(0))
            else:
                alpha = z.softmax(0)
                A = [sum(alpha[i, ..., j].unsqueeze(-1).to(dt) * v for i, v in enumerate(self.sources)) for j in range(len(cols))]
                lse = torch.logsumexp(z, 0)
            pre = self._pre = dict(start=l, n0=len(self.sources), A=A, lse=lse)
        j = l - pre['start']
        new = self.sources[pre['n0']:]
        if not new:
            return pre['A'][j]
        if (self.kernel or self.compiled) and not torch.compiler.is_compiling():
            z_new = torch.stack([self.logits[i][..., l] for i in range(pre['n0'], len(self.sources))])
            if self.kernel:
                from attnres_kernel import multi_mix
                w = torch.cat([pre['lse'][..., j].unsqueeze(0), z_new]).softmax(0) # [1 + n, B, T]
                return multi_mix(w.unsqueeze(-1), [pre['A'][j], *new])[0]
            return _attnres_fn('fold')(pre['lse'][..., j], pre['A'][j], z_new, *new)
        w = torch.stack([pre['lse'][..., j]] + [self.logits[i][..., l] for i in range(pre['n0'], len(self.sources))]).softmax(0)
        return w[0].unsqueeze(-1).to(dt) * pre['A'][j] + sum(w[i + 1].unsqueeze(-1).to(dt) * v for i, v in enumerate(new))

    def mix(self, l):
        if self.chunk > 1 and self.weights is None and self.partial is None and len(self.sources) > 1:
            return self._mix_chunked(l)
        sources, logits = self.sources, [c[..., l] for c in self.logits]
        if self.partial is not None:
            sources = sources + [self.partial]
            logits.append(self._logits(self.partial, self.keys[..., l:l + 1, :])[..., 0])
        if len(sources) == 1: # the first sublayer only sees the embedding (so its query never trains)
            if self.weights is not None:
                self.weights[l] = torch.ones(1, device=sources[0].device)
            return sources[0]
        alpha = torch.stack(logits).softmax(0)
        if self.weights is not None:
            self.weights[l] = alpha.float().mean(dim=(1, 2))
        if torch.compiler.is_compiling():
            # whole-model compile unrolls the block loop, so S is fixed here: the plain weighted sum fuses into one
            # kernel and the compiler saves only alpha and the sources for backward
            return sum(alpha[i].unsqueeze(-1).to(v.dtype) * v for i, v in enumerate(sources))
        if self.kernel and self.weights is None:
            from attnres_kernel import multi_mix
            return multi_mix(alpha.unsqueeze(-1), sources)[0]
        if self.compiled and self.weights is None:
            return _attnres_fn('mix')(torch.stack(logits), *sources)
        return _DepthMix.apply(alpha, *sources)

    def mix_query(self, query, norm):
        """
        Depth mix of the current sources (and running block sum) with a query that isn't one of the trunk's sublayers
        (the skip decoder's): softmax_i(query . norm(v_i)), the same scoring as mix(). Its scores aren't among the cached
        ones, so they're computed here (one per-token reduction per source).
        """
        sources = self.sources + ([self.partial] if self.partial is not None else [])
        if len(sources) == 1:
            return sources[0]
        keys = (norm.weight * query)[None] # [1, D]
        alpha = torch.stack([self._logits(v, keys)[..., 0] for v in sources]).softmax(0)
        if torch.compiler.is_compiling():
            return sum(alpha[i].unsqueeze(-1).to(v.dtype) * v for i, v in enumerate(sources))
        return _DepthMix.apply(alpha, *sources)

    @torch.no_grad()
    def mix_weights(self, query, norm):
        # diagnostics: mix_query's weights per source, averaged over the batch and tokens [n_sources] (source 0 = embedding)
        sources = self.sources + ([self.partial] if self.partial is not None else [])
        keys = (norm.weight * query)[None]
        return torch.stack([self._logits(v, keys)[..., 0] for v in sources]).softmax(0).float().mean((1, 2))

    def prepend(self, prefix):
        # in-context tokens: the embedding source gets them, every other source zeros at those positions
        zeros = torch.zeros_like(prefix)
        self._pre = None
        sources, self.sources, self.logits = self.sources, [], []
        for i, v in enumerate(sources):
            self._append(torch.cat([prefix if i == 0 else zeros, v], dim=1))
        if self.partial is not None:
            self.partial = torch.cat([zeros, self.partial], dim=1)


def token_coords(n, p, p_coarse):
    # positions of an n x n grid of p-pixel tokens in coarse-token units, as JiT's tables index the coarse grid (token i at i):
    # centre (j + 0.5) p pixels -> (j + 0.5) p / p_coarse - 0.5, so a fine token sits where its pixels are on the coarse grid
    return (np.arange(n, dtype=np.float64) + 0.5) * p / p_coarse - 0.5

def sincos_at(dim, coords):
    # JiT's fixed 2D sin-cos table (get_2d_sincos_pos_embed) at arbitrary 1D coordinates per axis -> [n * n, dim]
    grid = np.stack(np.meshgrid(coords, coords), axis=0).reshape([2, 1, len(coords), len(coords)])
    return get_2d_sincos_pos_embed_from_grid(dim, grid)

class RopeAt(nn.Module):
    """
    VisionRotaryEmbeddingFast (JiT's 2D RoPE, 'lang' frequencies) at arbitrary 1D coordinates per axis instead of 0..n-1:
    the same tables at integer coordinates. num_prefix: leading tokens left unrotated (cos 1, sin 0), as its num_cls_token
    does for JiT's in-context class tokens.
    """
    def __init__(self, dim, coords, theta=10000, num_prefix=0):
        super().__init__()
        freqs = 1. / (theta ** (torch.arange(0, dim, 2)[:(dim // 2)].float() / dim))
        f = torch.as_tensor(coords, dtype=torch.float32)[:, None] * freqs[None] # [n, dim / 2]
        f = f.repeat_interleave(2, dim=-1) # as repeat('... n -> ... (n r)', r=2)
        n = len(coords)
        f = torch.cat([f[:, None, :].expand(n, n, -1), f[None, :, :].expand(n, n, -1)], dim=-1) # as broadcat, rows then columns
        cos, sin = f.cos().reshape(n * n, -1), f.sin().reshape(n * n, -1)
        if num_prefix:
            cos = torch.cat([torch.ones(num_prefix, cos.shape[1]), cos])
            sin = torch.cat([torch.zeros(num_prefix, sin.shape[1]), sin])
        self.register_buffer('freqs_cos', cos, persistent=False)
        self.register_buffer('freqs_sin', sin, persistent=False)

    def forward(self, t):
        return t * self.freqs_cos + rotate_half(t) * self.freqs_sin

class TokenAllocation(nn.Module):
    """
    Which token size each training sample gets, learned from the losses (token_sizes). Per noise-level bin (logit t), running
    means of each path's per-sample training loss -- from different images: the expected gain E[L_coarse - L_fine | t] needs
    no matched pairs -- give the gain of fine tokens there, relative ((L_c - L_f) / L_c, unit-free, as the learned
    per-level weight sees the loss) or absolute. Each training step gives a fixed quota (fine_frac of the batch, so shapes
    stay static and the token budget is exact) to samples drawn without replacement in proportion to their bin's gain plus a
    floor (alloc_floor x the mean gain): proportional, not greedy, so every bin keeps training both paths and its estimates
    stay valid, and the model stays in distribution for any allocation at inference. Until the statistics cover the visited t,
    the draw is uniform (see ready). The statistics are buffers: saved with the model, and they decide inference.
    Inference (fine_mask): fine tokens where t ranks in the top infer_frac of a uniform t grid by gain (an exact share of a
    uniform sampler's calls; default fine_frac): a compute knob. fine_windows (a list of (lo, hi) t ranges) overrides the
    ranking, for evaluating fixed allocations; calls counts [coarse, fine] samples routed outside training.
    """
    def __init__(self, fine_frac, floor, gain='rel', bins=32, logit_range=6.0, decay=0.995, min_count=8):
        super().__init__()
        assert gain in ('rel', 'abs'), f"alloc_gain must be 'rel' or 'abs', got {gain}"
        assert 0 < fine_frac < 1, f'fine_frac must be in (0, 1), got {fine_frac}'
        self.fine_frac, self.floor, self.gain_kind = fine_frac, floor, gain
        self.bins, self.logit_range, self.decay, self.min_count = bins, logit_range, decay, min_count
        self.infer_frac = fine_frac
        self.fine_windows = None
        self.calls = [0, 0]
        # inference mode: 'rank' (fine on the top infer_frac of a uniform t grid by gain) or 'train' (each call fine with the
        # probability a training sample at its t gets fine tokens: in distribution, the budget whatever that implies)
        self.infer_mode = 'rank'
        self.t_dist = (-0.8, 0.8) # the training t sampler's logit-normal (P_mean, P_std), set from the denoiser
        self.gen = torch.Generator().manual_seed(0) # the 'train' mode's coins, apart from the sampling noise
        self.register_buffer('ema', torch.zeros(2, bins)) # running mean per-sample loss: [coarse, fine] x bins (= wsum / wcount)
        self.register_buffer('count', torch.zeros(2, bins)) # samples seen per path and bin, cumulative (coverage)
        # decayed sums: every bin of a path decays on every update of that path, so a rarely visited bin's mean is of recent
        # samples (a per-bin moving average that only moved when the bin got samples kept early training's losses in the
        # sparse tails of the t sampler: gains of -26 and -212 at t ~ 0.84 / 0.89, fine_frac 0.11 at 5 epochs)
        self.register_buffer('wsum', torch.zeros(2, bins))
        self.register_buffer('wcount', torch.zeros(2, bins))

    def bin(self, t):
        lt = torch.logit(t.float().flatten().clamp(1e-6, 1 - 1e-6)).clamp(-self.logit_range, self.logit_range - 1e-6)
        return ((lt + self.logit_range) / (2 * self.logit_range) * self.bins).long()

    def valid(self):
        return (self.wcount >= self.min_count).all(0) # [bins] both paths have enough recent samples

    def ready(self):
        # statistics cover the noise levels training visits: >= 99% of the samples fell in bins where both paths have
        # enough (the sampler's far tails may never fill, and borrow a neighbour's gain)
        v, tot = self.valid(), self.count.sum(0)
        return bool(v.any() and tot[v].sum() >= 0.99 * tot.sum())

    def gain(self):
        # [bins] gain of fine tokens per bin (0 where fine isn't better); bins without statistics take the nearest valid bin's
        d = self.ema[0] - self.ema[1]
        if self.gain_kind == 'rel':
            d = d / self.ema[0].clamp_min(1e-12)
        d = d.clamp_min(0)
        v = self.valid()
        if v.any() and not v.all():
            idx = torch.arange(self.bins, device=d.device)
            vi = idx[v]
            d = d[vi[(idx[:, None] - vi[None, :]).abs().argmin(1)]]
        return d

    @torch.no_grad()
    def weights(self, t):
        # per-sample sampling weights for the fine quota
        if not self.ready():
            return torch.ones(t.numel(), device=t.device)
        g = self.gain()
        return g[self.bin(t)] + self.floor * g.mean().clamp_min(1e-12)

    @torch.no_grad()
    def update(self, t, loss, path):
        # running means of the per-sample loss for one path (0 coarse, 1 fine) at noise levels t
        b = self.bin(t)
        n = torch.zeros(self.bins, device=t.device).scatter_add_(0, b, torch.ones_like(loss, dtype=torch.float32))
        m = torch.zeros(self.bins, device=t.device).scatter_add_(0, b, loss.float()) / n.clamp_min(1)
        self.wsum[path] = self.decay * self.wsum[path] + m * n
        self.wcount[path] = self.decay * self.wcount[path] + n
        self.ema[path] = torch.where(self.wcount[path] > 0, self.wsum[path] / self.wcount[path].clamp_min(1e-12), self.ema[path])
        self.count[path] += n

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints from before the decayed sums: start them from the old means, weighted as at most ~one window of samples
        if prefix + 'ema' in state_dict and prefix + 'wsum' not in state_dict:
            w = state_dict[prefix + 'count'].clamp(max=self.min_count / (1 - self.decay))
            state_dict[prefix + 'wcount'] = w
            state_dict[prefix + 'wsum'] = state_dict[prefix + 'ema'] * w
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @torch.no_grad()
    def train_share(self, t):
        # P(fine | t) in training: the fixed quota k = fine_frac B drawn without replacement in proportion to the weights. With the
        # Poisson approximation of that draw, a sample of weight w is in it with probability 1 - exp(-c w), c set so the expected
        # share over the training t sampler is fine_frac (checked against a Monte Carlo of the draw in tests)
        n = 2001
        lt = torch.linspace(-self.logit_range, self.logit_range, n, device=self.ema.device)
        pm, ps = self.t_dist
        dens = torch.exp(-0.5 * ((lt - pm) / ps) ** 2); dens = dens / dens.sum() # logit-normal, on its logit grid
        w = self.weights(torch.sigmoid(lt))
        lo, hi = 0.0, 1e6 / float(w.mean().clamp_min(1e-12))
        for _ in range(60): # bisection on c
            c = (lo + hi) / 2
            lo, hi = (c, hi) if float((dens * (1 - torch.exp(-c * w))).sum()) < self.fine_frac else (lo, c)
        return 1 - torch.exp(-c * self.weights(t.flatten().float()))

    def reset_rng(self, seed=0):
        self.gen.manual_seed(seed)

    @torch.compiler.disable
    def fine_mask(self, t):
        # inference: which samples get fine tokens, from their t ([B] bool)
        t = t.flatten().float()
        if self.infer_mode == 'train' and self.fine_windows is None and self.ready():
            # one coin per distinct t (a sampling call: every sample shares it), with the training probability at that t
            p = self.train_share(t).cpu()
            u = torch.rand(len(t), generator=self.gen) if bool((t != t[0]).any()) else torch.rand(1, generator=self.gen).expand(len(t))
            m = (u < p).to(t.device)
            k = int(m.sum())
            self.calls[0] += len(m) - k; self.calls[1] += k
            return m
        if self.fine_windows is not None:
            m = torch.zeros_like(t, dtype=torch.bool)
            for lo, hi in self.fine_windows:
                m |= (t >= lo) & ((t < hi) | (hi >= 1))
        elif not self.ready():
            m = torch.zeros_like(t, dtype=torch.bool)
        else:
            # rank a uniform t grid by gain, ties (equal gains, points in one bin) broken toward higher t, nearer the data: the
            # top infer_frac of the grid gets fine tokens, an exact share whatever the bins' resolution
            n = 199
            grid = torch.linspace(0.5 / n, 1 - 0.5 / n, n)
            g = self.gain().cpu()[self.bin(grid)]
            order = sorted(range(n), key=lambda i: (g[i].item(), i), reverse=True)
            on = torch.zeros(n, dtype=torch.bool)
            on[order[:round(self.infer_frac * n)]] = True
            m = on.to(t.device)[(t * n).long().clamp(0, n - 1)]
        k = int(m.sum())
        self.calls[0] += len(m) - k; self.calls[1] += k
        return m


class JiT(nn.Module):
    """
    Just image Transformer.
    """
    def __init__(
        self,
        input_size=256,
        patch_size=16,
        in_channels=3,
        hidden_size=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        attn_drop=0.0,
        proj_drop=0.0,
        num_classes=1000,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=8,
        attn_res='none',
        attn_res_block_size=0,
        adaln_single=False,
        attn_res_adaln=False,
        gated_bottleneck=False,
        skip_pathway=False,
        skip_head_blocks=0,
        skip_inject_block=0,
        dcae_stem=False,
        dcae_head=False,
        dcae_width=128,
        dcae_kernel2=1,
        patch_overlap=0,
        head_overlap=0,
        overlap_window='box',
        layernorm=False,
        skip_final_layer=False,
        skip_residual=False,
        dcae_trunk_head=False,
        gate_init='zero',
        dcae_norm='channel',
        skip_decoder='linear',
        skip_decoder_dim=0,
        skip_decoder_blocks=2,
        skip_decoder_rank=0,
        skip_decoder_conv=False,
        skip_decoder_attnres=False,
        skip_decoder_modulation=True,
        token_sizes='',
        fine_frac=0.25,
        alloc_floor=0.1,
        alloc_gain='rel',
        tail_blocks=0,
        tail_query_patch=4,
        tail_dim=256,
        tail_heads=0,
        tail_mlp_ratio=4.0,
        tail_keys='shared',
        tail_head_dim=0,
        tail_query_pos='sincos',
        attn_gate='none',
        in_context_cond=True,
        in_context_class_tokens=False,
        kv_prefix_len=0,
        kv_prefix_start=-1,
        kv_prefix_depth=False,
        kv_prefix_pool='none',
        kv_prefix_pool_mode='spatial',
        kv_prefix_pool_init=0.02,
        kv_prefix_mlp=0.0,
        kv_prefix_class_tokens=False,
        kv_prefix_t_bands=0,
        kv_prefix_band_dist=None,
        kv_prefix_exemplars='',
        kv_prefix_exemplar_k=4,
        kv_prefix_exemplar_use=0,
        t_scale=1.0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.num_classes = num_classes
        assert attn_res in ('none', 'full', 'block'), f'attn_res must be none, full or block, got {attn_res}'
        self.attn_res = attn_res
        # JiT blocks per Block AttnRes block; 0 -> about 8 blocks, the paper's default
        self.attn_res_block_size = attn_res_block_size or max(1, round(depth / 8))
        self.attn_res_chunk = 1 # implementation only (AttnResState): > 1 mixes full AttnRes in chunks of sublayers; no parameters
        self.compile_blocks = False # implementation only: see use_block_compile
        self.attn_res_kernel = False # implementation only: AttnRes mixes through attnres_kernel.multi_mix (outside compiled graphs)
        self.attn_res_fused = False # implementation only, opt-in: training uses attnres_fused (shared gradient buffer), else unchanged
        self.adaln_single = adaln_single
        assert not attn_res_adaln or attn_res != 'none', 'attn_res_adaln needs attn_res'
        self.attn_res_adaln = attn_res_adaln
        self.gated_bottleneck = gated_bottleneck
        assert skip_head_blocks == 0 or skip_pathway, 'skip_head_blocks needs skip_pathway'
        self.skip_pathway = skip_pathway
        # skip_decoder: 'linear' merges the gated skip into the trunk tokens for a linear final layer (default);
        # 'pixel' / 'subpatch' decode the raw noisy pixels with a SkipPixelDecoder conditioned on the trunk's tokens
        assert skip_decoder in ('linear', 'pixel', 'subpatch'), f'skip_decoder must be linear, pixel or subpatch, got {skip_decoder}'
        self.skip_decoder = skip_decoder
        if skip_decoder != 'linear':
            assert skip_pathway, 'skip_decoder needs skip_pathway'
            assert not skip_final_layer and not skip_residual, 'skip_decoder replaces the linear skip decoder: no skip_final_layer / skip_residual'
            assert skip_inject_block == 0 and skip_head_blocks == 0, 'skip_decoder decodes after the trunk: no skip_inject_block / skip_head_blocks'
        assert not skip_decoder_attnres or (skip_decoder != 'linear' and attn_res != 'none'), 'skip_decoder_attnres needs a skip_decoder and attn_res'
        self.skip_decoder_attnres = skip_decoder_attnres
        self.dcae_stem, self.dcae_head, self.patch_overlap = dcae_stem, dcae_head, patch_overlap
        # head_overlap: the output side of patch_overlap alone (the patch embedding stays non-overlapping): each token's
        # final layer predicts a (patch + 2 * head_overlap)^2 patch, blended with its neighbours' by overlap-add, i.e. a
        # transposed conv with kernel patch + 2 * head_overlap and stride patch instead of a per-patch projection
        assert not (patch_overlap and head_overlap), 'patch_overlap already overlaps the output; head_overlap is the output-only version'
        self.head_overlap = head_overlap
        self.out_overlap = patch_overlap or head_overlap
        # overlap_window: the weights of the overlap-add blend. 'box': every contribution weighted equally (the mean of the
        # overlapping predictions; a token's weight steps from 1 to 1/2 at the overlap edge). 'linear': each token's weight
        # ramps linearly to zero across its 2 * overlap-px overlap strips (a trapezoid; adjacent ramps sum to 1), so its
        # contribution fades in instead of switching on. Normalized by the summed weights either way (image borders)
        assert overlap_window in ('box', 'linear'), overlap_window
        self.overlap_window = overlap_window
        if self.out_overlap:
            o, k = self.out_overlap, patch_size + 2 * self.out_overlap
            u = torch.arange(k, dtype=torch.float32)
            w = torch.ones(k) if overlap_window == 'box' else ((torch.minimum(u, k - 1 - u) + 0.5) / (2 * o)).clamp(max=1.0)
            self.register_buffer('overlap_weight', (w[:, None] * w[None, :]).flatten(), persistent=False) # [k * k]
        self.layernorm = layernorm
        assert not skip_final_layer or skip_pathway, 'skip_final_layer needs skip_pathway'
        self.has_skip_final_layer = skip_final_layer
        # skip_residual: the with-skip prediction is the trunk's prediction (detached) plus a correction from the skip
        # branch's own final layer (zero at init), instead of an independent prediction; samples use both final layers
        assert not skip_residual or skip_final_layer, 'skip_residual needs skip_final_layer'
        self.skip_residual = skip_residual
        # dcae_trunk_head: the trunk-only prediction (skip_final_layer) gets its own DC-AE head; with dcae_head as well,
        # each branch has its own head and nothing in the decoder is shared
        assert not dcae_trunk_head or ((skip_final_layer or skip_decoder != 'linear') and not skip_residual), \
            'dcae_trunk_head needs skip_final_layer or a skip_decoder (not skip_residual)'
        self.dcae_trunk_head = dcae_trunk_head
        # how gated branches start as identities: 'zero' gates (JiT's adaLN-Zero) or 'pixart' (small random gates / shifts /
        # scales and a zero-initialized output weight, as adaln_single's blocks), see initialize_weights
        assert gate_init in ('zero', 'pixart'), f'gate_init must be zero or pixart, got {gate_init}'
        self.gate_init = gate_init
        assert not dcae_stem or patch_size == 16, 'dcae_stem is built for 16px patches'
        # where the skip enters: after block skip_inject_after (1-indexed); 0 -> after the last block, -k -> before the last k
        self.skip_inject_after = resolve_skip_inject(skip_inject_block, depth)
        # training only (set by train_jit.py, not part of the architecture): fraction of samples whose skip is dropped,
        # so the trunk still has to reconstruct them through the bottleneck
        self.skip_drop_prob = 0.0
        # training only (set by train_jit.py): also train a trunk-only prediction, with the skip branch's loss stopped
        # at the injection point (masking.flow_loss asks for both predictions via forward(..., return_trunk=True))
        self.skip_stop_grad = False
        assert skip_inject_block == 0 or skip_pathway, 'skip_inject_block needs skip_pathway'

        # time and class embed
        self.t_embedder = TimestepEmbedder(hidden_size, t_scale=t_scale)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)
        if adaln_single:
            # one modulation projection shared by every block (PixArt-alpha's t_block), instead of one per block
            self.t_block = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

        # linear embed
        embedder = GatedBottleneckPatchEmbed if gated_bottleneck else BottleneckPatchEmbed
        self.x_embedder = embedder(input_size, patch_size, in_channels, bottleneck_dim, hidden_size, bias=True, overlap=patch_overlap)
        if dcae_stem:
            self.input_stem = DCAEStem(in_channels, dcae_width, dcae_kernel2, hidden_size, layernorm, dcae_norm)
        if gated_bottleneck:
            # per-channel gate on the full-rank patch embedding, from the conditioning (adaLN-style, zero-initialized)
            self.bottleneck_gate = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size, bias=True))

        # use fixed sin-cos embedding
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        # in-context cls token
        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(torch.zeros(1, self.in_context_len, hidden_size), requires_grad=True)
            torch.nn.init.normal_(self.in_context_posemb, std=.02)
        # in_context_class_tokens: the in-context tokens come from a learned table of in_context_len tokens per class (+ the null
        # label for CFG), the same table as kv_prefix_class_tokens (the same parameter count at equal length and width), instead of
        # the class embedding repeated: the control that separates per-class memory from where it enters (residual stream vs K/V)
        self.in_context_class_tokens = in_context_class_tokens and self.in_context_len > 0
        if self.in_context_class_tokens:
            self.in_context_table = nn.Embedding(num_classes + 1, self.in_context_len * hidden_size)
            nn.init.normal_(self.in_context_table.weight, std=.02)
        # kv_prefix: JiT's in-context tokens frozen at their input value (class embedding + a learned per-token embedding),
        # read by every block from kv_prefix_start (default: in_context_start) as extra keys / values only, through that
        # block's own norm, adaLN modulation, key / value projections and key norm: no queries, no MLP, no residual stream, so
        # they never update. The ablation of in-context tokens that keeps the conditioning tokens and drops their evolution
        # (and nearly all their compute)
        self.attn_gate = attn_gate
        # in_context_cond=False: the in-context tokens carry no class embedding, only their learned per-token embedding, i.e.
        # register tokens (Darcet et al. 2024) entering at in_context_start: separates "more tokens / a scratchpad" from
        # "conditioning tokens" in what JiT's in-context tokens buy
        self.in_context_cond = in_context_cond
        self.kv_prefix_len = kv_prefix_len
        self.kv_prefix_start = kv_prefix_start if kv_prefix_start >= 0 else in_context_start
        if kv_prefix_len > 0:
            assert not skip_pathway and not token_sizes, 'kv_prefix: no skip pathway or token_sizes'
            assert self.kv_prefix_start < depth, f'kv_prefix_start {self.kv_prefix_start} must be < depth {depth}'
            self.kv_prefix_posemb = nn.Parameter(torch.zeros(1, kv_prefix_len, hidden_size))
            torch.nn.init.normal_(self.kv_prefix_posemb, std=.02)
        # kv_prefix_class_tokens: the prefix tokens are a learned table of kv_prefix_len tokens per class (and one set for the
        # null label, so classifier-free guidance's unconditional pass has its own), replacing class embedding + shared
        # vector. Separate from the class embedding, which still drives adaLN; the table only feeds the prefix's keys / values
        self.kv_prefix_class_tokens = kv_prefix_class_tokens and kv_prefix_len > 0
        if self.kv_prefix_class_tokens:
            assert kv_prefix_mlp == 0, 'kv_prefix_class_tokens replaces the prefix construction: no kv_prefix_mlp'
            # kv_prefix_t_bands > 1: a joint (class, noise level) memory. Each class owns t_bands independent sets of
            # kv_prefix_len tokens (each initialized randomly), placed evenly in the training distribution's CDF u = F(t):
            # u_b = b / (t_bands - 1), so the first sits at t = 0 and the last at t = 1 and every t is an interpolation of the
            # two neighbouring sets (linear in u: each segment holds the same share of training draws). The prefix changes
            # smoothly with t. kv_prefix_band_dist = (P_mean, P_std, P_std_right) of the training t distribution
            nb = max(1, kv_prefix_t_bands)
            self.kv_prefix_t_bands = nb
            if nb > 1:
                assert kv_prefix_band_dist is not None and len(kv_prefix_band_dist) == 3, 'kv_prefix_t_bands needs kv_prefix_band_dist'
                self.kv_prefix_band_dist = tuple(float(v) for v in kv_prefix_band_dist)
            self.kv_prefix_table = nn.Embedding(num_classes + 1, nb * kv_prefix_len * hidden_size)
            nn.init.normal_(self.kv_prefix_table.weight, std=.02)
        # kv_prefix_exemplars: the prefix is real data instead of learned tokens. The file (prepare_exemplars.py) holds, per
        # class, its N medoid images' full 16 x 16 DINOv2 patch grids; each exemplar is pooled to K tokens (a square:
        # kv_prefix_exemplar_k = 1, 4, 9, 16, ...), a sample reads M = kv_prefix_len / K of its class's N exemplars (a random
        # subset; with train_jit's 'exclude' policy never the sample's own image: kv_prefix_tokens' exclude), projected to the
        # model width plus a learned embedding of each token's grid cell. The null label (CFG's unconditional pass) reads
        # kv_prefix_len learned tokens. The features are a non-persistent buffer, reloaded from the file
        self.kv_prefix_exemplars = kv_prefix_exemplars if kv_prefix_len > 0 else ''
        if self.kv_prefix_exemplars:
            assert not self.kv_prefix_class_tokens and kv_prefix_mlp == 0, 'kv_prefix_exemplars replaces the prefix construction'
            K = kv_prefix_exemplar_k
            gk = int(round(K ** 0.5))
            assert gk * gk == K and kv_prefix_len % K == 0, f'kv_prefix_exemplar_k must be a square (1, 4, 9, 16, ...) dividing kv_prefix_len ({kv_prefix_len})'
            # the full 16 x 16 patch grid per exemplar (memory-mapped), pooled to gk x gk class by class
            patches = np.load(self.kv_prefix_exemplars[:-4] + '_patches.npy', mmap_mode='r') # [C, N, 256, Dx]
            if kv_prefix_exemplar_use: # the first N slots of a larger cache (greedy covering order)
                patches = patches[:, :kv_prefix_exemplar_use]
            Cn, N, G2, Dx = patches.shape
            assert Cn == num_classes, f'exemplar file has {Cn} classes, model {num_classes}'
            gs = int(round(G2 ** 0.5))
            pooled = torch.empty(Cn, N, K, Dx, dtype=torch.bfloat16)
            for c0 in range(0, Cn, 50):
                f = torch.from_numpy(np.ascontiguousarray(patches[c0:c0 + 50]).astype(np.float32)) # [c, N, G2, Dx]
                f = F.adaptive_avg_pool2d(f.reshape(-1, gs, gs, Dx).permute(0, 3, 1, 2), gk).flatten(2).transpose(1, 2)
                pooled[c0:c0 + 50] = f.reshape(-1, N, K, Dx).to(torch.bfloat16)
            self.register_buffer('kv_prefix_ex_feats', pooled, persistent=False)
            self.kv_prefix_ex_k, self.kv_prefix_ex_m, self.kv_prefix_ex_n = K, kv_prefix_len // K, N
            assert self.kv_prefix_ex_m <= N, f'reading M = {self.kv_prefix_ex_m} exemplars needs N >= M (N = {N}; N - 1 with the exclude policy)'
            self.kv_prefix_ex_proj = nn.Linear(Dx, hidden_size)
            self.kv_prefix_ex_cell = nn.Parameter(torch.randn(1, K, hidden_size) * .02)
            self.kv_prefix_ex_null = nn.Parameter(torch.randn(1, kv_prefix_len, hidden_size) * .02)
        # kv_prefix_mlp > 0: the prefix tokens are generated per class by a shared MLP instead of the sum class + vector:
        #   prefix_p = SwiGLU(RMSNorm(class + vector_p)), hidden width kv_prefix_mlp x hidden_size (the trunk's MLP form), no
        # residual: any class x token interaction, so each class can have its own set of prefix specialties, sharing
        # parameters across classes. Computed once per forward on the prefix tokens (not per block)
        self.kv_prefix_mlp = kv_prefix_mlp if kv_prefix_len > 0 else 0.0
        if self.kv_prefix_mlp > 0:
            self.kv_prefix_mlp_norm = make_norm(hidden_size, layernorm)
            self.kv_prefix_mlp_net = SwiGLUFFN(hidden_size, int(hidden_size * kv_prefix_mlp))
        # kv_prefix_depth: each reading block adds its own learned offset to the prefix tokens (so it reads its own prefix,
        # not only its own projection of a shared one); zero at init, i.e. the model starts as the plain shared prefix
        self.kv_prefix_depth = kv_prefix_depth and kv_prefix_len > 0
        if self.kv_prefix_depth:
            self.kv_prefix_depth_emb = nn.Parameter(torch.zeros(depth - self.kv_prefix_start, kv_prefix_len, hidden_size))
        # kv_prefix_pool: each prefix token also carries a pooled summary of the image's patch tokens:
        #   prefix_p(i) = class + position_p + s_i(t) * pool_p(block i's patch input)
        # 'static' pools once (at kv_prefix_start, reused by every reading block), 'layer' at every reading block from its own
        # input (the context follows the patches' evolution without a stream of its own). pool mode 'spatial': learned,
        # content-independent weights over the patches (softmax of logits, small Gaussian init: ~uniform = the global mean at
        # first); 'attn': content-dependent, learned queries dotted with the RMS-normalized patch features. s_i(t): one scalar
        # per reading block from the timestep embedding, zero-initialized, so the model starts as the plain prefix
        assert kv_prefix_pool in ('none', 'static', 'layer'), f"kv_prefix_pool must be none, static or layer, got {kv_prefix_pool}"
        assert kv_prefix_pool_mode in ('spatial', 'attn'), f"kv_prefix_pool_mode must be spatial or attn, got {kv_prefix_pool_mode}"
        self.kv_prefix_pool = kv_prefix_pool if kv_prefix_len > 0 else 'none'
        self.kv_prefix_pool_mode = kv_prefix_pool_mode
        if self.kv_prefix_pool != 'none':
            n_read = depth - self.kv_prefix_start
            n_pool = n_read if self.kv_prefix_pool == 'layer' else 1
            n_patches = (input_size // patch_size) ** 2
            # kv_prefix_pool_init: std of the pooling logits (spatial) or queries (attn: pooling logits then have std ~ this).
            # The summary's scale starts at 0, so this doesn't change the model at init: pooling can start already selective
            # (e.g. 1.0) instead of ~uniform (0.02), which a softmax over 64 patches is slow to leave
            if kv_prefix_pool_mode == 'spatial':
                self.kv_prefix_pool_logits = nn.Parameter(torch.randn(n_pool, kv_prefix_len, n_patches) * kv_prefix_pool_init)
            else:
                self.kv_prefix_pool_queries = nn.Parameter(torch.randn(n_pool, kv_prefix_len, hidden_size) * kv_prefix_pool_init)
            self.kv_prefix_pool_scale = nn.Linear(hidden_size, n_read) # zero-initialized in initialize_weights

        # rope
        half_head_dim = hidden_size // num_heads // 2
        hw_seq_len = input_size // patch_size
        self.feat_rope = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=0
        )
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=self.in_context_len
        )

        # transformer
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     attn_drop=attn_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                     proj_drop=proj_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0, adaln_single=adaln_single, layernorm=layernorm,
                     attn_gate=attn_gate)
            for i in range(depth)
        ])

        # skip pathway: full-rank input patches merged into the trunk's output (gated), then optional head blocks
        if skip_pathway and skip_decoder == 'linear':
            self.skip_embedder = SkipEmbed(patch_size, in_channels, hidden_size)
            self.skip_gate = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size, bias=True))
            self.skip_head = nn.ModuleList([JiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, adaln_single=adaln_single, layernorm=layernorm)
                                            for _ in range(skip_head_blocks)])
        elif skip_pathway: # pixel / subpatch decoder of the raw noisy pixels
            unit = 1 if skip_decoder == 'pixel' else 4
            self.skip_head = nn.ModuleList()
            self.skip_decoder_module = SkipPixelDecoder(input_size, patch_size, in_channels, unit,
                                                        skip_decoder_dim or (16 if unit == 1 else 64), skip_decoder_blocks,
                                                        hidden_size, skip_decoder_rank, skip_decoder_conv, skip_decoder_attnres, layernorm,
                                                        skip_decoder_modulation)

        # linear predict
        # with patch_overlap / head_overlap the final layer predicts overlapping (patch + 2 * overlap)^2 patches, blended by overlap-add
        self.final_layer = FinalLayer(hidden_size, patch_size + 2 * self.out_overlap, self.out_channels, adaln_single=adaln_single, layernorm=layernorm)
        # two token sizes (token_sizes='16,8'): one shared trunk, coarse tokens (patch_size) or fine tokens per forward, each
        # with its own patch embedding, sin-cos table, RoPE table and final layer (see TokenAllocation)
        self.token_sizes = tuple(int(v) for v in token_sizes.split(',')) if token_sizes else ()
        if self.token_sizes:
            assert len(self.token_sizes) == 2 and self.token_sizes[0] == patch_size and patch_size % self.token_sizes[1] == 0, \
                f"token_sizes: 'coarse,fine' with coarse = patch_size ({patch_size}) a multiple of fine, got {token_sizes}"
            assert not (gated_bottleneck or skip_pathway or dcae_stem or dcae_head or patch_overlap or head_overlap), \
                'token_sizes: no skip pathway, DC-AE, overlap or gated bottleneck'
            pf = self.fine_patch = self.token_sizes[1]
            self.x_embedder_fine = BottleneckPatchEmbed(input_size, pf, in_channels, bottleneck_dim, hidden_size, bias=True)
            self.final_layer_fine = FinalLayer(hidden_size, pf, self.out_channels, adaln_single=adaln_single, layernorm=layernorm)
            n_f = input_size // pf
            coords = token_coords(n_f, pf, patch_size) # in coarse-token units, centres aligned with the coarse grid's
            self.register_buffer('pos_embed_fine', torch.from_numpy(sincos_at(hidden_size, coords)).float().unsqueeze(0), persistent=False)
            self.feat_rope_fine = RopeAt(hidden_size // num_heads // 2, coords)
            if in_context_len > 0: # in-context class tokens on the fine path too: prepended at the same block, unrotated
                self.feat_rope_fine_incontext = RopeAt(hidden_size // num_heads // 2, coords, num_prefix=in_context_len)
            self.alloc = TokenAllocation(fine_frac, alloc_floor, alloc_gain)
        if skip_final_layer:
            # the with-skip prediction (what evaluation and sampling use) gets its own final layer; final_layer then only
            # serves the trunk-only branch of skip_stop_grad, so nothing the skip branch trains is shared with the trunk
            self.skip_final_layer = FinalLayer(hidden_size, patch_size + 2 * self.out_overlap, self.out_channels, adaln_single=adaln_single, layernorm=layernorm)
        if dcae_head:
            self.output_head = DCAEHead(self.out_channels, patch_size, dcae_width, dcae_kernel2, hidden_size, layernorm, dcae_norm)
        # Perceiver tail (tail_blocks > 0): a cross-patch residual correction on the final layer's image, see PerceiverTail
        self.tail = None
        self.tail_off = False # diagnostics only: the prediction without the tail (the final layer's image alone)
        if tail_blocks > 0:
            assert not (skip_pathway or dcae_head or dcae_trunk_head or patch_overlap or head_overlap or token_sizes), \
                'tail_blocks: no skip pathway, DC-AE head, overlap or token_sizes'
            self.tail = PerceiverTail(input_size, patch_size, tail_query_patch, tail_dim, tail_blocks, tail_heads or max(1, tail_dim // 64),
                                      hidden_size, self.out_channels, tail_mlp_ratio, layernorm, tail_keys, in_context_len, tail_head_dim,
                                      tail_query_pos)
            assert tail_keys == 'shared' or attn_res == 'full', "tail_keys='own' needs attn_res='full' (a depth mix of the trunk's sources)"
            self.tail.mix_base = 2 * depth + 1
        if dcae_trunk_head:
            self.trunk_output_head = DCAEHead(self.out_channels, patch_size, dcae_width, dcae_kernel2, hidden_size, layernorm, dcae_norm)

        # attention residuals: a zero-initialized pseudo-query and a key RMSNorm per sublayer (2 per block) and the final layer
        if self.attn_res != 'none':
            self.attn_res_queries = nn.ParameterList([nn.Parameter(torch.zeros(hidden_size)) for _ in range(2 * depth + 1)])
            self.attn_res_norms = nn.ModuleList([make_norm(hidden_size, layernorm) for _ in range(2 * depth + 1)])
            if attn_res_adaln:
                # adaLN on the depth-attention queries: one (shift, scale) projection of c shared by all of them
                self.attn_res_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w1 = self.x_embedder.proj1.weight.data
        nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
        w2 = self.x_embedder.proj2.weight.data
        nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj2.bias, 0)
        if self.gated_bottleneck: # the bypass like the patch embedding; its gate starts closed (= JiT's bottleneck)
            w = self.x_embedder.bypass.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            nn.init.constant_(self.bottleneck_gate[-1].weight, 0)
            nn.init.constant_(self.bottleneck_gate[-1].bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        if self.skip_pathway and self.skip_decoder != 'linear': # skip decoder: input gate shut, zero block gates and output
            nn.init.constant_(self.skip_decoder_module.input_gate[-1].weight, 0)
            nn.init.constant_(self.skip_decoder_module.input_gate[-1].bias, 0)
            for block in self.skip_decoder_module.blocks:
                if block.modulation is not None:
                    nn.init.constant_(block.modulation[-1].weight, 0)
                    nn.init.constant_(block.modulation[-1].bias, 0)
                else: # no gate: the block starts as an identity through its zero MLP output
                    nn.init.constant_(block.mlp.w3.weight, 0)
            nn.init.constant_(self.skip_decoder_module.out.weight, 0)
            nn.init.constant_(self.skip_decoder_module.out.bias, 0)
        if self.skip_pathway and self.skip_decoder == 'linear': # the skip embedding like the patch embedding; its gate starts closed (= no skip)
            w = self.skip_embedder.proj.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            nn.init.constant_(self.skip_gate[-1].weight, 0)
            nn.init.constant_(self.skip_gate[-1].bias, 0)
        for branch in [b for m in (getattr(self, 'input_stem', None), getattr(self, 'output_head', None), getattr(self, 'trunk_output_head', None))
                       if m is not None for b in m.children()]: # DC-AE branches start as identities
            nn.init.constant_(branch.modulation[-1].weight, 0)
            nn.init.constant_(branch.modulation[-1].bias, 0)
        if self.attn_res_adaln: # starts as plain AttnRes
            nn.init.constant_(self.attn_res_modulation[-1].weight, 0)
            nn.init.constant_(self.attn_res_modulation[-1].bias, 0)
        if self.adaln_single:
            # PixArt-alpha's init: the shared projection starts at zero, so modulation starts at the (random) per-block
            # tables; blocks start as identities through zero-initialized attention / MLP output projections instead of
            # zero gates (JiT's adaLN-Zero)
            nn.init.constant_(self.t_block[-1].weight, 0)
            nn.init.constant_(self.t_block[-1].bias, 0)
            for block in self.all_blocks():
                nn.init.constant_(block.attn.proj.weight, 0)
                nn.init.constant_(block.mlp.w3.weight, 0)
        else:
            # Zero-out adaLN modulation layers:
            for block in self.all_blocks():
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

            # Zero-out output layers:
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)
        if self.gate_init == 'pixart':
            self.init_gates_pixart()
        if self.has_skip_final_layer: # starts as an exact copy, so both predictions start identical
            self.skip_final_layer.load_state_dict(self.final_layer.state_dict())
        if self.tail is not None:
            self.tail.zero_init()
        if getattr(self, 'kv_prefix_pool', 'none') != 'none': # the pooled summary starts switched off (scale 0)
            nn.init.constant_(self.kv_prefix_pool_scale.weight, 0)
            nn.init.constant_(self.kv_prefix_pool_scale.bias, 0)
        for block in self.blocks: # attention gates start at exactly 1 (2 sigmoid(0))
            if getattr(block.attn, 'gate_mode', 'none') != 'none':
                nn.init.constant_(block.attn.gate.weight, 0)
                nn.init.constant_(block.attn.gate.bias, 0)

    def init_gates_pixart(self):
        """
        gate_init='pixart': every gated branch starts as an identity through a zero-initialized output weight instead of a
        zero gate, with its gates / shifts / scales at small random values (normal / sqrt(hidden), PixArt-alpha's table
        init). With a zero gate only the gate learns at first (the branch's own weights get no gradient); here the output
        weight learns from the start. adaln_single's blocks already start this way.
        """
        std = self.hidden_size ** -0.5
        def random_bias(linear): # a modulation projection: weight 0, bias random, so it starts at a fixed random value
            nn.init.constant_(linear.weight, 0)
            nn.init.normal_(linear.bias, std=std)
        if not self.adaln_single: # per-block adaLN: the bias plays the per-block table's role
            for block in self.all_blocks():
                random_bias(block.adaLN_modulation[-1])
                nn.init.constant_(block.attn.proj.weight, 0)
                nn.init.constant_(block.mlp.w3.weight, 0)
            random_bias(self.final_layer.adaLN_modulation[-1]) # its linear is zero-initialized in every mode
        for branch in [b for m in (getattr(self, 'input_stem', None), getattr(self, 'output_head', None), getattr(self, 'trunk_output_head', None))
                       if m is not None for b in m.children()]: # DC-AE branches
            random_bias(branch.modulation[-1])
            nn.init.constant_(branch.conv2.weight, 0)
            nn.init.constant_(branch.conv2.bias, 0)
        if self.skip_pathway and self.skip_decoder == 'linear':
            random_bias(self.skip_gate[-1])
            nn.init.constant_(self.skip_embedder.proj.weight, 0)
        if self.skip_pathway and self.skip_decoder != 'linear':
            random_bias(self.skip_decoder_module.input_gate[-1])
            nn.init.constant_(self.skip_decoder_module.embed.weight, 0)
            for block in self.skip_decoder_module.blocks:
                if block.modulation is not None:
                    random_bias(block.modulation[-1])
                nn.init.constant_(block.mlp.w3.weight, 0)
        if self.gated_bottleneck:
            random_bias(self.bottleneck_gate[-1])
            nn.init.constant_(self.x_embedder.bypass.weight, 0)

    def gated_skip(self, skip, c):
        # gate(c) * skip; in training, each sample's skip is dropped (gate zeroed) with probability skip_drop_prob, the way
        # label dropout works for CFG, so the trunk keeps reconstructing those samples through the bottleneck alone
        gate = self.skip_gate(c)
        if self.training and self.skip_drop_prob > 0:
            gate = gate * (torch.rand(gate.shape[0], 1, device=gate.device) >= self.skip_drop_prob).to(gate.dtype)
        return gate.unsqueeze(1) * skip

    def inject_skip(self, x, gated, res, i):
        """
        Mid-trunk skip injection after block i (0-indexed), returning the next block's input. Without AttnRes the gated
        skip is added to the residual stream. With AttnRes it's added into block i's output source (the running block
        sum for Block AttnRes), the AttnRes form of a residual add: later sublayers and the final layer reach it through
        that source. (A separate source would not be a no-op with the gate shut: a zero source still takes softmax weight
        and dilutes the others.) In-context class tokens, if present at this depth, get zeros.
        """
        n_prefix = x.shape[1] - gated.shape[1]
        if n_prefix:
            gated = torch.cat([gated.new_zeros(gated.shape[0], n_prefix, gated.shape[2]), gated], dim=1)
        if res is None:
            return x + gated
        if res.partial is not None:
            res.partial = res.partial + gated
        else:
            res.sources[-1] = res.sources[-1] + gated
            res.logits[-1] = res._logits(res.sources[-1], res.keys)
        return res.mix(2 * (i + 1))

    def all_blocks(self):
        # the trunk's blocks plus the skip pathway's head blocks (for initialization)
        return list(self.blocks) + (list(self.skip_head) if self.skip_pathway else [])

    def unpatchify(self, x, p):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def run_blocks(self, x, res, start, end, c_blocks, y_emb, fine=False, pool_scale=None, y=None, t=None, exemplar_exclude=None):
        # trunk blocks start..end-1 (0-indexed), with the in-context class tokens prepended at in_context_start
        kvp = self.kv_prefix_tokens(y_emb, y, t, exemplar_exclude) # [B, P, D] (kv_prefix) or None
        pool_cache = {}
        for i in range(start, end):
            if self.in_context_len > 0 and i == self.in_context_start:
                if getattr(self, 'in_context_class_tokens', False): # the class's own row of the token table (y: labels after dropout)
                    assert y is not None, 'in_context_class_tokens needs the labels'
                    in_context_tokens = self.in_context_table(y).view(len(y), self.in_context_len, -1).to(y_emb.dtype)
                else:
                    in_context_tokens = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1)
                if not self.in_context_cond: # register tokens: no class information
                    in_context_tokens = torch.zeros_like(in_context_tokens)
                in_context_tokens += self.in_context_posemb
                if res is None:
                    x = torch.cat([in_context_tokens, x], dim=1)
                else:
                    res.prepend(in_context_tokens)
                    x = res.mix(2 * i)
            prefix = self.in_context_len > 0 and i >= self.in_context_start
            if fine: # fine tokens (token_sizes): their own RoPE table (with the in-context tokens' unrotated prefix once they're in)
                rope = self.feat_rope_fine_incontext if prefix else self.feat_rope_fine
            else:
                rope = self.feat_rope_incontext if prefix else self.feat_rope
            n_ic = self.in_context_len if (self.in_context_len > 0 and i >= self.in_context_start) else 0
            x = self.blocks[i](x, c_blocks, rope, res=res, index=i, prefix=self.prefix_for_block(kvp, i, x[:, n_ic:], pool_scale, pool_cache))
        return x

    def forward(self, x, t, y, return_trunk=False, patch=None, exemplar_exclude=None):
        """
        x: (N, C, H, W)
        t: (N,)
        y: (N,)
        return_trunk (skip_pathway): also return the trunk-only prediction, i.e. the same network without the skip
        (skip_stop_grad in training). The skip branch then continues from a detached copy of the trunk's state at the
        injection point, so its loss trains only the skip pathway, the blocks after the injection point and the final
        layer, never the embeddings or the blocks before it. Returns (prediction with skip, trunk-only prediction).
        patch (token_sizes): the token size for this call; None routes each sample by its t (TokenAllocation.fine_mask), a
        mixed batch as two sub-forwards.
        """
        fine = False
        if self.token_sizes:
            if patch is None:
                m = self.alloc.fine_mask(t)
                if bool(m.all()):
                    patch = self.fine_patch
                elif not bool(m.any()):
                    patch = self.patch_size
                else:
                    return self.routed_forward(x, t, y, m)
            fine = patch == self.fine_patch
        # class and time embeddings
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb
        c_blocks = self.t_block(c) if self.adaln_single else c

        # forward JiT
        skip = self.skip_embedder(x) if self.skip_pathway and self.skip_decoder == 'linear' else None # from the noisy input
        x_input = x # the raw noisy image, for a skip_decoder
        x = self.embed(x, c, fine)

        if self.attn_res != 'none' and self.attn_res_fused and not torch.compiler.is_compiling():
            from attnres_fused import fused_supported, make_state
            res = make_state(self, x, c) if fused_supported(self, self.training) else AttnResState(self, x, c)
        else:
            res = AttnResState(self, x, c) if self.attn_res != 'none' else None
        depth = len(self.blocks)
        k = self.skip_inject_after if self.skip_pathway else depth
        pool_scale = self.kv_prefix_pool_scale(F.silu(t_emb)) if getattr(self, 'kv_prefix_pool', 'none') != 'none' else None
        x = self.run_blocks(x, res, 0, k, c_blocks, y_emb, fine, pool_scale=pool_scale, y=y, t=t, exemplar_exclude=exemplar_exclude)
        if not self.skip_pathway:
            return self.output(x[:, self.in_context_len:], c, head=self.sampled_head(), fine=fine, res=res)

        two = return_trunk or self.skip_residual # skip_residual needs the trunk's prediction at inference too
        if two: # skip branch from a detached copy of the trunk at the injection point
            xs, cs, cbs, ys = x.detach(), c.detach(), c_blocks.detach(), y_emb.detach()
            ress = res.detached(self, cs) if res is not None else None
        else:
            xs, cs, cbs, ys, ress = x, c, c_blocks, y_emb, res
        if self.skip_decoder != 'linear': # the raw noisy pixels decoded under the (detached) trunk's tokens
            output = self.decoder_output(x_input, xs[:, self.in_context_len:], t_emb.detach() if two else t_emb, ress, cs)
        else:
            gated = self.gated_skip(skip, cs)
            if k < depth: # mid-trunk: into block k's output, then the remaining blocks
                xs = self.inject_skip(xs, gated, ress, k - 1)
                xs = self.run_blocks(xs, ress, k, depth, cbs, ys)[:, self.in_context_len:]
            else: # after the trunk: added to its output directly
                xs = xs[:, self.in_context_len:] + gated
            for block in self.skip_head:
                xs = block(xs, cbs, self.feat_rope)
            # with skip_residual this is the correction (no DC-AE head: that refines the trunk's image), else the full prediction
            output = self.output(xs, cs, self.prediction_layer(), head=None if self.skip_residual else self.sampled_head())
        if not two:
            return output
        # trunk-only branch, run last so block hooks (e.g. REPA's capture) see the trunk's own activations
        x_trunk = self.run_blocks(x, res, k, depth, c_blocks, y_emb)[:, self.in_context_len:]
        trunk_output = self.output(x_trunk, c, head=self.trunk_head())
        if self.skip_residual: # detached: the with-skip loss trains only the correction, never the trunk or final_layer
            output = trunk_output.detach() + output
        return (output, trunk_output) if return_trunk else output

    @torch.compiler.disable
    def routed_forward(self, x, t, y, m):
        # a batch with samples on both token sizes (eval passes with mixed t): two sub-forwards, eager, since their sizes
        # change from batch to batch (sampling calls share one t and never get here)
        fine = self.forward(x[m], t[m], y[m], patch=self.fine_patch)
        coarse = self.forward(x[~m], t[~m], y[~m], patch=self.patch_size)
        out = fine.new_empty((x.shape[0], *fine.shape[1:])) # in the sub-forwards' dtype (bfloat16 under autocast, not x's float32)
        out[m] = fine
        out[~m] = coarse.to(fine.dtype)
        return out

    def kv_prefix_band_weights(self, t):
        # [B, bands] linear interpolation weights in u = F(t), the training t distribution's CDF (split logit-normal), between
        # the two neighbouring sets at u_b = b / (bands - 1)
        m, sl, sr = self.kv_prefix_band_dist
        nb = self.kv_prefix_t_bands
        z = torch.logit(t.float().clamp(1e-6, 1 - 1e-6)) - m
        wl = sl / (sl + sr) # mass left of the mode
        cdf = lambda v, s_: 0.5 * (1 + torch.erf(v / (s_ * math.sqrt(2))))
        u = torch.where(z <= 0, 2 * wl * cdf(z, sl), wl + 2 * (1 - wl) * (cdf(z, sr) - 0.5)).clamp(0, 1)
        pos = u * (nb - 1)
        i = pos.floor().clamp(0, nb - 2).long()
        a = pos - i
        w = torch.zeros(t.shape[0], nb, device=t.device)
        w.scatter_(1, i.unsqueeze(1), (1 - a).unsqueeze(1))
        w.scatter_add_(1, (i + 1).unsqueeze(1), a.unsqueeze(1))
        return w

    def kv_prefix_exemplar_tokens(self, y, exclude=None):
        # [B, M * K, D]: M random exemplars of each sample's class (never slot exclude[b] >= 0, the sample's own image),
        # their K pooled DINO tokens projected + grid-cell embedding; the null label reads the learned null tokens
        B = y.shape[0]
        null = y >= self.kv_prefix_ex_feats.shape[0]
        yc = torch.where(null, torch.zeros_like(y), y)
        score = torch.rand(B, self.kv_prefix_ex_n, device=y.device)
        if exclude is not None:
            ex = exclude.to(y.device).long()
            score = torch.where((ex.unsqueeze(1) == torch.arange(self.kv_prefix_ex_n, device=y.device)) & (ex.unsqueeze(1) >= 0),
                                torch.full_like(score, -1.0), score)
        pick = score.topk(self.kv_prefix_ex_m, dim=1).indices # [B, M]
        f = self.kv_prefix_ex_feats[yc.unsqueeze(1), pick] # [B, M, K, Dx]
        tok = self.kv_prefix_ex_proj(f.to(self.kv_prefix_ex_proj.weight.dtype)) + self.kv_prefix_ex_cell.unsqueeze(1) # [B, M, K, D]
        tok = tok.reshape(B, self.kv_prefix_ex_m * self.kv_prefix_ex_k, -1)
        return torch.where(null.view(B, 1, 1), self.kv_prefix_ex_null.to(tok.dtype).expand(B, -1, -1), tok)

    def kv_prefix_tokens(self, y_emb, y=None, t=None, exclude=None):
        # the prefix tokens before any per-block addition: class + learned vector, the class-conditional MLP of it, or the
        # class's own row of the token table (kv_prefix_class_tokens; y: the labels after dropout, num_classes = null)
        if self.kv_prefix_len <= 0:
            return None
        if getattr(self, 'kv_prefix_exemplars', ''):
            assert y is not None, 'kv_prefix_exemplars needs the labels'
            return self.kv_prefix_exemplar_tokens(y, exclude)
        if getattr(self, 'kv_prefix_class_tokens', False):
            assert y is not None, 'kv_prefix_class_tokens needs the labels'
            rows = self.kv_prefix_table(y)
            if getattr(self, 'kv_prefix_t_bands', 1) <= 1:
                return rows.view(y.shape[0], self.kv_prefix_len, -1)
            assert t is not None, 'kv_prefix_t_bands needs t'
            rows = rows.view(y.shape[0], self.kv_prefix_t_bands, self.kv_prefix_len, -1) # [B, bands, P, D]
            w = self.kv_prefix_band_weights(t).to(rows.dtype)
            return torch.einsum('bk,bkpd->bpd', w, rows)
        base = y_emb.unsqueeze(1) + self.kv_prefix_posemb # [B, P, D]
        if self.kv_prefix_mlp > 0:
            return self.kv_prefix_mlp_net(self.kv_prefix_mlp_norm(base))
        return base

    def prefix_for_block(self, kvp, i, h=None, pool_scale=None, pool_cache=None):
        # kv_prefix tokens block i reads ([B, P, D], or None before kv_prefix_start / without a prefix). h: block i's patch input
        # [B, N, D] and pool_scale [B, reading blocks] (kv_prefix_pool); pool_cache: a dict holding the static pool
        if kvp is None or i < self.kv_prefix_start:
            return None
        j = i - self.kv_prefix_start
        out = kvp + self.kv_prefix_depth_emb[j] if self.kv_prefix_depth else kvp
        if self.kv_prefix_pool != 'none':
            if self.kv_prefix_pool == 'static' and pool_cache is not None and 'pooled' in pool_cache:
                pooled = pool_cache['pooled']
            else:
                k = j if self.kv_prefix_pool == 'layer' else 0
                if self.kv_prefix_pool_mode == 'spatial':
                    w = self.kv_prefix_pool_logits[k].softmax(-1).to(h.dtype) # [P, N]
                    pooled = torch.einsum('pn,bnd->bpd', w, h)
                else:
                    hn = F.rms_norm(h.float(), (h.shape[-1],)).to(h.dtype)
                    logits = torch.einsum('pd,bnd->bpn', self.kv_prefix_pool_queries[k].to(h.dtype), hn) * h.shape[-1] ** -0.5
                    wts = logits.float().softmax(-1)
                    if getattr(self, '_pool_record', None) is not None: # diagnostics (eager): the image-averaged pooling weights
                        self._pool_record[k] = wts.mean(0).detach().cpu()
                    pooled = torch.einsum('bpn,bnd->bpd', wts.to(h.dtype), h)
                if pool_cache is not None and self.kv_prefix_pool == 'static':
                    pool_cache['pooled'] = pooled
            out = out + pool_scale[:, j, None, None].to(out.dtype) * pooled
        return out

    def use_block_compile(self):
        """
        compile_mode='blocks' (instead of Module.compile on the whole network): the blocks' attention / MLP branches compile
        on their own (they're @torch.compile methods: identical graphs, cached after the first block), the AttnRes mixing
        runs through small compiled helpers (see _attnres_fn), the patch embedding, final layer and tail's dense part are
        compiled separately; the glue in between runs eagerly. Same math, same parameters and checkpoints; compile time
        grows ~linearly with depth instead of with its square.
        """
        self.compile_blocks = True
        import torch._dynamo.config as dcfg
        for k in ('recompile_limit', 'cache_size_limit'): # each block's branches are a recompile of the same method (guards on
            try:                                          # the module), and the AttnRes helpers one per source count: past the
                setattr(dcfg, k, max(getattr(dcfg, k), 256))  # default limit of 8 they would silently run uncompiled
            except AttributeError:
                pass
        self.x_embedder.compile()
        if self.tail is not None:
            self.tail.run_chunk = torch.compile(self.tail.run_chunk)

    def set_attn_impl(self, impl):
        """
        Attention kernel, implementation only (no parameters, same checkpoints and run names): 'sdpa' (the default since
        2026-11-03: torch's fused flash / memory-efficient kernel, memory ~N, what lets 256-token sequences fit, e.g. two token
        sizes at batch 1024) or 'jit' (JiT's explicit attention: the N x N weights in float32, kept for backward, memory ~N^2;
        every run before that date). The same math; the scores accumulate in float32
        either way and the weights @ values product runs in bfloat16 under autocast in both.
        """
        assert impl in ('jit', 'sdpa'), f"attn_impl must be 'jit' or 'sdpa', got {impl}"
        for m in self.modules():
            if isinstance(m, Attention):
                m.impl = impl

    def embed(self, x, c, fine=False):
        # (DC-AE stem) -> patch embedding (gated bottleneck) -> + position embedding
        if fine: # fine tokens (token_sizes)
            x = self.x_embedder_fine(x)
            x += self.pos_embed_fine
            return x
        if self.dcae_stem:
            x = self.input_stem(x, c)
        x = self.x_embedder(x, self.bottleneck_gate(c)) if self.gated_bottleneck else self.x_embedder(x)
        x += self.pos_embed # in place, as JiT does: keeps the embedding's dtype (bf16 under autocast), the fp32 table would promote it
        return x

    def decoder_output(self, img, tokens, t_emb, res, c):
        """
        skip_decoder's prediction. img: the raw noisy image; tokens: the trunk's output tokens [B, L, D] (in-context
        tokens removed); res: the trunk's AttnRes state at its end (for skip_decoder_attnres); with skip_stop_grad all of
        them come from the detached copy of the trunk. Each decoder block's conditioning token is the trunk output (or
        its own AttnRes mix of the trunk's sources) plus the timestep embedding, as PixelDiT's s_cond.
        """
        dec = self.skip_decoder_module
        if self.skip_decoder_attnres:
            conds = [res.mix_query(q, n)[:, self.in_context_len:] + t_emb.unsqueeze(1) for q, n in zip(dec.queries, dec.key_norms)]
        else:
            conds = [tokens + t_emb.unsqueeze(1)] * len(dec.blocks)
        img = dec(img, tokens, c, conds)
        head = self.sampled_head()
        return head(img, c) if head is not None else img

    def prediction_layer(self):
        # the final layer of the prediction the model is evaluated / sampled with
        return self.skip_final_layer if self.has_skip_final_layer else self.final_layer

    def sampled_head(self):
        # DC-AE head of the prediction the model is sampled / evaluated with
        return self.output_head if self.dcae_head else None

    def trunk_head(self):
        # DC-AE head of the trunk-only prediction. With a separate final layer (not residual) the sampled path's head is
        # never shared: the trunk branch gets its own (dcae_trunk_head) or none, i.e. exactly vanilla JiT. Otherwise the
        # trunk's prediction is (part of) the sampled one and uses the same head.
        if (self.has_skip_final_layer or self.skip_decoder != 'linear') and not self.skip_residual:
            return self.trunk_output_head if self.dcae_trunk_head else None
        return self.sampled_head()

    def output(self, x, c, final_layer=None, head=None, fine=False, res=None):
        # final layer -> image (unpatchify, or overlap-add for patch_overlap / head_overlap) -> (DC-AE head)
        if fine: # fine tokens (token_sizes)
            return self.unpatchify(self.final_layer_fine(x, c), self.fine_patch)
        tokens = x
        x = (final_layer or self.final_layer)(x, c)
        if self.out_overlap:
            o, p = self.out_overlap, self.patch_size
            k, size = p + 2 * o, self.input_size
            w = self.overlap_weight.repeat(self.out_channels)[None, :, None] # [1, C * k * k, 1], channel-major like cols
            cols = x.transpose(1, 2).float() * w # [N, C * k * k, L], channel-major patches as F.fold expects
            img = F.fold(cols, size, kernel_size=k, stride=p, padding=o)
            count = F.fold(w.expand(1, -1, cols.shape[-1]), size, kernel_size=k, stride=p, padding=o)
            img = (img / count).to(x.dtype)
        else:
            img = self.unpatchify(x, self.patch_size)
        if head is not None:
            img = head(img, c)
        if self.tail is not None and not self.tail_off:
            img = img + self.tail(tokens, img, c, res=res)
        return img


def JiT_B_16(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=16, **kwargs)

def JiT_B_32(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=128, in_context_len=32, in_context_start=4, patch_size=32, **kwargs)

def JiT_L_16(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=16, **kwargs)

def JiT_L_32(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=128, in_context_len=32, in_context_start=8, patch_size=32, **kwargs)

def JiT_H_16(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=16, **kwargs)

def JiT_H_32(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=256, in_context_len=32, in_context_start=10, patch_size=32, **kwargs)


JiT_models = {
    'JiT-B/16': JiT_B_16,
    'JiT-B/32': JiT_B_32,
    'JiT-L/16': JiT_L_16,
    'JiT-L/32': JiT_L_32,
    'JiT-H/16': JiT_H_16,
    'JiT-H/32': JiT_H_32,
}
