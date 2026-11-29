"""Block-causal 2D transformer shared by the tokenizer and the dynamics model (Dreamer 4, section 3.4).

Tokens are laid out as (batch, time, space, dim). Space layers attend among the tokens of one time step, under a
fixed (space x space) mask that controls which token groups may read which. Time layers (every `time_every`-th
layer) attend along time for each token slot, causally and within a window of `context` steps. Pre-layer RMSNorm,
RoPE, SwiGLU, QK-norm, attention logit soft-capping, and grouped-query attention (GQA).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention
from torch.utils.checkpoint import checkpoint

# Space layers use the fused attention kernel only from this many tokens per frame. It is needed for memory with very
# large frames (576 tokens: the plain path ran out of 8 GB), but on short ones it is slower: one layer forward and
# backward, plain vs fused, 70 tokens (dynamics, GQA) 5.1 vs 19.5 ms, 192 tokens 4.0 vs 3.9, 576 tokens 5.9 vs 6.3.
FUSED_MIN_TOKENS = 256


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope(x, pos, base=10000.0):
    """Rotary position embedding. x: (..., n, head_dim), pos: (n,) integer positions."""
    half = x.shape[-1] // 2
    freqs = base ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = pos.float()[:, None] * freqs[None]  # (n, half)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attention(nn.Module):
    """Multi-head attention with GQA, QK-norm, RoPE and logit soft-capping. mask: bool, True = may attend."""

    def __init__(self, dim, heads, kv_heads, softcap):
        super().__init__()
        assert dim % heads == 0 and heads % kv_heads == 0
        self.heads, self.kv_heads, self.head_dim, self.softcap = heads, kv_heads, dim // heads, softcap
        self.q = nn.Linear(dim, dim, bias=False)
        self.kv = nn.Linear(dim, 2 * kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.head_dim), RMSNorm(self.head_dim)

    def forward(self, x, mask):
        """x: (batch, n, dim); mask: (n, n) or (batch, n, n)."""
        return self.attend(*self.project(x, torch.arange(x.shape[1], device=x.device)), mask)

    def project(self, x, pos):
        """Queries, keys, values with QK-norm and RoPE at positions pos (n,). Shapes (batch, heads, n, head_dim)."""
        b, n, _ = x.shape
        q = self.q(x).view(b, n, self.heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).view(b, n, 2, self.kv_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        return rope(self.q_norm(q), pos), rope(self.k_norm(k), pos), v

    def attend(self, q, k, v, mask=None):
        """mask None: every query may read every key."""
        b, _, n, _ = q.shape
        if mask is not None and mask.dim() == 2 and q.is_cuda and self.head_dim >= 16 and n >= FUSED_MIN_TOKENS:
            # space layers of large frames: the fused kernel (same maths; heads of at least 16 channels)
            return self.out(self.attend_fused(q, k, v, mask).transpose(1, 2).reshape(b, n, -1))
        group = self.heads // self.kv_heads
        k, v = k.repeat_interleave(group, 1), v.repeat_interleave(group, 1)
        logits = (q @ k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        logits = self.softcap * torch.tanh(logits / self.softcap)
        if mask is not None:
            logits = logits.masked_fill(~(mask if mask.dim() == 2 else mask[:, None]), float("-inf"))
        out = torch.softmax(logits.float(), -1).to(v.dtype) @ v
        return self.out(out.transpose(1, 2).reshape(b, n, -1))

    def attend_fused(self, q, k, v, mask):
        """attend() for one (n, n) mask shared by the batch, with FlexAttention: the soft-cap and the mask are applied
        to each score inside a fused kernel, so the (n x n) logits are never stored. Space layers of 3D frames have
        ~600 tokens; storing their logits for every frame and layer does not fit in 8 GB."""
        cap = self.softcap

        def score(s, b, h, i, j):
            return torch.where(mask[i, j], cap * torch.tanh(s / cap), float("-inf"))
        return flex_attention(q, k, v, score_mod=score, enable_gqa=self.heads != self.kv_heads)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, dim, heads, kv_heads, softcap, time):
        super().__init__()
        self.time = time  # True: attends along time for each token slot; False: within a time step
        self.norm1, self.norm2 = RMSNorm(dim), RMSNorm(dim)
        self.attn = Attention(dim, heads, kv_heads, softcap)
        self.mlp = SwiGLU(dim, 4 * dim * 2 // 3)

    def forward(self, x, space_mask, time_mask):
        """x: (B, T, S, D). space_mask: (S, S). time_mask: (B, T, T)."""
        B, T, S, D = x.shape
        h = self.norm1(x)
        if self.time:
            h = h.permute(0, 2, 1, 3).reshape(B * S, T, D)
            mask = time_mask.expand(B, T, T).repeat_interleave(S, 0)  # row b * S + s belongs to sequence b
            h = self.attn(h, mask).view(B, S, T, D).permute(0, 2, 1, 3)
        else:
            h = self.attn(h.reshape(B * T, S, D), space_mask).view(B, T, S, D)
        x = x + h
        return x + self.mlp(self.norm2(x))

    def step(self, x, space_mask, cache, pos):
        """One new time step x: (B, S, D) at time position pos, given the cached keys/values of earlier steps
        (for time layers: a (k, v) pair of shape (B * S, kv_heads, P, head_dim), or None). Returns the output and,
        for time layers, this step's (k, v) to append to the cache."""
        B, S, D = x.shape
        h = self.norm1(x)
        new = None
        if self.time:
            q, k, v = self.attn.project(h.reshape(B * S, 1, D), torch.tensor([pos], device=x.device))
            new = (k, v)
            if cache is not None:
                k, v = torch.cat([cache[0], k], 2), torch.cat([cache[1], v], 2)
            h = self.attn.attend(q, k, v).view(B, S, D)
        else:
            h = self.attn(h, space_mask)
        x = x + h
        return x + self.mlp(self.norm2(x)), new


def time_mask(T, context, separate=None, device=None):
    """(B, T, T) bool: step t may attend to steps t - context + 1 ... t. Rows of `separate` sequences (B,) bool
    attend only to themselves, which trains them as independent images."""
    t = torch.arange(T, device=device)
    diff = t[:, None] - t[None]
    causal = (diff >= 0) & (diff < context)
    if separate is None:
        return causal[None]
    eye = torch.eye(T, dtype=torch.bool, device=device)
    return torch.where(separate[:, None, None], eye[None], causal[None])


class Transformer(nn.Module):
    """checkpoint: recompute each block's activations in the backward pass instead of storing them (same maths,
    less memory, more compute)."""

    def __init__(self, dim, depth, heads, kv_heads, softcap, time_every, checkpoint=False):
        super().__init__()
        self.blocks = nn.ModuleList(
            Block(dim, heads, kv_heads, softcap, time=(i + 1) % time_every == 0) for i in range(depth))
        self.norm = RMSNorm(dim)
        self.checkpoint = checkpoint

    def forward(self, x, space_mask, time_mask):
        for block in self.blocks:
            if self.checkpoint and torch.is_grad_enabled():
                x = checkpoint(block, x, space_mask, time_mask, use_reentrant=False)
            else:
                x = block(x, space_mask, time_mask)
        return self.norm(x)

    def step(self, x, space_mask, cache):
        """Process one new time step x: (B, S, D) against a KVCache of earlier steps. Equal to running forward() on
        the whole sequence (with its sliding window) and taking the last step. Returns output and new cache entries."""
        new = []
        for i, block in enumerate(self.blocks):
            x, kv = block.step(x, space_mask, cache.layers.get(i), cache.pos)
            if kv is not None:
                new.append((i, kv))
        return self.norm(x), new


class KVCache:
    """Keys/values of the time layers for the last `window - 1` steps, so a new step sees exactly its training
    window. append() adds a step's entries; entries computed for a step keep the history that step had."""

    def __init__(self, window):
        self.window, self.layers, self.pos = window, {}, 0

    def append(self, new):
        for i, (k, v) in new:
            if i in self.layers:
                k, v = torch.cat([self.layers[i][0], k], 2), torch.cat([self.layers[i][1], v], 2)
            keep = k.shape[2] - (self.window - 1)  # drop steps that fell out of the window
            self.layers[i] = (k[:, :, max(keep, 0):], v[:, :, max(keep, 0):])
        self.pos += 1

