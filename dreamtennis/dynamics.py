"""Interactive dynamics model with shortcut forcing (Dreamer 4, section 3.2), plus agent tokens (section 3.3).

Each time step t is a block of tokens: [action, noise level, z (n_z spatial tokens), registers, (agent)].
The action token holds the action that led to frame t (a learned embedding only at an episode start). The noise token
embeds the discrete signal level tau and step size d. The model predicts the clean representation z1 (x-prediction).
Agent tokens read every token of their block, but no other token may read them, so the task cannot leak into the
world model's predictions.

Shortcut forcing: every frame gets its own (tau, d) (diffusion forcing). d = 1/m with m uniform over
{1, 2, 4, ..., k_max}; tau uniform over {0, d, ..., 1 - d}. Frames with the finest step d = 1/k_max use the flow loss
||z1_hat - z1||^2; the others a bootstrap loss in v-space scaled back to x-space by (1 - tau)^2, whose target is two
half steps of the model itself (no gradient). Each frame's loss is weighted by the ramp w(tau) = 0.9 tau + 0.1.
"""
import math

import torch
import torch.nn as nn

from dreamtennis.tokenizer import group_mask
from dreamtennis.transformer import KVCache, Transformer, time_mask


class Dynamics(nn.Module):
    def __init__(self, latents, latent_dim, n_z, dim, depth, heads, kv_heads, softcap, time_every, context,
                 registers, action_scale, k_max, tasks=0, checkpoint=False):
        super().__init__()
        assert latents * latent_dim % n_z == 0 and 2 ** round(math.log2(k_max)) == k_max
        self.latents, self.latent_dim, self.n_z, self.context, self.k_max = latents, latent_dim, n_z, context, k_max
        self.z_dim = latents * latent_dim // n_z
        self.register_buffer("action_scale", torch.as_tensor(action_scale, dtype=torch.float32), persistent=False)
        self.action_in = nn.Linear(len(action_scale), dim)
        self.action_embed = nn.Parameter(torch.randn(dim) * 0.02)
        self.tau_embed = nn.Embedding(k_max, dim // 2)                       # tau = index / k_max
        self.step_embed = nn.Embedding(int(math.log2(k_max)) + 1, dim - dim // 2)  # d = 1 / 2^index
        self.z_in = nn.Linear(self.z_dim, dim)
        self.register_tokens = nn.Parameter(torch.randn(registers, dim) * 0.02)
        self.tasks = tasks
        if tasks:
            self.task_embed = nn.Embedding(tasks, dim)
        self.transformer = Transformer(dim, depth, heads, kv_heads, softcap, time_every, checkpoint)
        self.z_out = nn.Linear(dim, self.z_dim)
        sizes = [1, 1, n_z, registers] + ([1] if tasks else [])
        reads = [[0, 1, 2, 3]] * 4 + ([[0, 1, 2, 3, 4]] if tasks else [])  # nobody but the agent reads the agent
        self.register_buffer("space_mask", group_mask(sizes, reads), persistent=False)
        self.z_slot = 2  # first z token

    def forward(self, z, tau_idx, step_idx, action, has_action, task=None, separate=None):
        """z: (B, T, latents, latent_dim) noisy representations. tau_idx, step_idx: (B, T) long.
        action: (B, T, J) the action that led to each frame; has_action: (B, T) bool. task: (B,) long or None.
        separate: (B,) bool, sequences whose frames are trained as independent images.
        Returns z1_hat with z's shape, and the agent token outputs (B, T, dim) (None without tasks)."""
        x = self.tokens(z, tau_idx, step_idx, action, has_action, task)
        x = self.transformer(x, self.space_mask, time_mask(z.shape[1], self.context, separate, z.device))
        return self.readout(x, z.shape)

    def step(self, z, tau_idx, step_idx, action, has_action, task, cache):
        """One new frame against a KVCache (inference). z: (B, latents, latent_dim); tau_idx, step_idx: (B,) long;
        action: (B, J); has_action: (B,). Returns z1_hat (B, ...), agent output (B, dim) or None, and the new cache
        entries (append them to make this frame part of the context)."""
        x = self.tokens(z[:, None], tau_idx[:, None], step_idx[:, None], action[:, None], has_action[:, None], task)
        x, new = self.transformer.step(x[:, 0], self.space_mask, cache)
        z1, h = self.readout(x[:, None], z[:, None].shape)
        return z1[:, 0], (h[:, 0] if h is not None else None), new

    def tokens(self, z, tau_idx, step_idx, action, has_action, task):
        B, T = z.shape[:2]
        act = self.action_embed + has_action[..., None] * self.action_in(action / self.action_scale)
        noise = torch.cat([self.tau_embed(tau_idx), self.step_embed(step_idx)], -1)
        tokens = [act[:, :, None], noise[:, :, None], self.z_in(z.reshape(B, T, self.n_z, self.z_dim)),
                  self.register_tokens.expand(B, T, -1, -1)]
        if self.tasks:
            tokens.append(self.task_embed(task)[:, None, None].expand(B, T, 1, -1))
        return torch.cat(tokens, 2)

    def readout(self, x, shape):
        z1 = self.z_out(x[:, :, self.z_slot:self.z_slot + self.n_z]).reshape(shape)
        return z1, (x[:, :, -1] if self.tasks else None)


def sample_levels(B, T, k_max, device):
    """Per frame: d = 1/m, m uniform over {1, 2, 4, ..., k_max}; tau uniform over {0, d, ..., 1 - d}.
    Returns tau, d (floats) and their embedding indices (tau_idx = tau * k_max, step_idx = log2 m)."""
    step_idx = torch.randint(0, int(math.log2(k_max)) + 1, (B, T), device=device)
    m = 2 ** step_idx
    j = (torch.rand(B, T, device=device) * m).long()  # uniform over 0 .. m - 1
    tau_idx = j * (k_max // m)
    return tau_idx.float() / k_max, 1.0 / m.float(), tau_idx, step_idx


def expand(x, like):
    """(B, T) -> broadcastable against (B, T, ...)."""
    return x.view(*x.shape, *([1] * (like.dim() - 2)))


def shortcut_loss(model, z1, action, has_action, task=None, separate=None, parts=None):
    """Shortcut forcing loss (eq. 7 with ramp weight, eq. 8). Returns (loss, agent outputs of the student pass).
    With a dict `parts`, its two summands go there too (no gradient): "flow" (finest-step frames) and "boot"."""
    B, T = z1.shape[:2]
    k_max = model.k_max
    tau, d, tau_idx, step_idx = sample_levels(B, T, k_max, z1.device)
    z0 = torch.randn_like(z1)
    t, dd = expand(tau, z1), expand(d, z1)
    z_tau = (1 - t) * z0 + t * z1
    z1_hat, h = model(z_tau, tau_idx, step_idx, action, has_action, task, separate)

    finest = d == 1.0 / k_max
    flow = (z1_hat - z1).pow(2).flatten(2).mean(-1)
    with torch.no_grad():  # bootstrap target: two half steps; frames on the finest step only act as context here
        half_idx = torch.where(finest, step_idx, step_idx + 1)
        b1 = (model(z_tau, tau_idx, half_idx, action, has_action, task, separate)[0] - z_tau) / (1 - t)
        z_mid = torch.where(expand(finest, z1), z_tau, z_tau + b1 * dd / 2)
        tau_mid = torch.where(finest, tau, tau + d / 2)
        mid_idx = torch.where(finest, tau_idx, tau_idx + (k_max * d / 2).long())
        b2 = (model(z_mid, mid_idx, half_idx, action, has_action, task, separate)[0] - z_mid) / expand(1 - tau_mid, z1)
        v_target = (b1 + b2) / 2
    boot = ((1 - t) ** 2 * ((z1_hat - z_tau) / (1 - t) - v_target).pow(2)).flatten(2).mean(-1)
    per_frame = torch.where(finest, flow, boot) * (0.9 * tau + 0.1)
    if parts is not None:
        with torch.no_grad():
            parts["flow"] = torch.where(finest, per_frame, 0).mean()
            parts["boot"] = torch.where(finest, 0, per_frame).mean()
    return per_frame.mean(), h


class Generator:
    """Autoregressive generation with a KV cache. Every frame that becomes context is slightly corrupted once, with
    noise level ctx_noise (signal level 1 - ctx_noise), and passed through the model once; its keys/values are
    cached with the history it had, exactly as in training with a sliding window. A new frame is denoised from pure
    noise with `steps` shortcut steps of size d = 1 / steps, each a single-frame pass against the cache.

        state = gen.start()
        h = gen.observe(state, z, action, has_action, task)   # append a frame (real or generated) as context
        z = gen.imagine(state, action, has_action, task)      # generate the next frame (not yet appended)
    """

    def __init__(self, model, steps, ctx_noise):
        self.model, self.steps = model, steps
        self.ctx_idx = round((1 - ctx_noise) * model.k_max)  # signal level, nearest on the training grid
        self.tau_ctx = self.ctx_idx / model.k_max
        self.fine_idx = int(math.log2(model.k_max))  # step-size label for context frames

    def start(self):
        return KVCache(self.model.context)

    def corrupt(self, z):
        """Clean frames -> context frames at signal level tau_ctx (mostly signal, a little noise)."""
        return (1 - self.tau_ctx) * torch.randn_like(z) + self.tau_ctx * z

    def full(self, B, value, device):
        return torch.full((B,), value, device=device)

    @torch.no_grad()
    def observe(self, cache, z, action, has_action, task=None):
        """Append clean frame z (B, ...) as context; returns its agent output (B, dim) or None."""
        B, dev = z.shape[0], z.device
        _, h, new = self.model.step(self.corrupt(z), self.full(B, self.ctx_idx, dev), self.full(B, self.fine_idx, dev),
                                    action, has_action, task, cache)
        cache.append(new)
        return h

    @torch.no_grad()
    def imagine(self, cache, action, has_action, task=None, shape=None):
        """Generate the frame that `action` leads to, given the cached context. shape: (B, latents, latent_dim)."""
        B, dev = shape[0], action.device
        z = torch.randn(shape, device=dev)
        step_idx = self.full(B, int(math.log2(self.steps)), dev)
        for k in range(self.steps):
            tau = k / self.steps
            z1_hat = self.model.step(z, self.full(B, round(tau * self.model.k_max), dev), step_idx, action,
                                     has_action, task, cache)[0]
            z = z + (z1_hat - z) / (1 - tau) * (1 / self.steps)
        return z
