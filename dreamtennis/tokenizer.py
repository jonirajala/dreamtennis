"""Causal tokenizer (Dreamer 4, section 3.1).

Each time step holds the image's patch tokens and learned latent tokens. In the encoder the latents read all patches
while patches read only patches; the latents are projected to a small channel dimension with tanh, which is the
representation z the dynamics model works on. The decoder projects z back up, and learned readout tokens (one per
patch) read the latents to produce the patches, while the latents read only latents. Both halves are causal in time.
Training drops each image's input patches with probability p ~ U(0, mask_max) (masked autoencoding) and reconstructs
with MSE + 0.2 LPIPS, each normalized by its running RMS.
"""
import torch
import torch.nn as nn

from dreamtennis.transformer import KVCache, Transformer, time_mask


def patchify(frames, p):
    """(B, T, H, W, C) -> (B, T, (H/p)(W/p), p*p*C), patches in raster order."""
    B, T, H, W, C = frames.shape
    x = frames.view(B, T, H // p, p, W // p, p, C).permute(0, 1, 2, 4, 3, 5, 6)
    return x.reshape(B, T, (H // p) * (W // p), p * p * C)


def unpatchify(patches, p, H, W):
    B, T, _, _ = patches.shape
    x = patches.view(B, T, H // p, W // p, p, p, -1).permute(0, 1, 2, 4, 3, 5, 6)
    return x.reshape(B, T, H, W, -1)


def group_mask(sizes, reads):
    """Space mask over consecutive token groups. sizes: [n_0, n_1, ...]; reads[i]: groups that group i may attend to."""
    start = torch.cumsum(torch.tensor([0, *sizes]), 0)
    n = int(start[-1])
    mask = torch.zeros(n, n, dtype=torch.bool)
    for i, targets in enumerate(reads):
        for j in targets:
            mask[start[i]:start[i + 1], start[j]:start[j + 1]] = True
    return mask


class Tokenizer(nn.Module):
    def __init__(self, image_size, patch, dim, depth, heads, latents, latent_dim, softcap, time_every, context,
                 mask_max, channels=3, checkpoint=False, latent_scale=1.0):
        super().__init__()
        # image_size: side of a square frame, or (H, W)
        self.H, self.W = (image_size, image_size) if isinstance(image_size, int) else image_size
        self.patch, self.context, self.mask_max = patch, context, mask_max
        # The latents the dynamics model sees are tanh(...) * latent_scale, and decode() divides it out again: a fixed
        # factor that gives them about unit spread against the dynamics' unit noise (as latent diffusion does). It
        # changes no weight; it is set from the training latents once the tokenizer is trained.
        self.latent_scale = latent_scale
        self.n_patches = (self.H // patch) * (self.W // patch)
        self.latents, self.latent_dim = latents, latent_dim
        patch_dim = patch * patch * channels
        self.patch_in = nn.Linear(patch_dim, dim)
        self.mask_token = nn.Parameter(torch.randn(dim) * 0.02)
        self.latent_tokens = nn.Parameter(torch.randn(latents, dim) * 0.02)
        self.encoder = Transformer(dim, depth, heads, heads, softcap, time_every, checkpoint)
        self.to_latent = nn.Linear(dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, dim)
        self.readout_tokens = nn.Parameter(torch.randn(self.n_patches, dim) * 0.02)
        self.decoder = Transformer(dim, depth, heads, heads, softcap, time_every, checkpoint)
        self.patch_out = nn.Linear(dim, patch_dim)
        P, L = self.n_patches, latents
        # Encoder tokens: [patches, latents]. Patches read patches; latents read everything.
        self.register_buffer("enc_mask", group_mask([P, L], [[0], [0, 1]]), persistent=False)
        # Decoder tokens: [latents, readouts]. Latents read latents; readouts read everything.
        self.register_buffer("dec_mask", group_mask([L, P], [[0], [0, 1]]), persistent=False)

    def encode(self, frames, drop_p=None):
        """frames: (B, T, H, W, C) float in [0, 1]. drop_p: (B, T) patch drop probability per image, or None.
        Returns z: (B, T, latents, latent_dim) in (-latent_scale, latent_scale)."""
        B, T = frames.shape[:2]
        x = self.patch_in(patchify(frames, self.patch))
        if drop_p is not None:
            drop = torch.rand(B, T, self.n_patches, device=x.device) < drop_p[..., None]
            x = torch.where(drop[..., None], self.mask_token.to(x.dtype), x)
        x = torch.cat([x, self.latent_tokens.expand(B, T, -1, -1).to(x.dtype)], 2)
        x = self.encoder(x, self.enc_mask, time_mask(T, self.context, device=x.device))
        return torch.tanh(self.to_latent(x[:, :, self.n_patches:])) * self.latent_scale

    def start(self):
        """A cache for encode_step: the encoder's time-layer keys/values of the frames seen so far."""
        return KVCache(self.context)

    def encode_step(self, frame, cache):
        """Encode one new frame (B, H, W, C) against the cache of earlier frames and add it to the cache. Equal to
        encode() on the whole sequence so far, taking the last frame; each frame is processed once."""
        x = self.patch_in(patchify(frame[:, None], self.patch))[:, 0]
        x = torch.cat([x, self.latent_tokens.expand(frame.shape[0], -1, -1).to(x.dtype)], 1)
        x, new = self.encoder.step(x, self.enc_mask, cache)
        cache.append(new)
        return torch.tanh(self.to_latent(x[:, self.n_patches:])) * self.latent_scale

    def decode(self, z):
        """z: (B, T, latents, latent_dim) -> frames (B, T, H, W, C)."""
        B, T = z.shape[:2]
        x = torch.cat([self.from_latent(z / self.latent_scale), self.readout_tokens.expand(B, T, -1, -1).to(z.dtype)], 2)
        x = self.decoder(x, self.dec_mask, time_mask(T, self.context, device=z.device))
        patches = self.patch_out(x[:, :, self.latents:])
        return unpatchify(patches, self.patch, self.H, self.W)

    def losses(self, frames, lpips=None):
        """Masked-autoencoding reconstruction losses on frames (B, T, H, W, C) in [0, 1]."""
        B, T = frames.shape[:2]
        drop_p = torch.rand(B, T, device=frames.device) * self.mask_max
        recon = self.decode(self.encode(frames, drop_p))
        out = {"mse": (recon - frames).pow(2).mean()}
        if lpips is not None:
            to_lpips = lambda x: x.flatten(0, 1).permute(0, 3, 1, 2) * 2 - 1  # (N, C, H, W) in [-1, 1]
            out["lpips"] = lpips(to_lpips(recon), to_lpips(frames)).mean()
        return out, recon
