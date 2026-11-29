"""Loss normalization by running RMS (Dreamer 4, section 3): each named loss term is divided by a running estimate of
its root-mean-square, so terms of different scales can be summed without hand-tuned weights."""
import torch
import torch.nn as nn


class LossNorm(nn.Module):
    def __init__(self, names, decay=0.99, eps=1e-8):
        super().__init__()
        self.decay, self.eps = decay, eps
        self.register_buffer("mean_sq", torch.zeros(len(names)))
        self.register_buffer("count", torch.zeros(()))
        self.index = {n: i for i, n in enumerate(names)}

    def forward(self, losses, weights=None, stats=None):
        """losses: {name: scalar tensor}. Returns sum_i weight_i * loss_i / rms_i (rms is not differentiated).
        stats: the values the running mean is updated with, if not the losses themselves (several GPUs: the loss
        averaged over all of them, so every GPU normalizes by the same rms)."""
        total = 0.0
        for name, loss in losses.items():
            i = self.index[name]
            if self.training:
                with torch.no_grad():
                    value = (stats or losses)[name].detach()
                    self.mean_sq[i] = self.decay * self.mean_sq[i] + (1 - self.decay) * value ** 2
            # Debias the running mean like Adam, so the first steps are normalized correctly too.
            debias = 1 - self.decay ** (self.count + 1) if self.training else 1 - self.decay ** self.count
            rms = (self.mean_sq[i] / debias.clamp(min=self.eps)).sqrt()
            total = total + (weights or {}).get(name, 1.0) * loss / rms.clamp(min=self.eps)
        if self.training:
            self.count += 1
        return total
