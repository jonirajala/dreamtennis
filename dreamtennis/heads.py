"""Output heads and their distributions.

Reward and value: symexp twohot over 255 bins spaced evenly in symlog space (Dreamer 3), as Dreamer 4 uses.
Policy: each action dimension is a categorical over evenly spaced bins in [-limit, limit]. For the Game Boy the
dimensions are the buttons and there are two bins, released (-1) and pressed (+1): the independent binary keys of
Dreamer 4's keyboard actions.
Heads predict L steps ahead (multi-token prediction, MTP) from one embedding, with one output layer per distance.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def symlog(x):
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(x):
    return torch.sign(x) * torch.expm1(x.abs())


class TwoHot:
    def __init__(self, bins=255, low=-20.0, high=20.0):
        self.bins = torch.linspace(low, high, bins)  # in symlog space

    def target(self, y):
        """(...,) values -> (..., bins) twohot weights on the two bins around symlog(y)."""
        bins = self.bins.to(y.device)
        x = symlog(y).clamp(bins[0], bins[-1])
        hi = torch.searchsorted(bins, x.contiguous(), right=True).clamp(1, len(bins) - 1)
        lo = hi - 1
        w_hi = (x - bins[lo]) / (bins[hi] - bins[lo])
        out = torch.zeros(*y.shape, len(bins), device=y.device)
        out.scatter_(-1, lo[..., None], (1 - w_hi)[..., None])
        out.scatter_add_(-1, hi[..., None], w_hi[..., None])
        return out

    def nll(self, logits, y):
        return -(self.target(y) * F.log_softmax(logits.float(), -1)).sum(-1)

    def mean(self, logits):
        return symexp((F.softmax(logits.float(), -1) * self.bins.to(logits.device)).sum(-1))


class ActionBins:
    def __init__(self, limit, bins):
        self.limit = torch.as_tensor(limit, dtype=torch.float32)  # (J,)
        self.n = bins

    def index(self, action):
        """(..., J) continuous -> (..., J) nearest bin index."""
        m = self.limit.to(action.device)
        return torch.round((action.clamp(-m, m) + m) / (2 * m) * (self.n - 1)).long()

    def value(self, index):
        m = self.limit.to(index.device)
        return index.float() / (self.n - 1) * 2 * m - m


class Policy:
    """Independent categorical per action dimension. logits: (..., J, bins)."""

    @staticmethod
    def log_prob(logits, index):
        return torch.gather(F.log_softmax(logits.float(), -1), -1, index[..., None])[..., 0].sum(-1)

    @staticmethod
    def sample(logits):
        return torch.distributions.Categorical(logits=logits.float()).sample()

    @staticmethod
    def kl(logits_p, logits_q):
        """KL[p || q], summed over action dimensions."""
        lp, lq = F.log_softmax(logits_p.float(), -1), F.log_softmax(logits_q.float(), -1)
        return (lp.exp() * (lp - lq)).sum(-1).sum(-1)


class MTPHead(nn.Module):
    """MLP trunk, then one linear output layer per prediction distance n = 0 .. L-1. Output: (..., L, *out_shape)."""

    def __init__(self, dim, hidden, out_shape, distances, zero_init=False):
        super().__init__()
        self.out_shape = tuple(out_shape)
        size = int(torch.tensor(out_shape).prod())
        self.trunk = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.outs = nn.ModuleList(nn.Linear(hidden, size) for _ in range(distances))
        if zero_init:  # predictions start at zero reward / value (Dreamer 3)
            for layer in self.outs:
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, h):
        x = self.trunk(h)
        return torch.stack([out(x).view(*x.shape[:-1], *self.out_shape) for out in self.outs], -1 - len(self.out_shape))
