"""Imagination training maths (Dreamer 4, section 3.3): lambda-returns and the PMPO policy loss."""
import torch


def lambda_returns(rewards, values, gamma, lam):
    """rewards, values: (B, H + 1) for imagined states s_0 .. s_H, where rewards[:, t] is the reward received on
    arriving at s_t (rewards[:, 0] is unused). No terminal states. Returns R (B, H) for s_0 .. s_{H-1}:
        R_t = r_{t+1} + gamma * ((1 - lam) * v_{t+1} + lam * R_{t+1}),   R_H = v_H."""
    ret = values[:, -1]
    out = []
    for t in reversed(range(values.shape[1] - 1)):
        ret = rewards[:, t + 1] + gamma * ((1 - lam) * values[:, t + 1] + lam * ret)
        out.append(ret)
    return torch.stack(out[::-1], 1)


def pmpo_loss(log_prob, advantage, kl_to_prior, alpha, beta):
    """PMPO (eq. 11): maximum likelihood on states with A >= 0 and minimum likelihood on states with A < 0, each set
    averaged separately and weighted alpha / (1 - alpha), plus beta * KL[pi || prior] averaged over all states.
    Only the sign of the advantage is used."""
    pos = (advantage >= 0).float()
    neg = 1 - pos
    loss_neg = (log_prob * neg).sum() / neg.sum().clamp(min=1)
    loss_pos = -(log_prob * pos).sum() / pos.sum().clamp(min=1)
    return (1 - alpha) * loss_neg + alpha * loss_pos + beta * kl_to_prior.mean()
