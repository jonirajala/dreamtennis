"""The Dreamer 4 agent: world model (tokenizer + dynamics with agent tokens), policy, reward and value heads.

Phase 1 trains the tokenizer, then the dynamics on frozen tokenizer outputs (shortcut forcing).
Phase 2 adds the agent token (one task) and trains policy and reward heads by multi-token prediction on the agent
token outputs h_t, while the video prediction loss continues on the same noisy inputs. The policy imitates the
human's steps only; the reward head learns from all play.
Phase 3 freezes the transformer and trains the policy (PMPO with a KL to the frozen phase 2 policy) and a new value
head on rollouts imagined by the world model from dataset contexts.

Alignment: block t holds frame t and the action that led to it. From h_t the heads predict, for n = 0 .. L-1, the
action taken at frame t + n and the reward received on arriving at frame t + n.
"""
import copy

import torch
import torch.nn as nn

from dreamtennis.data import to_rgb
from dreamtennis.dynamics import Dynamics, Generator, shortcut_loss
from dreamtennis.game import ACTION_LIMIT, resolve
from dreamtennis.heads import MTPHead, ActionBins, Policy, TwoHot
from dreamtennis.rl import lambda_returns, pmpo_loss
from dreamtennis.tokenizer import Tokenizer


def build_tokenizer(cfg):
    t = cfg["tokenizer"]
    return Tokenizer(t["image_size"], t["patch"], t["dim"], t["depth"], t["heads"], t["latents"], t["latent_dim"],
                     t["softcap"], t["time_every"], t["context"], t["mask_max"], checkpoint=t["checkpoint"],
                     latent_scale=t.get("latent_scale", 1.0))


def build_dynamics(cfg, tasks=0):
    t, d = cfg["tokenizer"], cfg["dynamics"]
    return Dynamics(t["latents"], t["latent_dim"], d["n_z"], d["dim"], d["depth"], d["heads"], d["kv_heads"],
                    d["softcap"], d["time_every"], d["context"], d["registers"], ACTION_LIMIT, d["k_max"], tasks,
                    checkpoint=d["checkpoint"])


class AgentHeads(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        a, dim = cfg["agent"], cfg["dynamics"]["dim"]
        self.bins, self.twohot = ActionBins(ACTION_LIMIT, a["action_bins"]), TwoHot()
        self.policy = MTPHead(dim, a["head_hidden"], (len(ACTION_LIMIT), a["action_bins"]), a["mtp"])
        self.reward = MTPHead(dim, a["head_hidden"], (len(self.twohot.bins),), a["mtp"], zero_init=True)


def mtp_targets(x, valid, L):
    """x: (B, T, ...), valid: (B, T) -> (B, T, L, ...) with [:, t, n] = x[:, t + n], and its mask."""
    B, T = valid.shape
    shifted, mask = [], []
    for n in range(L):
        pad = x.new_zeros((B, n, *x.shape[2:]))
        shifted.append(torch.cat([x[:, n:], pad], 1))
        mask.append(torch.cat([valid[:, n:], valid.new_zeros(B, n)], 1))
    return torch.stack(shifted, 2), torch.stack(mask, 2)


@torch.no_grad()
def encoded(tokenizer, batch):
    """The batch's latents: cached (dreamtennis.data.encode_pack), or encoded from its frames."""
    return batch["z"] if "z" in batch else tokenizer.encode(batch["frames"])


def phase2_losses(tokenizer, dynamics, heads, batch, separate_share):
    """Video prediction + policy MTP + reward MTP. Returns {name: scalar} for LossNorm."""
    z = encoded(tokenizer, batch)
    B, T = z.shape[:2]
    task = torch.zeros(B, dtype=torch.long, device=z.device)
    separate = torch.rand(B, device=z.device) < separate_share
    video, h = shortcut_loss(dynamics, z, batch["action_in"], batch["has_action"], task, separate)
    L = len(heads.policy.outs)
    act_idx, act_mask = mtp_targets(heads.bins.index(batch["action_out"]),
                                    batch["action_valid"] & batch["imitate"], L)
    rew, rew_mask = mtp_targets(batch["reward_in"], torch.ones_like(batch["demo"]), L)
    # Frames trained as separate images have no history, so they only train the video loss.
    keep = ~separate[:, None, None]
    act_mask, rew_mask = act_mask & keep, rew_mask & keep
    policy_nll = -Policy.log_prob(heads.policy(h), act_idx)
    reward_nll = heads.twohot.nll(heads.reward(h), rew)
    return {"video": video,
            "policy": (policy_nll * act_mask).sum() / act_mask.sum().clamp(min=1),
            "reward": (reward_nll * rew_mask).sum() / rew_mask.sum().clamp(min=1)}


class Imagination(nn.Module):
    """Phase 3: frozen world model; trains `policy` (initialised from phase 2) and a new `value` head."""

    def __init__(self, cfg, tokenizer, dynamics, heads):
        super().__init__()
        self.cfg, self.tokenizer, self.dynamics, self.heads = cfg, tokenizer, dynamics, heads
        for p in [*tokenizer.parameters(), *dynamics.parameters(), *heads.reward.parameters()]:
            p.requires_grad_(False)
        self.prior = copy.deepcopy(heads.policy).requires_grad_(False)
        a = cfg["agent"]
        self.value = MTPHead(cfg["dynamics"]["dim"], a["head_hidden"], (len(heads.twohot.bins),), 1, zero_init=True)
        d = cfg["dynamics"]
        self.gen = Generator(dynamics, d["sample_steps"], d["ctx_noise"])

    @torch.no_grad()
    def rollout(self, batch):
        """Imagine `horizon` steps from each dataset context. Returns agent states h (B, H + 1, dim), the sampled
        action bin indices (B, H, J) and the predicted rewards on arrival (B, H + 1; entry 0 unused)."""
        z = encoded(self.tokenizer, batch)
        B, C = z.shape[:2]
        task = torch.zeros(B, dtype=torch.long, device=z.device)
        cache = self.gen.start()
        for t in range(C):
            h = self.gen.observe(cache, z[:, t], batch["action_in"][:, t], batch["has_action"][:, t], task)
        states, actions = [h], []
        taken = torch.ones(B, dtype=torch.bool, device=z.device)
        for _ in range(self.cfg["imagination"]["horizon"]):
            a_idx = Policy.sample(self.heads.policy(h)[:, 0])
            action = self.heads.bins.value(a_idx)
            z_next = self.gen.imagine(cache, action, taken, task, shape=z[:, 0].shape)
            h = self.gen.observe(cache, z_next, action, taken, task)
            states.append(h)
            actions.append(a_idx)
        states = torch.stack(states, 1)
        rewards = self.heads.twohot.mean(self.heads.reward(states)[:, :, 0])
        return states, torch.stack(actions, 1), rewards

    def losses(self, batch):
        im = self.cfg["imagination"]
        h, a_idx, rewards = self.rollout(batch)
        value_logits = self.value(h)[:, :, 0]
        values = self.heads.twohot.mean(value_logits).detach()
        returns = lambda_returns(rewards, values, im["gamma"], im["lambda"])  # (B, H)
        value_loss = self.heads.twohot.nll(value_logits[:, :-1], returns).mean()
        logits = self.heads.policy(h[:, :-1])[:, :, 0]
        advantage = returns - values[:, :-1]
        kl = Policy.kl(logits, self.prior(h[:, :-1])[:, :, 0])  # reverse direction: KL[pi || prior]
        policy_loss = pmpo_loss(Policy.log_prob(logits, a_idx), advantage, kl, im["alpha"], im["beta"])
        return {"policy": policy_loss, "value": value_loss}, {"return": returns.mean(), "reward": rewards.mean()}


class ModelPolicy:
    """Plays the real game with the phase 2 or 3 policy. Each new frame is encoded once against the tokenizer's cache
    (equal to encoding everything seen so far as one sequence), appended to the world model's context with the
    buttons that led to it, and the policy reads the agent token of that frame."""

    def __init__(self, cfg, tokenizer, dynamics, heads, device, greedy=False):
        self.tokenizer, self.dynamics, self.heads, self.device, self.greedy = tokenizer, dynamics, heads, device, greedy
        self.gen = Generator(dynamics, cfg["dynamics"]["sample_steps"], cfg["dynamics"]["ctx_noise"])

    def reset(self, seed):
        torch.manual_seed(seed)  # context corruption and action sampling
        self.last, self.cache, self.tok_cache = None, self.gen.start(), self.tokenizer.start()

    @torch.no_grad()
    def act(self, obs):
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.device.type == "cuda"):
            z = self.tokenizer.encode_step(to_rgb(torch.as_tensor(obs["frame"], device=self.device))[None],
                                           self.tok_cache).float()
            action = self.last if self.last is not None else torch.zeros(1, len(ACTION_LIMIT), device=self.device)
            has_action = torch.tensor([self.last is not None], device=self.device)
            task = torch.zeros(1, dtype=torch.long, device=self.device)
            logits = self.heads.policy(self.gen.observe(self.cache, z, action, has_action, task))[0, 0]
        idx = logits.argmax(-1) if self.greedy else Policy.sample(logits)
        pressed = resolve(self.heads.bins.value(idx).cpu().numpy())  # what the console will really hold
        self.last = torch.as_tensor(pressed, dtype=torch.float32, device=self.device)[None]
        return pressed
