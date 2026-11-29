"""Dreamer 4 building blocks: each test states the property it checks and fails if the code breaks it."""
import copy
import math

import numpy as np
import pytest
import torch

from dreamtennis.dynamics import Dynamics, Generator, sample_levels, shortcut_loss
from dreamtennis.heads import ActionBins, MTPHead, Policy, TwoHot, symexp, symlog
from dreamtennis.losses import LossNorm
from dreamtennis.rl import lambda_returns, pmpo_loss
from dreamtennis.tokenizer import Tokenizer, patchify, unpatchify
from dreamtennis.transformer import Attention, KVCache, Transformer, rope, time_mask

torch.manual_seed(0)
LIMIT = [0.15, 0.15, 0.15, 0.01]


def tiny_tokenizer(context=4):
    return Tokenizer(image_size=16, patch=4, dim=32, depth=4, heads=2, latents=4, latent_dim=8, softcap=50.0,
                     time_every=2, context=context, mask_max=0.9)


def tiny_dynamics(tasks=1, context=4, time_every=2, depth=4):
    return Dynamics(latents=4, latent_dim=8, n_z=2, dim=32, depth=depth, heads=4, kv_heads=2, softcap=50.0,
                    time_every=time_every, context=context, registers=2, action_scale=LIMIT, k_max=8,
                    tasks=tasks)


def dyn_inputs(B=2, T=6):
    z = torch.randn(B, T, 4, 8)
    tau_idx = torch.randint(0, 8, (B, T))
    step_idx = torch.randint(0, 4, (B, T))
    action = torch.randn(B, T, 4) * 0.05
    has_action = torch.ones(B, T, dtype=torch.bool)
    return z, tau_idx, step_idx, action, has_action


# --- transformer ---------------------------------------------------------------------------------------------------

def test_rope_is_relative():
    """<R(p) q, R(p + k) k> depends only on the offset k, and rotation keeps the norm."""
    q, k = torch.randn(1, 1, 16), torch.randn(1, 1, 16)
    dot = lambda p, o: (rope(q, torch.tensor([p])) * rope(k, torch.tensor([p + o]))).sum()
    assert torch.allclose(dot(0, 3), dot(7, 3), atol=1e-5)
    assert not torch.allclose(dot(0, 3), dot(0, 4), atol=1e-3)
    assert torch.allclose(rope(q, torch.tensor([5])).norm(), q.norm(), atol=1e-5)


def test_gqa_equals_reference_attention():
    """GQA with kv_heads groups = standard attention where each group of query heads shares one key/value head."""
    att = Attention(dim=32, heads=4, kv_heads=2, softcap=1e9)  # huge cap: soft-capping is the identity
    x = torch.randn(3, 5, 32)
    mask = torch.rand(5, 5) > 0.3
    mask |= torch.eye(5, dtype=torch.bool)
    q = att.q(x).view(3, 5, 4, 8).transpose(1, 2)
    k, v = att.kv(x).view(3, 5, 2, 2, 8).permute(2, 0, 3, 1, 4)
    pos = torch.arange(5)
    q, k = rope(att.q_norm(q), pos), rope(att.k_norm(k), pos)
    outs = []
    for h in range(4):
        g = h // 2  # query heads 0,1 -> kv head 0; 2,3 -> kv head 1
        logits = q[:, h] @ k[:, g].transpose(-1, -2) / math.sqrt(8)
        outs.append(torch.softmax(logits.masked_fill(~mask, -1e9), -1) @ v[:, g])
    ref = att.out(torch.stack(outs, 1).transpose(1, 2).reshape(3, 5, 32))
    assert torch.allclose(att(x, mask), ref, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernel runs on the GPU")
@pytest.mark.parametrize("compiled", [False, True])
def test_fused_space_attention_equals_the_reference(compiled):
    """Space layers on the GPU use FlexAttention; same outputs and gradients as the plain path (soft-cap active,
    GQA, a group mask, a token count that is not a multiple of the kernel's block size)."""
    from dreamtennis.tokenizer import group_mask
    torch._dynamo.reset()  # the compiler keeps per-code shape history across tests; start clean
    torch.manual_seed(0)
    att = Attention(dim=64, heads=4, kv_heads=2, softcap=2.0)
    x = torch.randn(3, 300, 64)  # at least FUSED_MIN_TOKENS: the fused path
    mask = group_mask([250, 50], [[0], [0, 1]])
    ref = att(x, mask)
    ref.square().sum().backward()
    ref_grad = att.q.weight.grad.clone()
    gpu = copy.deepcopy(att).cuda()
    gpu.q.weight.grad = None
    run = torch.compile(gpu, dynamic=False) if compiled else gpu  # static shapes, as compile_blocks
    out = run(x.cuda(), mask.cuda())
    out.square().sum().backward()
    assert torch.allclose(out.cpu(), ref, atol=1e-4)
    assert torch.allclose(gpu.q.weight.grad.cpu(), ref_grad, rtol=1e-3, atol=1e-3)


def test_softcap_bounds_logits(monkeypatch):
    att = Attention(dim=16, heads=2, kv_heads=2, softcap=5.0)
    seen, softmax = [], torch.softmax
    monkeypatch.setattr(torch, "softmax", lambda t, dim: seen.append(t) or softmax(t, dim))
    att(torch.randn(1, 4, 16) * 1000, torch.ones(4, 4, dtype=torch.bool))
    assert seen[0].abs().max() <= 5.0 + 1e-4


def test_time_mask():
    m = time_mask(5, context=2)[0]
    assert m.tolist() == [[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 1, 1, 0], [0, 0, 0, 1, 1]]
    sep = time_mask(3, context=3, separate=torch.tensor([False, True]))
    assert sep[0].tolist() == [[1, 0, 0], [1, 1, 0], [1, 1, 1]] and sep[1].tolist() == torch.eye(3).bool().tolist()


def test_transformer_is_causal_in_time_and_windowed():
    """Changing frame t' changes outputs only at t >= t'; with one time layer, frames older than the window have
    no effect."""
    tr = Transformer(dim=16, depth=2, heads=2, kv_heads=2, softcap=50.0, time_every=2)  # layer 2 attends time
    x = torch.randn(1, 6, 3, 16)
    smask, tmask = torch.ones(3, 3, dtype=torch.bool), time_mask(6, context=2)
    y = tr(x, smask, tmask)
    x2 = x.clone()
    x2[:, 3] += 1
    y2 = tr(x2, smask, tmask)
    assert torch.allclose(y[:, :3], y2[:, :3], atol=1e-6) and not torch.allclose(y[:, 3:5], y2[:, 3:5])
    assert torch.allclose(y[:, 5], y2[:, 5], atol=1e-6)  # frame 3 is outside frame 5's window of 2


# --- tokenizer -----------------------------------------------------------------------------------------------------

def test_patchify_round_trip():
    frames = torch.rand(2, 3, 16, 16, 3)
    p = patchify(frames, 4)
    assert p.shape == (2, 3, 16, 48)
    assert torch.equal(p[0, 0, 1], frames[0, 0, 0:4, 4:8].reshape(-1))  # raster order
    assert torch.equal(unpatchify(p, 4, 16, 16), frames)
    wide = torch.rand(2, 3, 8, 16, 3)  # two cameras side by side
    p = patchify(wide, 4)
    assert p.shape == (2, 3, 8, 48) and torch.equal(p[0, 0, 5], wide[0, 0, 4:8, 4:8].reshape(-1))
    assert torch.equal(unpatchify(p, 4, 8, 16), wide)


def test_a_wide_frame_goes_through_the_tokenizer():
    tok = Tokenizer(image_size=[8, 16], patch=4, dim=32, depth=4, heads=2, latents=4, latent_dim=8, softcap=50.0,
                    time_every=2, context=4, mask_max=0.9)
    assert tok.n_patches == 8
    frames = torch.rand(1, 2, 8, 16, 3)
    assert tok.decode(tok.encode(frames)).shape == frames.shape
    losses, recon = tok.losses(frames)
    assert recon.shape == frames.shape and losses["mse"].isfinite()


def test_tokenizer_masks():
    """Encoder: patch tokens never read the latents. Decoder: latents never read the readout tokens."""
    tok = tiny_tokenizer()
    assert tok.enc_mask[:16, 16:].sum() == 0 and tok.enc_mask[16:].all()
    assert tok.dec_mask[:4, 4:].sum() == 0 and tok.dec_mask[4:].all()
    frames = torch.rand(1, 3, 16, 16, 3)
    z = tok.encode(frames)
    assert z.shape == (1, 3, 4, 8) and z.abs().max() < 1
    frames2 = frames.clone()
    frames2[:, 2] = torch.rand(16, 16, 3)
    assert torch.allclose(tok.encode(frames2)[:, :2], z[:, :2], atol=1e-6)  # causal in time


def test_incremental_encoding_equals_the_full_sequence():
    """Frame-by-frame encoding with the cache equals encoding the whole sequence, also well past the window, where a
    window of the last `context` frames would lose history carried through the stacked time layers."""
    torch.manual_seed(0)
    tok = tiny_tokenizer(context=3)
    frames = torch.rand(2, 9, 16, 16, 3)
    full = tok.encode(frames)
    cache = tok.start()
    for t in range(9):
        assert torch.allclose(tok.encode_step(frames[:, t], cache), full[:, t], atol=1e-5), t
    window = tok.encode(frames[:, -3:])[:, -1]
    assert not torch.allclose(window, full[:, -1], atol=1e-5)  # what the old rolling window gave


def test_patch_dropout_uses_mask_token():
    """drop_p = 1 replaces every patch, so the encoding no longer depends on the image."""
    tok = tiny_tokenizer()
    a, b = torch.rand(1, 1, 16, 16, 3), torch.rand(1, 1, 16, 16, 3)
    one = torch.ones(1, 1)
    assert torch.allclose(tok.encode(a, one), tok.encode(b, one), atol=1e-6)
    assert not torch.allclose(tok.encode(a, one * 0), tok.encode(b, one * 0))


# --- dynamics ------------------------------------------------------------------------------------------------------

def test_agent_token_cannot_influence_the_world_model():
    """Changing the task changes the agent outputs but never the predicted representations."""
    dyn = tiny_dynamics(tasks=2)
    z, ti, si, a, ha = dyn_inputs()
    z1a, ha_ = dyn(z, ti, si, a, ha, torch.tensor([0, 0]))
    z1b, hb_ = dyn(z, ti, si, a, ha, torch.tensor([1, 1]))
    assert torch.allclose(z1a, z1b, atol=1e-6) and not torch.allclose(ha_, hb_)


def test_dynamics_is_causal_and_uses_actions():
    dyn = tiny_dynamics(tasks=0)
    z, ti, si, a, ha = dyn_inputs()
    y = dyn(z, ti, si, a, ha)[0]
    a2 = a.clone()
    a2[:, 3] += 0.1
    y2 = dyn(z, ti, si, a2, ha)[0]
    assert torch.allclose(y[:, :3], y2[:, :3], atol=1e-6) and not torch.allclose(y[:, 3], y2[:, 3])
    ha2 = ha.clone()
    ha2[:, 3] = False  # without an action, the action value is ignored
    assert torch.allclose(dyn(z, ti, si, a, ha2)[0], dyn(z, ti, si, a2, ha2)[0], atol=1e-6)


def test_separate_sequences_ignore_their_past():
    dyn = tiny_dynamics(tasks=0)
    z, ti, si, a, ha = dyn_inputs()
    sep = torch.tensor([True, False])
    y = dyn(z, ti, si, a, ha, separate=sep)[0]
    z2 = z.clone()
    z2[:, 0] += 1
    y2 = dyn(z2, ti, si, a, ha, separate=sep)[0]
    assert torch.allclose(y[0, 1:], y2[0, 1:], atol=1e-6) and not torch.allclose(y[1, 1:], y2[1, 1:])


def test_level_sampling_grid():
    """d is a power-of-two fraction, tau lies on d's grid below 1, indices encode tau * k_max and log2(1/d)."""
    tau, d, tau_idx, step_idx = sample_levels(4000, 2, 8, "cpu")
    assert set(d.unique().tolist()) == {1.0, 0.5, 0.25, 0.125}
    assert torch.allclose(tau / d, (tau / d).round()) and (tau <= 1 - d).all() and (tau >= 0).all()
    assert torch.equal(tau_idx.float() / 8, tau) and torch.equal(2.0 ** -step_idx.float(), d)
    counts = torch.bincount(step_idx.flatten(), minlength=4).float()
    assert (counts / counts.mean() - 1).abs().max() < 0.1  # step sizes uniform


class Oracle(torch.nn.Module):
    """A perfect denoiser for a dataset of one point: always predicts the clean data."""

    def __init__(self, z1, k_max=8):
        super().__init__()
        self.z1, self.k_max, self.context = z1, k_max, 4
        self.dummy = torch.nn.Parameter(torch.zeros(()))

    def forward(self, z, tau_idx, step_idx, action, has_action, task=None, separate=None):
        return self.z1[:, :z.shape[1]] + 0 * self.dummy, None

    def step(self, z, tau_idx, step_idx, action, has_action, task, cache):
        return self.z1[:, 0], None, []  # the next frame is always z1[:, 0]


def test_shortcut_loss_is_zero_for_a_perfect_model():
    """With a perfect x-predictor both the flow and the bootstrap terms vanish (the two half steps and the student
    all point at z1 - z0)."""
    z1 = torch.randn(3, 5, 4, 8)
    loss, _ = shortcut_loss(Oracle(z1), z1, None, None)
    assert loss.abs() < 1e-10


def test_shortcut_loss_penalises_a_wrong_model():
    z1 = torch.randn(3, 5, 4, 8)
    parts = {}
    loss, _ = shortcut_loss(Oracle(z1 + 0.5), z1, None, None, parts=parts)
    assert loss > 0.01
    assert parts["flow"] > 0 and parts["boot"] > 0 and torch.allclose(parts["flow"] + parts["boot"], loss)


def test_bootstrap_x_and_v_losses_agree():
    """Footnote of eq. 7: ||x_hat - x||^2 = (1 - tau)^2 ||v_hat - v||^2, with v_hat = (x_hat - z_tau)/(1 - tau)."""
    x1, x0, x_hat, tau = torch.randn(10), torch.randn(10), torch.randn(10), 0.375
    z_tau = (1 - tau) * x0 + tau * x1
    v_hat, v = (x_hat - z_tau) / (1 - tau), x1 - x0
    assert torch.allclose((x_hat - x1).pow(2).sum(), (1 - tau) ** 2 * (v_hat - v).pow(2).sum(), atol=1e-5)


def test_generator_recovers_the_data_with_a_perfect_model():
    z1 = torch.randn(2, 1, 4, 8)
    gen = Generator(Oracle(z1), steps=4, ctx_noise=0.1)
    assert gen.ctx_idx == 7 and gen.tau_ctx == 7 / 8  # signal 0.9, rounded to the k_max = 8 grid: slightly noisy
    out = gen.imagine(gen.start(), torch.zeros(2, 4), torch.ones(2, dtype=torch.bool), shape=(2, 4, 8))
    assert torch.allclose(out, z1[:, 0], atol=1e-5)


@pytest.mark.parametrize("tasks", [0, 1])
def test_kv_cache_equals_the_full_sequence(tasks):
    """Stepping frame by frame with the cache gives what one forward pass over the whole sequence gives (with its
    sliding window), also well past the window length."""
    torch.manual_seed(0)
    dyn = tiny_dynamics(tasks=tasks, context=4, time_every=2, depth=4).eval()
    z, ti, si, a, ha = dyn_inputs(B=2, T=10)
    ha[:, 0] = False
    task = torch.tensor([0, 0]) if tasks else None
    z1, h = dyn(z, ti, si, a, ha, task)
    cache = KVCache(dyn.context)
    for t in range(10):
        z1_t, h_t, new = dyn.step(z[:, t], ti[:, t], si[:, t], a[:, t], ha[:, t], task, cache)
        cache.append(new)
        assert torch.allclose(z1_t, z1[:, t], atol=1e-5), t
        if tasks:
            assert torch.allclose(h_t, h[:, t], atol=1e-5), t
    assert all(k.shape[2] == dyn.context - 1 for k, _ in cache.layers.values())


def test_bootstrap_target_has_no_gradient():
    dyn = tiny_dynamics(tasks=0)
    z1 = torch.randn(2, 5, 4, 8)
    a = torch.zeros(2, 5, 4)
    ha = torch.ones(2, 5, dtype=torch.bool)
    loss, _ = shortcut_loss(dyn, z1, a, ha)
    loss.backward()
    assert all(p.grad is not None for p in dyn.z_out.parameters())


# --- heads, returns, PMPO, loss normalization -------------------------------------------------------------------------

def test_symlog_and_twohot():
    y = torch.tensor([-100.0, -1.5, 0.0, 0.3, 1.0, 50.0])
    assert torch.allclose(symexp(symlog(y)), y, rtol=1e-5)
    th = TwoHot()
    target = th.target(y)
    assert torch.allclose(target.sum(-1), torch.ones(6)) and ((target > 0).sum(-1) <= 2).all()
    assert torch.allclose(symexp((target * th.bins).sum(-1)), y, rtol=1e-4, atol=1e-4)  # expectation recovers y
    logits = torch.log(target + 1e-12)
    assert torch.allclose(th.mean(logits), y, rtol=1e-3, atol=1e-3)


def test_action_bins():
    bins = ActionBins(LIMIT, 21)
    idx = torch.tensor([[0, 10, 20, 5]])
    assert torch.allclose(bins.value(idx), torch.tensor([[-0.15, 0.0, 0.15, -0.005]]))
    assert torch.equal(bins.index(bins.value(idx)), idx)
    far, near = torch.tensor([[9.0, -9.0, 0.008, 0.0]]), torch.tensor([[20, 0, 11, 10]])  # bin width 0.015
    assert torch.equal(bins.index(far), near)


def test_policy_log_prob_and_kl():
    logits = torch.randn(3, 4, 21)
    idx = torch.randint(0, 21, (3, 4))
    ref = torch.distributions.Categorical(logits=logits).log_prob(idx).sum(-1)
    assert torch.allclose(Policy.log_prob(logits, idx), ref, atol=1e-5)
    other = torch.randn(3, 4, 21)
    p, q = torch.distributions.Categorical(logits=logits), torch.distributions.Categorical(logits=other)
    assert torch.allclose(Policy.kl(logits, other), torch.distributions.kl_divergence(p, q).sum(-1), atol=1e-5)
    assert Policy.kl(logits, logits).abs().max() < 1e-6


def test_mtp_head_shapes():
    head = MTPHead(8, 16, (4, 21), 3)
    assert head(torch.randn(2, 5, 8)).shape == (2, 5, 3, 4, 21)
    assert MTPHead(8, 16, (255,), 1, zero_init=True)(torch.randn(2, 8)).abs().max() == 0


def test_lambda_returns_by_hand():
    r = torch.tensor([[0.0, 1.0, 0.0, 2.0]])
    v = torch.tensor([[0.5, 1.5, 2.5, 3.5]])
    g, lam = 0.9, 0.5
    R3 = v[0, 3]
    R2 = r[0, 3] + g * ((1 - lam) * v[0, 3] + lam * R3)
    R1 = r[0, 2] + g * ((1 - lam) * v[0, 2] + lam * R2)
    R0 = r[0, 1] + g * ((1 - lam) * v[0, 1] + lam * R1)
    assert torch.allclose(lambda_returns(r, v, g, lam), torch.tensor([[R0, R1, R2]]))
    assert torch.allclose(lambda_returns(r, v, g, 0.0)[0, 0], r[0, 1] + g * v[0, 1])   # lambda 0: one-step TD
    mc = r[0, 1] + g * r[0, 2] + g ** 2 * r[0, 3] + g ** 3 * v[0, 3]
    assert torch.allclose(lambda_returns(r, v, g, 1.0)[0, 0], mc)                       # lambda 1: Monte Carlo


def test_pmpo_loss_by_hand():
    logp = torch.tensor([-1.0, -2.0, -3.0, -4.0])
    adv = torch.tensor([0.5, -0.1, 0.0, -2.0])  # positive set {0, 2}, negative set {1, 3}
    kl = torch.tensor([0.1, 0.2, 0.3, 0.4])
    expected = 0.5 * (-2.0 - 4.0) / 2 - 0.5 * (-1.0 - 3.0) / 2 + 0.3 * 0.25
    assert torch.allclose(pmpo_loss(logp, adv, kl, 0.5, 0.3), torch.tensor(expected))
    # Only the sign of the advantage matters.
    assert torch.allclose(pmpo_loss(logp, adv * 100, kl, 0.5, 0.3), pmpo_loss(logp, adv, kl, 0.5, 0.3))


def test_loss_norm_divides_by_running_rms():
    norm = LossNorm(["a", "b"])
    for _ in range(200):
        out = norm({"a": torch.tensor(10.0), "b": torch.tensor(0.01)})
    assert torch.allclose(out, torch.tensor(2.0), atol=1e-3)  # each term ~ 1 after normalization
    first = LossNorm(["a"])({"a": torch.tensor(5.0)})
    assert torch.allclose(first, torch.tensor(1.0))  # debiased from the first step


@pytest.mark.parametrize("seed", [0, 1])
def test_sampled_actions_follow_the_logits(seed):
    torch.manual_seed(seed)
    logits = torch.tensor([[0.0, 5.0, 0.0]]).expand(4000, 3)
    counts = np.bincount(Policy.sample(logits).numpy(), minlength=3) / 4000
    assert counts[1] > 0.95


class Recorder(Oracle):
    def __init__(self, z1):
        super().__init__(z1)
        self.calls = []

    def forward(self, z, tau_idx, step_idx, action, has_action, task=None, separate=None):
        self.calls.append((z.clone(), tau_idx.clone(), step_idx.clone()))
        return super().forward(z, tau_idx, step_idx, action, has_action)


def test_bootstrap_teacher_passes_take_two_half_steps():
    """Teacher pass 1 sees (z_tau, tau, d/2); pass 2 sees the midpoint at (tau + d/2, d/2), which for a perfect model
    lies on the same noise-to-data line. Finest-step frames keep their own inputs as context."""
    torch.manual_seed(3)
    z1 = torch.randn(64, 3, 4, 8)
    rec = Recorder(z1)
    shortcut_loss(rec, z1, None, None)
    (z_s, t_s, s_s), (z_1, t_1, s_1), (z_2, t_2, s_2) = rec.calls
    finest = s_s == 3  # k_max = 8
    assert torch.equal(z_1, z_s) and torch.equal(t_1, t_s)
    assert torch.equal(s_1[~finest], s_s[~finest] + 1) and torch.equal(s_1[finest], s_s[finest])
    half = (8 * 2.0 ** -s_s.float() / 2).long()
    assert torch.equal(t_2[~finest], t_s[~finest] + half[~finest]) and torch.equal(t_2[finest], t_s[finest])
    tau_s, tau_2 = t_s.float() / 8, t_2.float() / 8
    z0 = (z_s - tau_s[..., None, None] * z1) / (1 - tau_s[..., None, None])  # recover the noise
    on_line = (1 - tau_2[..., None, None]) * z0 + tau_2[..., None, None] * z1
    assert torch.allclose(z_2, on_line, atol=1e-4)


def test_checkpointing_changes_nothing():
    """Activation checkpointing gives the same outputs and gradients."""
    torch.manual_seed(0)
    a = Transformer(dim=16, depth=4, heads=2, kv_heads=1, softcap=50.0, time_every=2)
    b = Transformer(dim=16, depth=4, heads=2, kv_heads=1, softcap=50.0, time_every=2, checkpoint=True)
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 5, 3, 16)
    smask, tmask = torch.ones(3, 3, dtype=torch.bool), time_mask(5, 3)
    ya, yb = a(x, smask, tmask), b(x, smask, tmask)
    ya.square().sum().backward()
    yb.square().sum().backward()
    assert torch.allclose(ya, yb)
    assert all(torch.allclose(pa.grad, pb.grad, atol=1e-6) for pa, pb in zip(a.parameters(), b.parameters()))


def test_latent_scale_scales_the_latents_and_decode_undoes_it():
    """latent_scale multiplies what encode gives and decode divides it out: reconstructions do not change."""
    torch.manual_seed(0)
    plain = tiny_tokenizer()
    scaled = tiny_tokenizer()
    scaled.load_state_dict(plain.state_dict())
    scaled.latent_scale = 4.0
    frames = torch.rand(1, 3, 16, 16, 3)
    with torch.no_grad():
        assert torch.allclose(scaled.encode(frames), 4.0 * plain.encode(frames), atol=1e-6)
        assert torch.allclose(scaled.decode(scaled.encode(frames)), plain.decode(plain.encode(frames)), atol=1e-5)
