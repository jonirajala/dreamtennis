"""Data packing, window sampling and the Dreamer pipeline on real play: each test states the property it checks."""
import copy
import json
import shutil

import numpy as np
import pytest
import torch
import yaml

from dreamtennis.agent import (AgentHeads, Imagination, ModelPolicy, build_dynamics, build_tokenizer, mtp_targets,
                               phase2_losses)
from dreamtennis.collect import play
from dreamtennis.data import Prefetch, Windows, encode_pack, pack, sequences, time_layers, to_device, to_rgb
from dreamtennis.dynamics import shortcut_loss
from dreamtennis.episode import Dataset
from dreamtennis.evaluate import (Dream, ball_boxes, ball_error, dream, dream_check, load_run, reconstruct,
                                  tokenizer_check)
from dreamtennis.game import BUTTONS, CONFIG, STATE, Tennis
from dreamtennis.paths import ROOT
from dreamtennis.policies import RandomPlayer
from dreamtennis.train import PHASES, Paused, Stuck, cached_latents, decay_start, lr_factor, set_latent_scale, train, validate

CPU = torch.device("cpu")


def tiny_cfg():
    cfg = yaml.safe_load((ROOT / "configs" / "dreamer.yaml").read_text())
    cfg["tokenizer"].update(dim=32, depth=4, heads=2, latents=4, latent_dim=8, time_every=2, context=4, patch=8)
    cfg["dynamics"].update(n_z=2, dim=32, depth=4, heads=4, kv_heads=2, time_every=2, context=4, registers=2,
                           k_max=8)
    cfg["agent"].update(mtp=3, head_hidden=32)
    cfg["imagination"].update(context=3, horizon=3)
    cfg["train"].update(batch={p: 2 for p in PHASES}, lengths=[4, 6], warmup=1, ema=0.9)
    return cfg


def models(cfg):
    return build_tokenizer(cfg), build_dynamics(cfg, tasks=1), AgentHeads(cfg)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Random play saved twice, once as it is and once labelled as a human's (two matches' starts each), and both
    packed. Returns (root, {name: episodes})."""
    root = tmp_path_factory.mktemp("data")
    game, eps = Tennis(), {}
    for name, seed in (("random", 0), ("human", 50)):
        d = Dataset(root / name, CONFIG, game.config_hash)
        eps[name] = list(play(game, RandomPlayer(game.cfg["random"]), seed, name, f"s-{name}", points=12))
        for ep in eps[name]:
            d.add(ep)
    game.close()
    pack([root / "random", root / "human"], root / "pack")
    pack([root / "random", root / "human"], root / "train", "train", val_every=4)
    pack([root / "random", root / "human"], root / "val", "val", val_every=4)
    return root, eps


# --- packs ---------------------------------------------------------------------------------------------------------

def test_sequences_join_the_points_of_a_match_and_split_off_held_out_ones(data, tmp_path):
    root, eps = data
    dirs = [root / "random", root / "human"]
    whole = sequences(dirs)
    assert [len(s) for s in whole] == [12, 12]  # one sequence per dataset: each is one match
    files = lambda seqs: [(d.name, e["file"]) for s in seqs for d, e in s]
    train_, val = sequences(dirs, "train", 4), sequences(dirs, "val", 4)
    assert sorted(files(train_) + files(val)) == sorted(files(whole)) and not set(files(train_)) & set(files(val))
    assert [len(s) for s in val] == [1] * 6 and [len(s) for s in train_] == [3] * 6  # every 4th point is held out
    assert [e["index"] for _, e in val[0]] == [3] and [e["index"] for _, e in train_[1]] == [4, 5, 6]
    # A new match, or another sitting, starts a new sequence even when nothing is held out.
    m = json.loads((root / "random" / "manifest.json").read_text())
    m["episodes"][5]["match"] = m["episodes"][6]["match"] = 1
    m["episodes"][6]["index"], m["episodes"][9]["session"] = 5, "another"
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    assert [len(s) for s in sequences([tmp_path])] == [5, 1, 1, 2, 1, 2]


def test_pack_alignment(data):
    """Per sequence: the frames of its points in order, the shared frame once; action_in[t] and reward_in[t] are what
    led to frame t; only a human's actions may be imitated."""
    root, eps = data
    a = {k: np.load(root / "pack" / f"{k}.npy") for k in ("frames", "action_in", "has_action", "reward_in", "demo",
                                                           "imitate", "state")}
    rows = np.load(root / "pack" / "episodes.npy")
    assert len(rows) == 2 and rows[:, 1].sum() == len(a["frames"])
    for (s, n), name in zip(rows, ("random", "human")):
        frames = np.concatenate([eps[name][0]["frames"][:1], *[e["frames"][1:] for e in eps[name]]])
        action = np.concatenate([e["action"] for e in eps[name]])
        reward = np.concatenate([e["reward"] for e in eps[name]])
        assert n == len(action) + 1
        assert np.array_equal(a["frames"][s:s + n], frames)
        assert np.array_equal(a["state"][s:s + n], np.concatenate([eps[name][0]["state"][:1],
                                                                   *[e["state"][1:] for e in eps[name]]]))
        assert not a["has_action"][s] and a["has_action"][s + 1:s + n].all() and not a["action_in"][s].any()
        assert np.array_equal(a["action_in"][s + 1:s + n], action) and a["reward_in"][s] == 0
        assert np.array_equal(a["reward_in"][s + 1:s + n], reward) and abs(reward).sum() == 12
        assert (a["demo"][s:s + n] == (name == "human")).all()
        assert (a["imitate"][s:s + n - 1] == (name == "human")).all() and not a["imitate"][s + n - 1]
    meta = json.loads((root / "pack" / "meta.json").read_text())
    assert meta["frames"] == len(a["frames"]) and meta["points"] == 24 and set(meta["frames_by_source"]) == {
        "random", "human"}


def test_windows_stay_inside_sequences(data):
    root, _ = data
    w = Windows(root / "train", seed=1)
    batch = w.sample(64, 6)
    assert batch["frames"].shape == (64, 6, 72, 80, 3) and batch["frames"].dtype == torch.float32
    assert (batch["frames"][..., 0] == batch["frames"][..., 2]).all() and batch["frames"].max() <= 1
    state = np.load(root / "train" / "state.npy")
    action = np.load(root / "train" / "action_in.npy")
    for i in range(64):
        s, n = w.episodes[batch["episode"][i]]
        at = int(batch["begin"][i])
        assert s <= at <= s + n - 6 and np.array_equal(state[at:at + 6], batch["state"][i].numpy())
        assert torch.equal(batch["has_action"][i], torch.arange(at, at + 6) > s)
        valid = torch.arange(at + 1, at + 7) < s + n
        assert torch.equal(batch["action_valid"][i], valid)
        assert np.array_equal(batch["action_out"][i][valid].numpy(), action[at + 1:at + 7][valid.numpy()])
    many = w.sample_cpu(4000, 6)  # some windows end at their sequence's last frame: no action is taken from it
    ends = many["begin"] + 6 == torch.as_tensor(w.episodes[many["episode"], 0] + w.episodes[many["episode"], 1])
    assert ends.any() and torch.equal(~many["action_valid"][:, -1], ends) and many["action_valid"][:, :-1].all()


def test_windows_repeat_with_their_step_and_prefetch_matches(data):
    root, _ = data
    a, b = Windows(root / "train", seed=5), Windows(root / "train", seed=5)
    schedule = [(0, 4), (1, 6), (2, 4)]
    direct = [to_device(a.sample_cpu(2, T, step), CPU) for step, T in schedule]
    fetched = list(Prefetch(b, 2, schedule, CPU))
    assert len(fetched) == 3 and all(torch.equal(x[k], y[k]) for x, y in zip(direct, fetched) for k in x)
    assert not torch.equal(direct[0]["state"], a.sample_cpu(2, 4, 1)["state"])
    with pytest.raises(ValueError):  # a failing sampler stops training with its error
        list(Prefetch(Windows(root / "train"), 2, [(0, 4), (1, 100_000)], CPU))


def test_to_rgb():
    grey = torch.tensor([[0, 255], [51, 102]], dtype=torch.uint8)
    rgb = to_rgb(grey)
    assert rgb.shape == (2, 2, 3) and torch.allclose(rgb[..., 1], torch.tensor([[0, 1], [0.2, 0.4]]))


def test_cached_latents_equal_encoding_frame_by_frame(data, tmp_path):
    """encode_pack works through long sequences in chunks; every frame still gets the latents of seeing its whole
    sequence so far, which is how the policy encodes while it plays."""
    root, _ = data
    torch.manual_seed(0)
    tok = build_tokenizer(tiny_cfg()).eval()
    assert time_layers(tok) == 2
    encode_pack(tok, root / "val", tmp_path / "z.npy", CPU, chunk=7)
    z = torch.from_numpy(np.load(tmp_path / "z.npy")).view(torch.bfloat16).float()
    frames = torch.from_numpy(np.load(root / "val" / "frames.npy"))
    for s, n in np.load(root / "val" / "episodes.npy")[:2]:
        cache = tok.start()
        with torch.no_grad():
            live = torch.stack([tok.encode_step(to_rgb(frames[t])[None], cache)[0] for t in range(s, s + min(n, 40))])
        assert torch.allclose(z[s:s + len(live)], live, atol=4e-3)  # bf16 keeps eight bits
    w = Windows(root / "val", latents=tmp_path / "z.npy", with_frames=True)
    batch = w.sample(4, 5)
    assert batch["z"].shape == (4, 5, 4, 8) and "frames" in batch
    assert "frames" not in Windows(root / "val", latents=tmp_path / "z.npy").sample(2, 4)


# --- learning ------------------------------------------------------------------------------------------------------

def overfit(params, loss_fn, steps, lr=3e-3):
    opt = torch.optim.Adam(list(params), lr=lr)
    first = float(loss_fn().detach())
    for _ in range(steps):
        loss = loss_fn()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return first, float(loss_fn().detach())


def test_mtp_targets():
    x = torch.arange(10.0).view(2, 5)
    valid = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    t, m = mtp_targets(x, valid, 3)
    assert t.shape == (2, 5, 3) and t[0, 1].tolist() == [1, 2, 3] and t[1, 3].tolist() == [8, 9, 0]
    assert m[0, 2].tolist() == [True, True, False] and m[1, 4].tolist() == [True, False, False]


def test_tokenizer_learns_tennis_frames(data):
    torch.manual_seed(0)
    tok = build_tokenizer(tiny_cfg())
    frames = Windows(data[0] / "train").sample(2, 3)["frames"]
    first, last = overfit(tok.parameters(), lambda: tok.losses(frames)[0]["mse"], 150)
    assert last < first / 4


def test_dynamics_learns():
    torch.manual_seed(0)
    dyn = build_dynamics(tiny_cfg())
    z1 = torch.rand(2, 4, 4, 8) * 2 - 1
    a, ha = -torch.ones(2, 4, len(BUTTONS)), torch.ones(2, 4, dtype=torch.bool)
    torch.manual_seed(1)
    first, last = overfit(dyn.parameters(), lambda: shortcut_loss(dyn, z1, a, ha)[0], 300)
    assert last < first / 3


def test_policy_imitates_only_the_human_and_reward_learns_from_all(data):
    torch.manual_seed(0)
    tok, dyn, heads = models(tiny_cfg())
    torch.nn.init.normal_(heads.reward.outs[0].weight, std=0.1)
    batch = Windows(data[0] / "pack", seed=2).sample(16, 4)
    assert batch["demo"][:, 0].any() and not batch["demo"][:, 0].all()  # both kinds of play in the batch
    assert torch.equal(batch["imitate"] | ~batch["action_valid"], batch["demo"] | ~batch["action_valid"])
    start = float(phase2_losses(tok, dyn, heads, batch, 0.0)["policy"])
    assert abs(start - len(BUTTONS) * np.log(2)) < 0.5  # six buttons, two states each, nothing learned yet
    human = {k: v[batch["demo"][:, 0]] for k, v in batch.items()}
    other = {k: v[~batch["demo"][:, 0]] for k, v in batch.items()}
    assert phase2_losses(tok, dyn, heads, other, 0.0)["policy"] == 0  # nothing to imitate in random play
    assert phase2_losses(tok, dyn, heads, other, 0.0)["reward"] > 0
    small = {k: v[:2] for k, v in human.items()}
    first, last = overfit([*dyn.parameters(), *heads.parameters()],
                          lambda: (lambda l: l["policy"] + l["reward"])(phase2_losses(tok, dyn, heads, small, 0.0)),
                          200)
    assert last < first / 3


def test_imagination_trains_only_policy_and_value(data):
    torch.manual_seed(0)
    cfg = tiny_cfg()
    tok, dyn, heads = models(cfg)
    im = Imagination(cfg, tok, dyn, heads)
    frozen = copy.deepcopy([p.detach().clone() for p in [*dyn.parameters(), *im.prior.parameters()]])
    seen = []  # the action of every single-frame pass
    step = dyn.step
    dyn.step = lambda z, ti, si, a, ha, task, cache: (seen.append(a.clone()), step(z, ti, si, a, ha, task, cache))[1]
    batch = Windows(data[0] / "pack").sample(2, cfg["imagination"]["context"])
    losses, extra = im.losses(batch)
    (losses["policy"] + losses["value"]).backward()
    assert all(p.grad is None for p in [*dyn.parameters(), *tok.parameters(), *heads.reward.parameters(),
                                        *im.prior.parameters()])
    assert all(p.grad is not None for p in [*heads.policy.parameters(), *im.value.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(frozen, [*dyn.parameters(), *im.prior.parameters()]))
    # Context frames get the recorded buttons; every imagined frame is generated and then observed with the buttons
    # the policy sampled for it (each +1 or -1): per imagined step, 4 denoising passes + 1 observe pass.
    C, H = cfg["imagination"]["context"], cfg["imagination"]["horizon"]
    assert len(seen) == C + H * (cfg["dynamics"]["sample_steps"] + 1)
    assert all(torch.equal(seen[t], batch["action_in"][:, t]) for t in range(C))
    assert all((a.abs() == 1).all() for a in seen[C:])
    per_step = [seen[C + i * 5:C + (i + 1) * 5] for i in range(H)]
    assert all(all(torch.equal(p[0], q) for q in p) for p in per_step)  # one action per imagined frame


def test_model_policy_plays_the_real_game_with_the_buttons_really_held():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    tok, dyn, heads = models(cfg)
    torch.nn.init.constant_(heads.policy.outs[0].bias, 0.0)
    seen = []
    step = dyn.step
    dyn.step = lambda z, ti, si, a, ha, task, cache: (seen.append((a.clone(), ha.clone())),
                                                      step(z, ti, si, a, ha, task, cache))[1]
    game = Tennis()
    eps = list(play(game, ModelPolicy(cfg, tok, dyn, heads, CPU), 0, "agent", "s", steps=40))
    game.close()
    taken = torch.as_tensor(np.concatenate([e["action"] for e in eps])).float()
    n = len(taken)
    assert len(seen) == n  # one observe pass per frame it acted on
    assert set(taken.unique().tolist()) == {-1.0, 1.0}  # an untrained policy presses at random
    both = (taken[:, 0] > 0) & (taken[:, 1] > 0) | (taken[:, 2] > 0) & (taken[:, 3] > 0)
    assert not both.any()  # opposite directions were cancelled before they reached the console ...
    for k, (a, ha) in enumerate(seen):  # ... and the model's own context holds what the console got
        assert ha.tolist() == [k > 0]
        if k > 0:
            assert torch.equal(a[0], taken[k - 1])
    greedy = ModelPolicy(cfg, tok, dyn, heads, CPU, greedy=True)
    greedy.reset(0)
    obs = {"frame": np.zeros((72, 80), np.uint8)}
    first = greedy.act(obs)
    greedy.reset(1)
    assert np.array_equal(first, greedy.act(obs))  # greedy: no sampling


def test_dream_is_open_loop():
    """After the given context, the dream never sees the real frames, but does follow the buttons."""
    torch.manual_seed(0)
    cfg = tiny_cfg()
    tok, dyn, heads = models(cfg)
    frames = torch.rand(2, 6, 72, 80, 3)
    action, has = torch.ones(2, 6, len(BUTTONS)), torch.ones(2, 6, dtype=torch.bool)
    run = lambda f, a: (torch.manual_seed(1), dream(tok, dyn, cfg, f, a, has, context=3, heads=heads))[1]
    base, reward = run(frames, action)
    assert base.shape == frames.shape and reward.shape == (2, 6) and (reward[:, :2] == 0).all()
    assert torch.allclose(base[:, :3], reconstruct(tok, frames)[:, :3], atol=1e-5)
    later = frames.clone()
    later[:, 3:] = torch.rand(2, 3, 72, 80, 3)
    assert torch.allclose(run(later, action)[0], base, atol=1e-6)      # future real frames are never seen
    moved = action.clone()
    moved[:, 4] = -1
    changed = run(frames, moved)[0]
    assert torch.allclose(changed[:, :4], base[:, :4], atol=1e-6) and not torch.allclose(changed[:, 4:], base[:, 4:])


# --- training runs -------------------------------------------------------------------------------------------------

def test_all_phases_train_and_chain_on_cached_latents(data, tmp_path):
    root, _ = data
    cfg = tiny_cfg()
    (tmp_path / "dreamer.yaml").write_text(yaml.safe_dump(cfg))
    train("tokenizer", cfg, Windows(root / "train"), tmp_path, steps=3, device=CPU, val_windows=Windows(root / "val"),
          val_every=2, val_batches=1)
    cfg = set_latent_scale(tmp_path, root / "train", CPU, n=8)
    scale = cfg["tokenizer"]["latent_scale"]
    assert scale > 1 and set_latent_scale(tmp_path, root / "val", CPU)["tokenizer"]["latent_scale"] == scale
    w, v = (Windows(root / p, latents=cached_latents(cfg, tmp_path, root / p, CPU)) for p in ("train", "val"))
    assert abs(float(w.sample(16, 4)["z"].std()) - 1) < 0.35  # about unit spread
    for phase in PHASES[1:]:
        train(phase, cfg, w, tmp_path, steps=3, device=CPU, val_windows=v, val_every=2, val_batches=1)
        assert (tmp_path / f"{phase}.pt").exists() and (tmp_path / f"{phase}.ema.pt").exists()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["phase"] for r in rows if r["step"] == 0] == list(PHASES)
    assert all(np.isfinite(v) for r in rows for k, v in r.items() if isinstance(v, float))
    assert {k for r in rows for k in r if k.startswith("val_")} >= {"val_mse", "val_video", "val_policy",
                                                                     "val_reward", "val_value"}
    # The latents belong to their scale and to their pack: neither may change under them.
    (tmp_path / "latents_val.json").write_text(json.dumps({"latent_scale": scale, "frames": 1}))
    with pytest.raises(ValueError):
        cached_latents(cfg, tmp_path, root / "val", CPU)

    tok_cfg, tok, dyn, heads = load_run(tmp_path, CPU)
    assert tok.latent_scale == scale and dyn.tasks == 1
    policy = torch.load(tmp_path / "imagination.pt")["model"]["policy"]
    assert all(torch.equal(v, heads.policy.state_dict()[k]) for k, v in policy.items())  # the improved policy


@pytest.mark.parametrize("phase", ["tokenizer", "dynamics", "imagination"])
def test_resume_equals_an_uninterrupted_run(data, tmp_path, phase):
    """6 updates in one go give exactly the weights of 3 updates, a stop, and a resume to 6 (with a constant
    learning rate: a decaying one depends on the run's planned length)."""
    cfg = tiny_cfg()
    cfg["train"]["schedule"] = "constant"
    w = Windows(data[0] / "train")
    straight, split = tmp_path / "straight", tmp_path / "split"
    for run in (straight, split):
        run.mkdir()
        torch.manual_seed(0)
        for earlier in PHASES[:PHASES.index(phase)]:
            train(earlier, cfg, w, run, steps=2, device=CPU)
    torch.manual_seed(1)
    train(phase, cfg, w, straight, steps=6, device=CPU)
    torch.manual_seed(1)
    train(phase, cfg, w, split, steps=3, device=CPU)
    torch.manual_seed(99)  # whatever the random state is now, the resume restores the saved one
    train(phase, cfg, w, split, steps=6, device=CPU, resume=True)
    flat = lambda d: {k: v for k, v in d.items()} if all(torch.is_tensor(v) for v in d.values()) else \
        {f"{n}.{k}": v for n, sub in d.items() for k, v in sub.items()}
    for name in (phase, f"{phase}.ema"):  # the weights and their running average
        fa, fb = (flat(torch.load(r / f"{name}.pt")["model"]) for r in (straight, split))
        assert fa.keys() == fb.keys() and all(torch.equal(fa[k], fb[k]) for k in fa), name
    assert torch.load(split / f"{phase}.state.pt", weights_only=False)["step"] == 6


def test_until_flat_decays_when_the_held_out_loss_stops_falling_and_resumes_exactly(data, tmp_path):
    """With a gain no loss can make, the first validation sets the best value and the next two (patience) fail: the
    stable part ends at update 6 and the decay takes the run to 6 / (1 - 0.2) = 8 updates, far below the limit."""
    cfg = tiny_cfg()
    cfg["train"].update(schedule="wsd", decay_fraction=0.2, warmup=1, keep_every=3,
                        flat={"patience": 2, "min_gain": 0.99})
    w, v = Windows(data[0] / "train"), Windows(data[0] / "val")
    straight, split = tmp_path / "straight", tmp_path / "split"
    straight.mkdir(), split.mkdir()
    kwargs = dict(steps=100, device=CPU, val_windows=v, val_every=2, val_batches=1, until_flat=True, log_every=1)
    torch.manual_seed(0)
    train("tokenizer", cfg, w, straight, **kwargs)
    state = lambda f: torch.load(f, weights_only=False)
    assert state(straight / "tokenizer.state.pt")["step"] == 8
    stable = state(straight / "tokenizer.state.stable.pt")
    assert stable["step"] == 6 and stable["plan"]["flat"] is False and stable["plan"]["bad"] == 0
    rows = [json.loads(line) for line in (straight / "metrics.jsonl").read_text().splitlines()]
    lr = {r["step"]: r["lr"] for r in rows if "lr" in r}
    full = cfg["train"]["lr"]
    assert sorted(lr) == list(range(8)) and all(lr[i] == full for i in range(6))
    assert lr[6] == pytest.approx(full) and lr[7] == pytest.approx(full / 2)  # linear to 0 at update 8
    # Killed after update 3 and resumed with the same limit: the same weights.
    shutil.copy(straight / "tokenizer.state.3.pt", split / "tokenizer.state.pt")
    torch.manual_seed(99)
    train("tokenizer", cfg, w, split, resume=True, **kwargs)
    a, b = (torch.load(r / "tokenizer.pt")["model"] for r in (straight, split))
    assert all(torch.equal(a[k], b[k]) for k in a)
    # Paused after update 5 (the state is saved at once, the phase's weights are not) and resumed: the same weights.
    paused, calls = tmp_path / "paused", []
    paused.mkdir()
    torch.manual_seed(0)
    with pytest.raises(Paused):
        train("tokenizer", cfg, w, paused, **kwargs, pause=lambda: calls.append(1) or len(calls) >= 5)
    assert state(paused / "tokenizer.state.pt")["step"] == 5 and not (paused / "tokenizer.pt").exists()
    torch.manual_seed(99)
    train("tokenizer", cfg, w, paused, resume=True, **kwargs)
    c = torch.load(paused / "tokenizer.pt")["model"]
    assert all(torch.equal(a[k], c[k]) for k in a)
    # Before min_updates no validation counts: best is set at update 12, flat after 14 and 16, the run ends at 20.
    cfg["train"]["flat"] = {"patience": 2, "min_gain": 0.99, "min_updates": {"tokenizer": 11}}
    late = tmp_path / "late"
    late.mkdir()
    train("tokenizer", cfg, w, late, **kwargs)
    assert state(late / "tokenizer.state.stable.pt")["step"] == 16 and state(late / "tokenizer.state.pt")["step"] == 20
    # A start check no loss can pass stops the run at its update; one that any loss passes does not.
    cfg["train"]["start_check"] = {"tokenizer": {"updates": 4, "term": "mse", "below": 0.0}}
    stuck = tmp_path / "stuck"
    stuck.mkdir()
    with pytest.raises(Stuck):
        train("tokenizer", cfg, w, stuck, **kwargs)
    assert [json.loads(l)["step"] for l in (stuck / "metrics.jsonl").read_text().splitlines()][-1] == 3
    cfg["train"]["start_check"]["tokenizer"]["below"] = 1e9
    # A loss that keeps gaining never stops early: the limit ends the run.
    cfg["train"]["flat"] = {"patience": 2, "min_gain": -1e9}
    limit = tmp_path / "limit"
    limit.mkdir()
    train("tokenizer", cfg, w, limit, **{**kwargs, "steps": 10})
    assert state(limit / "tokenizer.state.pt")["step"] == 10


def test_validation_is_repeatable_and_does_not_change_training(data, tmp_path):
    cfg = tiny_cfg()
    w = Windows(data[0] / "train")
    plain, checked = tmp_path / "plain", tmp_path / "checked"
    for run, val in ((plain, None), (checked, Windows(data[0] / "val", seed=7))):
        run.mkdir()
        torch.manual_seed(0)
        modules = train("tokenizer", cfg, w, run, steps=5, device=CPU, val_windows=val, val_every=2, val_batches=2)
    a, b = (torch.load(r / "tokenizer.pt")["model"] for r in (plain, checked))
    assert all(torch.equal(a[k], b[k]) for k in a)
    rows = [json.loads(line) for line in (checked / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if "val_mse" in r] == [1, 3, 4]
    v = Windows(data[0] / "val", seed=7)
    assert validate("tokenizer", modules, cfg, v, CPU, None, 2) == validate("tokenizer", modules, cfg, v, CPU, None, 2)


def test_learning_rate_schedules():
    cfg = {"train": {"warmup": 10, "schedule": "constant", "decay_fraction": 0.2}}
    assert [lr_factor(cfg, 100, s) for s in (0, 4, 9, 50, 99)] == [0.1, 0.5, 1.0, 1.0, 1.0]
    assert decay_start(cfg, 100) is None
    cfg["train"]["schedule"] = "wsd"
    assert decay_start(cfg, 100) == 80
    f = [lr_factor(cfg, 100, s) for s in range(100)]
    assert f[9:80] == [1.0] * 71 and f[80] == 1.0 and f[90] == 0.5 and abs(f[99] - 0.05) < 1e-9


# --- checks --------------------------------------------------------------------------------------------------------

def test_ball_error_tells_a_drawn_ball_from_a_missing_one():
    real = torch.ones(1, 3, 72, 80, 3) * 0.8
    state = torch.zeros(1, 3, len(STATE))
    for t, (x, y) in enumerate(((40, 60), (100, 80), (300, 20))):  # screen pixels; the third is off screen
        state[0, t, STATE.index("ball_x")], state[0, t, STATE.index("ball_y")] = x, y
        if x < 160:
            real[0, t, y // 2 - 1:y // 2 + 1, x // 2 - 1:x // 2 + 1] = 0.1  # a 2 x 2 dark ball
    assert ball_boxes(state, (72, 80)) == [(27, 34, 17, 24), (37, 44, 47, 54), None]
    missing = torch.ones_like(real) * 0.8
    drawn, erased = ball_error(real, real, state), ball_error(missing, real, state)
    assert drawn["error"] == 0 and drawn["frames"] == 2
    assert abs(erased["error"] - erased["error_if_missing"]) < 1e-6 and erased["error"] > 0.05


def test_checks_write_pictures_and_numbers(data, tmp_path):
    root, _ = data
    cfg = tiny_cfg()
    (tmp_path / "dreamer.yaml").write_text(yaml.safe_dump(cfg))
    train("tokenizer", cfg, Windows(root / "train"), tmp_path, steps=2, device=CPU)
    numbers = tokenizer_check(tmp_path, root / "val", tmp_path / "tok.png", CPU, n=2)
    assert (tmp_path / "tok.png").stat().st_size > 5000
    assert 0 < numbers["mse"] < 1 and numbers["ball_frames"] > 0 and numbers["ball_error_if_missing"] > 0
    cfg = set_latent_scale(tmp_path, root / "train", CPU, n=8)
    w = Windows(root / "train", latents=cached_latents(cfg, tmp_path, root / "train", CPU))
    for phase in ("dynamics", "agent"):
        train(phase, cfg, w, tmp_path, steps=2, device=CPU)
    numbers = dream_check(tmp_path, root / "val", tmp_path / "dream.mp4", CPU, n=3, context=3, horizon=5, batch=2)
    assert (tmp_path / "dream.mp4").stat().st_size > 5000 and (tmp_path / "dream.png").stat().st_size > 5000
    assert len(numbers["dream_mae"]) == len(numbers["still_mae"]) == 5 and numbers["still_mae"][0] >= 0


def test_a_dream_played_step_by_step_equals_the_open_loop_dream():
    """Dream (the dream you can play in) generates what dream() generates for the same buttons and noise."""
    torch.manual_seed(0)
    cfg = tiny_cfg()
    tok, dyn, heads = models(cfg)
    frames = torch.rand(1, 7, 72, 80, 3)
    action, has = torch.ones(1, 7, len(BUTTONS)), torch.ones(1, 7, dtype=torch.bool)
    action[0, 4:, 2] = -1
    torch.manual_seed(1)
    whole, reward = dream(tok, dyn, cfg, frames, action, has, context=3, heads=heads)
    live = Dream(cfg, tok, dyn, heads)
    torch.manual_seed(1)
    first = live.start(tok.encode(frames)[0, :3], action[0, :3], has[0, :3])
    assert torch.allclose(first, whole[0, 2], atol=1e-5)
    for t in range(3, 7):
        frame, r = live.step(action[0, t])
        assert frame.shape == (72, 80, 3) and torch.allclose(frame, whole[0, t], atol=1e-4)
        assert abs(r - float(reward[0, t])) < 1e-4
