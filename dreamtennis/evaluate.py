"""What the model sees and imagines, for held-out play: tokenizer reconstructions and open-loop dreams, as numbers
and as pictures and videos a human can judge."""
import imageio
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from dreamtennis.agent import AgentHeads, build_dynamics, build_tokenizer
from dreamtennis.data import Windows
from dreamtennis.dynamics import Generator
from dreamtennis.game import STATE
from dreamtennis.train import cached_latents

BALL = [STATE.index("ball_x"), STATE.index("ball_y")]
RATE = 20  # steps per second, for videos


@torch.no_grad()
def reconstruct(tokenizer, frames):
    """frames (B, T, H, W, C) in [0, 1] -> the tokenizer's reconstruction (no patch dropout)."""
    return tokenizer.decode(tokenizer.encode(frames)).clamp(0, 1)


@torch.no_grad()
def dream(tokenizer, dynamics, cfg, frames, action_in, has_action, context, heads=None, z=None):
    """Encode the first `context` real frames, then let the dynamics model generate the rest of the window from the
    recorded actions alone (open loop), and decode. Returns decoded frames (B, T, H, W, C) whose first `context`
    frames are reconstructions, and, with `heads`, the predicted reward on arriving at each frame (B, T; zero before
    frame context - 1)."""
    d = cfg["dynamics"]
    gen = Generator(dynamics, d["sample_steps"], d["ctx_noise"])
    z = tokenizer.encode(frames) if z is None else z  # z: cached latents, each frame encoded with its sequence's
    B, T = z.shape[:2]                                 # history, as the dynamics trained on
    task = torch.zeros(B, dtype=torch.long, device=z.device) if dynamics.tasks else None
    cache, zs, hs = gen.start(), [], []
    for t in range(T):
        a, has = action_in[:, t], has_action[:, t]
        new = z[:, t] if t < context else gen.imagine(cache, a, has, task, z[:, t].shape)
        hs.append(gen.observe(cache, new, a, has, task))
        zs.append(new)
    out = tokenizer.decode(torch.stack(zs, 1)).clamp(0, 1)
    if heads is None:
        return out, None
    pred = heads.twohot.mean(heads.reward(torch.stack(hs, 1))[:, :, 0])
    pred[:, :context - 1] = 0
    return out, pred


def load_run(run, device):
    """The latest trained phase of a run: (cfg, tokenizer, dynamics or None, heads or None), in eval mode. After
    phase 3 the heads carry the imagination-trained policy."""
    cfg = yaml.safe_load((run / "dreamer.yaml").read_text())
    load = lambda f: torch.load(run / f, map_location=device)["model"]
    tok = build_tokenizer(cfg)
    tok.load_state_dict(load("tokenizer.pt"))
    dyn = heads = None
    if (run / "agent.pt").exists():
        dyn, heads = build_dynamics(cfg, cfg["agent"]["tasks"]), AgentHeads(cfg)
        dyn.load_state_dict(load("agent.pt")["dynamics"])
        heads.load_state_dict(load("agent.pt")["heads"])
        if (run / "imagination.pt").exists():
            heads.policy.load_state_dict(load("imagination.pt")["policy"])
        heads = heads.to(device).eval()
    elif (run / "dynamics.pt").exists():
        dyn = build_dynamics(cfg)
        dyn.load_state_dict(load("dynamics.pt"))
    return cfg, tok.to(device).eval(), (dyn.to(device).eval() if dyn is not None else None), heads


def ball_boxes(state, shape, half=3):
    """For each frame's state (..., 14): the (y0, y1, x0, x1) box of `half` model pixels around the ball in a frame
    of `shape`, or None when the ball is not on screen. The model's frames are the screen at half size."""
    H, W = shape
    x, y = (state[..., BALL] / 2).round().long().unbind(-1)
    on = (x >= half) & (x < W - half) & (y >= half) & (y < H - half)
    return [(int(b - half), int(b + half + 1), int(a - half), int(a + half + 1)) if o else None
            for a, b, o in zip(x.flatten(), y.flatten(), on.flatten())]


def ball_error(pred, real, state):
    """Mean absolute error of `pred` against `real` (..., H, W, C) inside the ball's box, over the frames that show
    the ball; and the same for a frame without the ball (the box filled with its border's median). A model that
    draws the ball scores far below that second number; one that leaves it out scores about the same."""
    p, r = pred.flatten(0, -4), real.flatten(0, -4)
    errs, blank = [], []
    for i, box in enumerate(ball_boxes(state, real.shape[-3:-1])):
        if box is None:
            continue
        y0, y1, x0, x1 = box
        crop = r[i, y0:y1, x0:x1]
        errs.append(float((p[i, y0:y1, x0:x1] - crop).abs().mean()))
        border = torch.cat([crop[0].flatten(), crop[-1].flatten(), crop[:, 0].flatten(), crop[:, -1].flatten()])
        blank.append(float((border.median() - crop).abs().mean()))
    return {"error": float(np.mean(errs)), "error_if_missing": float(np.mean(blank)), "frames": len(errs)}


def tile(frame, scale=4, label=None):
    """A model frame (H, W, C) in [0, 1] as an enlarged uint8 picture, with a text label."""
    img = Image.fromarray((frame.clamp(0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy())
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    if label:
        ImageDraw.Draw(img).text((4, 3), label, fill=(255, 0, 0))
    return np.asarray(img)


@torch.no_grad()
def tokenizer_check(run, pack, out_png, device, n=8, seed=0):
    """Reconstructions of held-out frames: out_png shows, per window, a real frame, its reconstruction and the ball's
    surroundings enlarged (real left, reconstruction right). Returns the numbers: pixel error over n * 16 frames
    and the error at the ball (ball_error)."""
    cfg, tok, _, _ = load_run(run, device)
    batch = Windows(pack, seed=seed).sample(n, cfg["tokenizer"]["context"], device)
    with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
        recon = reconstruct(tok, batch["frames"]).float()
    real = batch["frames"]
    rows = []
    for i in range(n):
        boxes = ball_boxes(batch["state"][i], real.shape[2:4], half=6)
        t = next((t for t in reversed(range(len(boxes))) if boxes[t] is not None), len(boxes) - 1)
        y0, y1, x0, x1 = boxes[t] or (0, 13, 0, 13)
        zoom = lambda x: tile(x[i, t, y0:y1, x0:x1], scale=288 // 13)[:288, :288]
        pad = lambda a: np.pad(a, ((0, 288 - a.shape[0]), (0, 288 - a.shape[1]), (0, 0)))
        rows.append(np.concatenate([tile(real[i, t], label="real"), tile(recon[i, t], label="reconstruction"),
                                    pad(zoom(real)), pad(zoom(recon))], 1))
    Image.fromarray(np.concatenate(rows)).save(out_png)
    return {"mae": float((recon - real).abs().mean()), "mse": float((recon - real).pow(2).mean()),
            **{f"ball_{k}": v for k, v in ball_error(recon, real, batch["state"]).items()}}


@torch.no_grad()
def dream_check(run, pack, out_mp4, device, n=8, context=8, horizon=56, seed=0, batch=8):
    """Open-loop dreams of held-out windows: the model sees `context` real frames, then imagines `horizon` more from
    the recorded buttons alone. out_mp4 shows real (top) against dream (bottom) for the first 8 windows, with the
    reward the model predicts; a .png beside it shows every 8th frame. Returns, per imagined step and averaged over n
    windows, the dream's pixel error against the real frame, the same for repeating the last real frame, and the
    error at the ball (ball_error)."""
    cfg, tok, dyn, heads = load_run(run, device)
    windows = Windows(pack, seed=seed, latents=cached_latents(cfg, run, pack, device), with_frames=True)
    reals, dreams, rewards, preds, states = [], [], [], [], []
    for start in range(0, n, batch):
        b = windows.sample(min(batch, n - start), context + horizon, device)
        with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
            d, r = dream(tok, dyn, cfg, b["frames"], b["action_in"], b["has_action"], context, heads, z=b["z"])
        reals.append(b["frames"].cpu())
        dreams.append(d.float().cpu())
        states.append(b["state"].cpu())
        rewards.append(b["reward_in"].cpu())
        preds.append(torch.zeros_like(rewards[-1]) if r is None else r.float().cpu())
    real, dreamed, state = torch.cat(reals), torch.cat(dreams), torch.cat(states)
    reward, pred = torch.cat(rewards), torch.cat(preds)
    shown = min(n, 8)

    def picture(t):
        top = [tile(real[i, t], 3, f"real {t}" + (f"  reward {reward[i, t]:+.0f}" if reward[i, t] else ""))
               for i in range(shown)]
        kind = "seen" if t < context else "dream"
        low = [tile(dreamed[i, t], 3, f"{kind} {t}" + (f"  predicts {pred[i, t]:+.2f}" if abs(pred[i, t]) > 0.1
                                                         else "")) for i in range(shown)]
        return np.concatenate([np.concatenate(top, 1), np.concatenate(low, 1)])

    with imageio.get_writer(out_mp4, fps=RATE, macro_block_size=1) as video:
        for t in range(context + horizon):
            video.append_data(picture(t))
    sheet = [picture(t)[:, :4 * 240] for t in range(0, context + horizon, 8)]
    Image.fromarray(np.concatenate(sheet)).save(out_mp4.with_suffix(".png"))
    err = lambda x: (x[:, context:] - real[:, context:]).abs().mean((0, 2, 3, 4))
    still = real[:, context - 1:context].expand_as(real)
    return {"dream_mae": err(dreamed).tolist(), "still_mae": err(still).tolist(),
            **{f"ball_{k}": v for k, v in ball_error(dreamed[:, context:], real[:, context:],
                                                     state[:, context:]).items()}}


class Dream:
    """A game played inside the world model: it starts from real frames and then every frame is imagined from the
    buttons it is given, one step at a time (scripts/dream.py puts it in a window)."""

    def __init__(self, cfg, tokenizer, dynamics, heads=None):
        d = cfg["dynamics"]
        self.tok, self.heads, self.gen = tokenizer, heads, Generator(dynamics, d["sample_steps"], d["ctx_noise"])
        self.task = torch.zeros(1, dtype=torch.long) if dynamics.tasks else None
        # A decoded frame depends on this many frames, itself included: each of the decoder's time layers looks
        # context - 1 frames back.
        self.reach = (tokenizer.context - 1) * sum(b.time for b in tokenizer.decoder.blocks) + 1

    @torch.no_grad()
    def start(self, z, action_in, has_action):
        """Real context: latents z (C, latents, latent_dim) with the buttons that led to each frame."""
        self.device = z.device
        self.task = None if self.task is None else self.task.to(z.device)
        self.cache, self.recent = self.gen.start(), []
        for t in range(len(z)):
            self._observe(z[t:t + 1], action_in[t:t + 1], has_action[t:t + 1])
        return self.frame()

    def _observe(self, z, action, has_action):
        h = self.gen.observe(self.cache, z, action, has_action, self.task)
        self.recent = (self.recent + [z])[-self.reach:]
        return h

    @torch.no_grad()
    def step(self, action):
        """Imagine the frame the buttons (6,) lead to. Returns it, (H, W, 3) in [0, 1], and the reward the model
        predicts for arriving there (None without heads)."""
        action = torch.as_tensor(action, dtype=torch.float32, device=self.device)[None]
        taken = torch.ones(1, dtype=torch.bool, device=self.device)
        z = self.gen.imagine(self.cache, action, taken, self.task, shape=self.recent[-1].shape)
        h = self._observe(z, action, taken)
        reward = None if self.heads is None else float(self.heads.twohot.mean(self.heads.reward(h)[:, 0]))
        return self.frame(), reward

    @torch.no_grad()
    def frame(self):
        """The newest frame, decoded with the frames before it that it depends on."""
        return self.tok.decode(torch.stack(self.recent, 1))[0, -1].clamp(0, 1).float()
