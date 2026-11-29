"""Training data: datasets packed into flat per-frame arrays, and random windows sampled from them.

The episodes of one match follow each other without a gap, so a pack joins them into one sequence per match (the
frame two points share is kept once) and windows may run across points, as the model will see the game when it plays.
Per frame t of a sequence (frames 0 .. T):
  frames[t]     the screen, (72, 80) uint8 grey
  action_in[t]  the buttons that led to frame t, +1 / -1 (zeros, has_action False, at t = 0)
  reward_in[t]  the reward received on arriving at frame t (0 at t = 0)
  demo[t]       the sequence is a human's play
  imitate[t]    the policy may imitate the action taken at frame t: a human's
  state[t]      dreamtennis.game.STATE, for checks only; never model input
Windows never cross sequences.
"""
import json
import queue
import shutil
import threading

import numpy as np
import torch

from dreamtennis import episode as episode_io

ARRAYS = ("frames", "action_in", "has_action", "reward_in", "demo", "imitate", "state")


def sequences(dataset_dirs, part=None, val_every=10):
    """The datasets' episodes as lists of (dir, manifest entry) that follow each other in one match.
    part: None for every episode, or "train" / "val": every `val_every`-th episode (counted over all datasets) is
    held out for validation, and a sequence then ends where a held-out episode is skipped."""
    out, last, i = [], None, 0
    for d in dataset_dirs:
        for e in json.loads((d / "manifest.json").read_text())["episodes"]:
            held_out = i % val_every == val_every - 1
            i += 1
            if part is not None and held_out != (part == "val"):
                continue  # the episode after it does not follow the one before it: a new sequence starts
            key = (d, e["session"], e["match"], e["index"])
            if last is not None and key == (*last[:3], last[3] + 1):
                out[-1].append((d, e))
            else:
                out.append([(d, e)])
            last = key
    return out


def pack(dataset_dirs, out, part=None, val_every=10):
    """Write the datasets' sequences into out/{ARRAYS}.npy + episodes.npy (start and length of each sequence). All
    datasets must come from the same game config and cartridge; the config is copied to out/config.yaml."""
    if len({json.loads((d / "manifest.json").read_text())["config_hash"] for d in dataset_dirs}) != 1:
        raise ValueError("datasets were recorded with different game configs or cartridges")
    seqs = sequences(dataset_dirs, part, val_every)
    lengths = [sum(e["steps"] for _, e in seq) + 1 for seq in seqs]  # frames per sequence
    N = sum(lengths)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(dataset_dirs[0] / "config.yaml", out / "config.yaml")
    first = episode_io.load(seqs[0][0][0] / seqs[0][0][1]["file"])
    arrays = {
        "frames": np.lib.format.open_memmap(out / "frames.npy", "w+", np.uint8, (N, *first["frames"].shape[1:])),
        "action_in": np.zeros((N, first["action"].shape[1]), np.float32),
        "has_action": np.zeros(N, bool),
        "reward_in": np.zeros(N, np.float32),
        "demo": np.zeros(N, bool),
        "imitate": np.zeros(N, bool),
        "state": np.zeros((N, first["state"].shape[1]), np.float32),
    }
    starts = np.cumsum([0, *lengths[:-1]])
    for seq, s in zip(seqs, starts):
        for d, e in seq:
            ep = episode_io.load(d / e["file"])
            n, human = len(ep["action"]), ep["meta"]["source"] == "human"
            arrays["frames"][s:s + n + 1] = ep["frames"]  # its first frame is the previous episode's last
            arrays["state"][s:s + n + 1] = ep["state"]
            arrays["action_in"][s + 1:s + n + 1] = ep["action"]
            arrays["has_action"][s + 1:s + n + 1] = True
            arrays["reward_in"][s + 1:s + n + 1] = ep["reward"]
            arrays["demo"][s:s + n + 1] = human
            arrays["imitate"][s:s + n] = human  # the action taken at frame t; none at the sequence's last frame
            s += n
    arrays["frames"].flush()
    for k in ARRAYS[1:]:
        np.save(out / f"{k}.npy", arrays[k])
    np.save(out / "episodes.npy", np.stack([starts, lengths], 1))
    sources = sorted({e["source"] for seq in seqs for _, e in seq})
    meta = {"frames": int(N), "sequences": len(seqs), "points": sum(len(seq) for seq in seqs),
            "frames_by_source": {src: int(sum(e["steps"] for seq in seqs for _, e in seq if e["source"] == src))
                                 for src in sources}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def time_layers(tokenizer):
    return sum(block.time for block in tokenizer.encoder.blocks)


@torch.no_grad()
def encode_pack(tokenizer, pack_dir, out, device, chunk=256):
    """The latents of every frame of a pack, for the phases after the tokenizer (frozen by then): each frame encoded
    with its own sequence's history (the sliding window), as the policy encodes frames when it plays, so training
    sees the latents that inference will. Saved to `out` as bf16 bit patterns (int16, N x latents x latent_dim):
    exactly the values encoding under autocast gives.
    Sequences are long, so they are encoded `chunk` frames at a time, each chunk preceded by the frames its first
    frame can depend on: a time layer looks context - 1 frames back, and there are time_layers() of them."""
    frames = np.load(pack_dir / "frames.npy", mmap_mode="r")
    reach = (tokenizer.context - 1) * time_layers(tokenizer)
    tmp = out.with_suffix(".tmp.npy")
    z_all = np.lib.format.open_memmap(tmp, "w+", np.int16, (len(frames), tokenizer.latents, tokenizer.latent_dim))
    for s, n in np.load(pack_dir / "episodes.npy"):
        for a in range(0, n, chunk):
            lead = min(a, reach)
            x = torch.from_numpy(np.array(frames[s + a - lead:s + min(a + chunk, n)])).to(device)
            with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                z = tokenizer.encode(to_rgb(x)[None])[0, lead:]
            z_all[s + a:s + a + len(z)] = z.to(torch.bfloat16).view(torch.int16).cpu().numpy()
    z_all.flush()
    del z_all
    tmp.rename(out)  # only a finished file has the final name


def to_rgb(frames):
    """Grey uint8 frames (..., H, W) -> float in [0, 1] with three equal channels (..., H, W, 3): the tokenizer and
    its perceptual loss take colour images."""
    return (frames.float() / 255)[..., None].expand(*frames.shape, 3)


class Windows:
    """Random length-T windows from a pack (frames memory-mapped). With `latents` (encode_pack's file), batches
    carry the cached latents `z` instead of frames (both with `with_frames`: evaluation)."""

    def __init__(self, pack_dir, seed=0, latents=None, with_frames=False):
        self.a = {k: np.load(pack_dir / f"{k}.npy", mmap_mode="r" if k == "frames" else None) for k in ARRAYS
                  if not (latents and k == "frames" and not with_frames)}
        if latents:
            self.a["z"] = np.load(latents, mmap_mode="r")
        self.episodes = np.load(pack_dir / "episodes.npy")
        self.seed, self.rng = seed, np.random.default_rng(seed)

    def sample(self, B, T, device="cpu"):
        """Returns tensors of shape (B, T, ...): frames (float in [0, 1], three channels) or z (the cached latents),
        action_in, has_action, reward_in, demo, imitate, state, and action_out[t] = the action taken from frame t,
        valid (action_valid) unless t is a sequence's last frame; and episode and begin (B,), each window's
        sequence and the index of its first frame in the pack."""
        return to_device(self.sample_cpu(B, T), device)

    def sample_cpu(self, B, T, step=None):
        """Like sample(), but frames stay uint8 grey and everything stays on the CPU (for the prefetch thread).
        With `step`, the batch depends only on (seed, step), so a resumed run sees the same batches."""
        rng = self.rng if step is None else np.random.default_rng([self.seed, step])
        starts, lengths = self.episodes[:, 0], self.episodes[:, 1]
        n_windows = np.maximum(lengths - T + 1, 0)
        ep = rng.choice(len(starts), B, p=n_windows / n_windows.sum())  # uniform over all windows
        begin = starts[ep] + (rng.random(B) * n_windows[ep]).astype(int)
        idx = begin[:, None] + np.arange(T)
        end = (starts[ep] + lengths[ep])[:, None]  # one past the sequence's last frame
        nxt = np.minimum(idx + 1, end - 1)
        batch = {k: torch.from_numpy(np.ascontiguousarray(v[idx])) for k, v in self.a.items()}
        batch["action_out"] = torch.from_numpy(self.a["action_in"][nxt])
        batch["action_valid"] = torch.from_numpy(idx + 1 < end)
        batch["episode"], batch["begin"] = torch.from_numpy(ep), torch.from_numpy(begin)
        return batch


def to_device(batch, device):
    """Move a CPU batch to the device; frames travel as uint8 grey and become float RGB in [0, 1] there."""
    out = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    if "frames" in out:
        out["frames"] = to_rgb(out["frames"])
    if "z" in out:
        out["z"] = out["z"].view(torch.bfloat16).float()  # exact: every bf16 value is a float32 value
    return out


class Prefetch:
    """Samples the next batches in a background thread while the GPU trains. schedule: [(step, length), ...]."""

    def __init__(self, windows, B, schedule, device, depth=3):
        self.device, self.q, self.n = device, queue.Queue(depth), len(schedule)
        pin = device.type == "cuda"
        fetch = lambda step, T: {k: v.pin_memory() if pin else v for k, v in windows.sample_cpu(B, T, step).items()}

        def work():
            try:
                for step, T in schedule:
                    self.q.put(fetch(step, T))
            except Exception as e:  # hand the error to the training loop instead of leaving it waiting forever
                self.q.put(e)

        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()

    def __iter__(self):
        for _ in range(self.n):
            item = self.q.get()
            if isinstance(item, Exception):
                raise item
            yield to_device(item, self.device)
