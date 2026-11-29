"""One point of tennis on disk (.npz), and a dataset's list of them (manifest.json).

An episode runs from the frame after the previous point was decided to the frame that decides its own, so the
episodes of a match follow each other without a gap: the last frame of one is the first frame of the next.
  frames  (T + 1, 72, 80) uint8   what the model sees (dreamtennis.game.Tennis.frame)
  action  (T, 6) int8             buttons held from frame t to t + 1, +1 pressed / -1 released
  reward  (T,) int8               +1 / -1 on arriving at frame t + 1: the player / the computer won the point
  state   (T + 1, 14) float32     dreamtennis.game.STATE, read from the console's memory
  start   bytes                   the console at frame 0: replaying the actions from it gives the same frames
                                  (dreamtennis.collect.replay)
  meta    source (human, random or agent), session and match (episodes of one match of one session are consecutive
          by index), level, seed, cut (ended without a decided point), config_hash, pyboy, frame_skip
"""
import json

import numpy as np

from dreamtennis.game import BUTTONS, STATE

SHAPES = {"frames": (np.uint8, (72, 80)), "action": (np.int8, (len(BUTTONS),)), "reward": (np.int8, ()),
          "state": (np.float32, (len(STATE),))}
META = ("source", "session", "match", "index", "level", "seed", "cut", "config_hash", "pyboy", "frame_skip")


def validate(ep):
    T = len(ep["action"])
    if T < 1:
        raise ValueError("an episode needs at least one step")
    missing = [k for k in META if k not in ep["meta"]]
    if missing:
        raise ValueError(f"meta lacks {missing}")
    for k, (dtype, shape) in SHAPES.items():
        n = T + 1 if k in ("frames", "state") else T
        if ep[k].dtype != dtype or ep[k].shape != (n, *shape):
            raise ValueError(f"{k}: {ep[k].dtype} {ep[k].shape}, expected {np.dtype(dtype)} {(n, *shape)}")
    if not np.isin(ep["action"], (-1, 1)).all() or not np.isin(ep["reward"], (-1, 0, 1)).all():
        raise ValueError("actions must be +1 / -1 and rewards +1 / 0 / -1")
    if ep["reward"][:-1].any() or bool(ep["reward"][-1]) == ep["meta"]["cut"]:
        raise ValueError("an episode ends with the point's reward, or is cut and has none")
    if not isinstance(ep["start"], bytes):
        raise ValueError("start must be bytes")


def save(path, ep):
    validate(ep)
    np.savez_compressed(path, **{k: ep[k] for k in SHAPES}, start=np.frombuffer(ep["start"], np.uint8),
                        meta=json.dumps(ep["meta"]))


def load(path):
    with np.load(path) as z:
        ep = {k: z[k] for k in SHAPES}
        ep["start"], ep["meta"] = z["start"].tobytes(), json.loads(str(z["meta"]))
    validate(ep)
    return ep


class Dataset:
    """A directory of episodes, ep_000000.npz onwards, in the order they were played. manifest.json lists them with
    what packing needs (steps, source, session, match, index), and is rewritten after every episode, so a crash
    loses at most the point being played. Sessions are appended: a dataset grows over many sittings."""

    def __init__(self, path, config_path=None, config_hash=None):
        self.path, self.file = path, path / "manifest.json"
        if self.file.exists():
            self.manifest = json.loads(self.file.read_text())
            if config_hash is not None and self.manifest["config_hash"] != config_hash:
                raise ValueError(f"{path} was recorded with another game config or cartridge")
        else:
            path.mkdir(parents=True, exist_ok=True)
            (path / "config.yaml").write_bytes(open(config_path, "rb").read())
            self.manifest = {"config_hash": config_hash, "episodes": []}

    def add(self, ep):
        name = f"ep_{len(self.manifest['episodes']):06d}.npz"
        save(self.path / name, ep)
        m = ep["meta"]
        self.manifest["episodes"].append({"file": name, "steps": len(ep["action"]), "reward": int(ep["reward"][-1]),
                                          **{k: m[k] for k in ("source", "session", "match", "index")}})
        tmp = self.file.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.manifest))
        tmp.rename(self.file)

    def episodes(self):
        return self.manifest["episodes"]

    def load(self, i):
        return load(self.path / self.manifest["episodes"][i]["file"])
