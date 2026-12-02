"""Playing the game with a policy and cutting what happens into episodes, one per point; replaying an episode.

A policy has reset(seed) and act(obs) -> the buttons to hold, (6,) of +1 / -1, or None to stop playing (the human
closed the window)."""
from importlib.metadata import version

import numpy as np

PYBOY = version("pyboy")  # saved states belong to the emulator version that made them


def play(game, policy, seed, source, session, level=None, points=None, steps=None, on_frame=None):
    """Play matches from reset `seed` on (seed + 1 for the next match, ...) and yield an episode per point, until
    `points` episodes or at least `steps` steps are played or the policy stops. A point still open after the
    config's max_point_steps, or when playing stops, is yielded as a cut episode without a reward."""
    obs, match, index, count, total = game.reset(seed, level), 0, 0, 0, 0
    policy.reset(seed)
    while True:
        ep = {"start": game.save(), "frames": [obs["frame"]], "state": [obs["state"]], "action": [], "reward": []}
        stop = over = False
        while True:
            action = policy.act(obs)
            if action is None:
                stop = True
                break
            obs, info = game.step(action, on_frame)
            ep["frames"].append(obs["frame"])
            ep["state"].append(obs["state"])
            ep["action"].append(info["action"])
            ep["reward"].append(info["reward"])
            over = info["match_over"]
            if info["reward"] or len(ep["action"]) >= game.cfg["max_point_steps"]:
                break
        if ep["action"]:
            ep = {**ep, **{k: np.stack(ep[k]) for k in ("frames", "state", "action")},
                  "reward": np.array(ep["reward"], np.int8)}
            ep["meta"] = {"source": source, "session": session, "match": match, "index": index,
                          "level": game.level, "seed": seed + match, "cut": not ep["reward"][-1],
                          "config_hash": game.config_hash, "pyboy": PYBOY,
                          "frame_skip": game.cfg["frame_skip"]}
            index, count, total = index + 1, count + 1, total + len(ep["action"])
            yield ep
        if stop or (points is not None and count >= points) or (steps is not None and total >= steps):
            return
        if over:  # the next match: a fresh console, and the policy forgets the old one
            match, index = match + 1, 0
            obs = game.reset(seed + match, level)
            policy.reset(seed + match)


def replay(game, ep):
    """Run the episode's actions again from its start. Returns what differs from the recording (empty: bit-exact)."""
    game.load(ep["start"])
    frames, states, rewards = [game.frame()], [game.state()], []
    for action in ep["action"]:
        obs, info = game.step(action)
        frames.append(obs["frame"])
        states.append(obs["state"])
        rewards.append(info["reward"])
    got = {"frames": np.stack(frames), "state": np.stack(states), "reward": np.array(rewards, np.int8)}
    return [k for k in got if not np.array_equal(got[k], ep[k])]
