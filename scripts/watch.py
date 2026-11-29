"""Watch the trained agent play, live: ./run python scripts/watch.py --run <name> [--level 1] [--greedy]

P pauses, Esc stops. Nothing is recorded.
"""
import argparse
import time

import torch

from dreamtennis.agent import ModelPolicy
from dreamtennis.collect import play
from dreamtennis.evaluate import load_run
from dreamtennis.game import Tennis
from dreamtennis.paths import DATA
from dreamtennis.window import Window


class Watched:
    """A policy that stops when its window is closed and waits while it is paused."""

    def __init__(self, policy, window):
        self.policy, self.window, self.reset = policy, window, policy.reset

    def act(self, obs):
        return None if self.window.act(obs) is None else self.policy.act(obs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--level", type=int, choices=(1, 2, 3, 4))
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--scale", type=int, default=4)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, tok, dyn, heads = load_run(DATA / "runs" / args.run, device)
    if heads is None:
        raise SystemExit("the run has no agent phase yet")
    game, window = Tennis(), Window(args.scale)
    won = lost = 0
    window.caption(f"{args.run} plays   |   P pause, Esc stop")
    policy = Watched(ModelPolicy(cfg, tok, dyn, heads, device, args.greedy), window)
    for ep in play(game, policy, int(time.time()), "agent", "watch", args.level, on_frame=window.show):
        won, lost = won + (ep["reward"][-1] > 0), lost + (ep["reward"][-1] < 0)
        window.caption(f"{args.run} {won} : {lost} Computer   |   P pause, Esc stop")
    window.close()
    game.close()
    print(f"points: {args.run} {won}, computer {lost}")


if __name__ == "__main__":
    main()
