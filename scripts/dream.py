"""Play inside the world model's dream: ./run python scripts/dream.py --run <name> --pack <pack>

The window starts from a moment of held-out real play (<pack>_val) and from then on every frame is imagined by the
model from your buttons; the real game is not running. Keys as in play.py (arrows, X = A, Z = B); R starts again
from another real moment, P pauses, Esc stops. Needs the dynamics phase; after the agent phase the title also shows
the reward the model predicts.
"""
import argparse

import numpy as np
import pygame
import torch

from dreamtennis.data import Windows
from dreamtennis.evaluate import Dream, load_run
from dreamtennis.paths import DATA
from dreamtennis.train import cached_latents
from dreamtennis.window import Window


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run, val = DATA / "runs" / args.run, DATA / "packs" / (args.pack + "_val")
    cfg, tok, dyn, heads = load_run(run, device)
    if dyn is None:
        raise SystemExit("the run has no dynamics phase yet")
    windows = Windows(val, seed=args.seed, latents=cached_latents(cfg, run, val, device))
    dream, window = Dream(cfg, tok, dyn, heads), Window(args.scale)
    amp = lambda: torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda")

    def show(frame):  # a model frame, doubled to the console's size, for one step (three console frames)
        big = np.kron((frame * 255).byte().cpu().numpy(), np.ones((2, 2, 1), np.uint8))
        for _ in range(3):
            window.show(big)

    def restart():
        b = windows.sample(1, cfg["dynamics"]["context"], device)
        with amp():
            show(dream.start(b["z"][0], b["action_in"][0], b["has_action"][0]))
        window.caption("dreaming   |   R another start, P pause, Esc stop")

    restart()
    while True:
        buttons = window.act(None)
        if buttons is None:
            break
        if pygame.key.get_pressed()[pygame.K_r]:
            restart()
            continue
        with amp():
            frame, reward = dream.step(buttons)
        show(frame)
        if reward is not None and abs(reward) > 0.3:
            window.caption(f"dreaming   |   the model predicts reward {reward:+.1f}   |   R another start, Esc stop")
    window.close()


if __name__ == "__main__":
    main()
