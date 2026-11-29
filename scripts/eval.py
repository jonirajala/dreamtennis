"""Let the trained agent play the real game: ./run python scripts/eval.py --run <name> [--points 200] [--level 1]

Plays `--points` points (new matches as needed) with the run's latest policy (after the agent phase: imitation;
after the imagination phase: improved in dreams). Writes checks/eval_<run>.json (points won and lost) and
checks/eval_<run>.mp4 (the first `--show` points as the console showed them); the episodes go to
$DREAMTENNIS_DATA/datasets/eval_<run> (replaced each time).
"""
import argparse
import json
import shutil

import imageio
import numpy as np
import torch

from dreamtennis.agent import ModelPolicy
from dreamtennis.collect import play
from dreamtennis.episode import Dataset
from dreamtennis.evaluate import load_run
from dreamtennis.game import CONFIG, Tennis
from dreamtennis.paths import CHECKS, DATA


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--points", type=int, default=200)
    p.add_argument("--level", type=int, choices=(1, 2, 3, 4))
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--greedy", action="store_true", help="always the likeliest button states instead of sampling")
    p.add_argument("--show", type=int, default=20, help="points in the video")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg, tok, dyn, heads = load_run(DATA / "runs" / args.run, device)
    if heads is None:
        raise SystemExit("the run has no agent phase yet")
    game = Tennis()
    out = DATA / "datasets" / f"eval_{args.run}"
    if out.exists():
        shutil.rmtree(out)
    data = Dataset(out, CONFIG, game.config_hash)
    CHECKS.mkdir(exist_ok=True)
    big = lambda x: np.kron(x, np.ones((3, 3, 1), np.uint8))
    with imageio.get_writer(CHECKS / f"eval_{args.run}.mp4", fps=60, macro_block_size=1) as video:
        film = lambda screen: video.append_data(big(screen)) if len(data.episodes()) < args.show else None
        for ep in play(game, ModelPolicy(cfg, tok, dyn, heads, device, args.greedy), args.seed, "agent",
                       f"eval-{args.run}", args.level, points=args.points, on_frame=film):
            data.add(ep)
    game.close()
    last = [e["reward"] for e in data.episodes()]
    won, lost = sum(r > 0 for r in last), sum(r < 0 for r in last)
    result = {"run": args.run, "level": game.level, "greedy": args.greedy, "points": len(last), "won": won,
              "lost": lost, "cut": len(last) - won - lost, "share_won": round(won / max(won + lost, 1), 3)}
    (CHECKS / f"eval_{args.run}.json").write_text(json.dumps(result, indent=1))
    print(result)
    print(CHECKS / f"eval_{args.run}.mp4")


if __name__ == "__main__":
    main()
