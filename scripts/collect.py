"""Record the random player: ./run python scripts/collect.py --name random --steps 100000 [--seed 0] [--level 1]

Its play shows the world model what any buttons do (it mostly loses). Episodes go to
$DREAMTENNIS_DATA/datasets/<name>/; a dataset is made in one go, so the name must be new.
"""
import argparse

from dreamtennis.collect import play
from dreamtennis.episode import Dataset
from dreamtennis.game import CONFIG, Tennis
from dreamtennis.paths import DATA
from dreamtennis.policies import RandomPlayer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--level", type=int, choices=(1, 2, 3, 4))
    args = p.parse_args()
    out = DATA / "datasets" / args.name
    if out.exists():
        raise SystemExit(f"{out} exists")
    game = Tennis()
    data = Dataset(out, CONFIG, game.config_hash)
    for ep in play(game, RandomPlayer(game.cfg["random"]), args.seed, "random", f"random-{args.seed}", args.level,
                   steps=args.steps):
        data.add(ep)
    game.close()
    print(out, len(data.episodes()), "points", sum(e["steps"] for e in data.episodes()), "steps")


if __name__ == "__main__":
    main()
