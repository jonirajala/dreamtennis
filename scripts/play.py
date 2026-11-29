"""Play Tennis yourself and record it as training data: ./run python scripts/play.py [--name human] [--level 1]

Keys: arrows move, X = A (serve: once to toss, again to hit; swing), Z = B (lob), P pauses, Esc stops and saves.
Every point is saved as it ends, into $DREAMTENNIS_DATA/datasets/<name>/ (sessions are appended), so stopping or a
crash loses nothing but the point being played. When a match ends a new one starts.
"""
import argparse
import time

from dreamtennis.collect import play
from dreamtennis.episode import Dataset
from dreamtennis.game import CONFIG, Tennis
from dreamtennis.paths import DATA
from dreamtennis.window import Window


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="human")
    p.add_argument("--level", type=int, choices=(1, 2, 3, 4), help="computer opponent (default: the config's)")
    p.add_argument("--scale", type=int, default=4, help="window size, times 160 x 144")
    args = p.parse_args()

    game = Tennis()
    data = Dataset(DATA / "datasets" / args.name, CONFIG, game.config_hash)
    before = sum(e["steps"] for e in data.episodes())
    rate = 59.7275 / game.cfg["frame_skip"]
    window = Window(args.scale)
    won = lost = steps = 0
    status = lambda: window.caption(f"You {won} : {lost} Computer   |   recorded now {steps / rate / 60:.1f} min, "
                                    f"in all {(before + steps) / rate / 60:.1f} min   |   P pause, Esc stop")
    status()
    seed = int(time.time())  # every sitting starts a little differently
    for ep in play(game, window, seed, "human", time.strftime("%Y%m%d-%H%M%S"), args.level, on_frame=window.show):
        data.add(ep)
        won, lost, steps = won + (ep["reward"][-1] > 0), lost + (ep["reward"][-1] < 0), steps + len(ep["action"])
        status()
    window.close()
    game.close()
    print(f"points: you {won}, computer {lost}; recorded {steps / rate / 60:.1f} min in this sitting, "
          f"{(before + steps) / rate / 60:.1f} min in {data.path}")


if __name__ == "__main__":
    main()
