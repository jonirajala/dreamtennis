"""Describe datasets before training: ./run python scripts/report.py human random [--name train]

Replays every episode from its saved start (it must give the recorded frames, bit for bit), then writes
checks/report_<name>.png and .json, and checks/episodes_<name>.mp4: `--show` points of each dataset as the console
showed them (replayed at full size), for watching.
"""
import argparse
import json

import imageio
import numpy as np

from dreamtennis.collect import replay
from dreamtennis.episode import Dataset
from dreamtennis.game import Tennis
from dreamtennis.paths import CHECKS, DATA
from dreamtennis.report import draw, measure


def main():
    p = argparse.ArgumentParser()
    p.add_argument("datasets", nargs="+")
    p.add_argument("--name")
    p.add_argument("--show", type=int, default=10, help="points per dataset in the video")
    args = p.parse_args()
    name = args.name or "_".join(args.datasets)
    dirs = [DATA / "datasets" / d for d in args.datasets]
    game = Tennis()
    CHECKS.mkdir(exist_ok=True)
    bad = []
    with imageio.get_writer(CHECKS / f"episodes_{name}.mp4", fps=60, macro_block_size=1) as video:
        for d in map(Dataset, dirs):
            if d.manifest["config_hash"] != game.config_hash:
                raise SystemExit(f"{d.path} was recorded with another game config or cartridge")
            n = len(d.episodes())
            show = set(np.linspace(0, n - 1, min(args.show, n)).astype(int).tolist())
            for i in range(n):
                ep = d.load(i)
                wrong = replay(game, ep)
                if wrong:
                    bad.append((d.path.name, i, wrong))
                if i in show:  # once more, for the video: every emulator frame, three times enlarged
                    game.load(ep["start"])
                    big = lambda x: np.kron(x, np.ones((3, 3, 1), np.uint8))
                    for action in ep["action"]:
                        game.step(action, on_frame=lambda screen: video.append_data(big(screen)))
    metrics, arrays = measure(dirs)
    metrics["replay"] = {"episodes": sum(len(Dataset(d).episodes()) for d in dirs), "mismatches": bad}
    draw({k: v for k, v in metrics.items() if k != "replay"}, arrays, CHECKS / f"report_{name}.png")
    (CHECKS / f"report_{name}.json").write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics, indent=1))
    print("REPLAY FAILED" if bad else "every episode replays bit-exactly")
    print(CHECKS / f"report_{name}.png", CHECKS / f"episodes_{name}.mp4", sep="\n")


if __name__ == "__main__":
    main()
