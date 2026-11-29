"""Pack datasets for training: ./run python scripts/pack.py <pack> <dataset> [<dataset> ...]

Writes $DREAMTENNIS_DATA/packs/<pack> (training) and <pack>_val (every 10th point, held out).
"""
import argparse
import shutil

from dreamtennis.data import pack
from dreamtennis.paths import DATA


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pack")
    p.add_argument("datasets", nargs="+")
    args = p.parse_args()
    dirs = [DATA / "datasets" / d for d in args.datasets]
    for part, name in (("train", args.pack), ("val", args.pack + "_val")):
        out = DATA / "packs" / name
        if out.exists():
            shutil.rmtree(out)
        print(out, pack(dirs, out, part))


if __name__ == "__main__":
    main()
