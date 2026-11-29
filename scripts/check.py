"""Pictures of a run for human review: ./run python scripts/check.py --run <name> --pack <pack>

Writes, for the phases the run has finished, into checks/:
  curves_<run>.png                 every loss, training (line) and held-out (dots)
  tokenizer_<run>.png, .json       held-out frames and their reconstructions, with the ball enlarged
  dream_<run>.mp4, .png, .json     open-loop dreams against the real play (after the dynamics phase)
The held-out data is <pack>_val.
"""
import argparse
import json

import torch

from dreamtennis.evaluate import dream_check, tokenizer_check
from dreamtennis.paths import CHECKS, DATA
from dreamtennis.train import PHASES


def curves(run, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    phases = [p for p in PHASES if any(r["phase"] == p for r in rows)]
    skip = ("phase", "step", "time", "lr")
    names = {p: sorted({k for r in rows if r["phase"] == p for k in r if k not in skip and not k.startswith("val_")})
             for p in phases}
    width = max(len(n) for n in names.values())
    fig, ax = plt.subplots(len(phases), width, figsize=(4 * width, 3 * len(phases)), squeeze=False)
    for i, p in enumerate(phases):
        for j in range(width):
            if j >= len(names[p]):
                ax[i, j].axis("off")
                continue
            k = names[p][j]
            train = [(r["step"], r[k]) for r in rows if r["phase"] == p and k in r]
            val = [(r["step"], r["val_" + k]) for r in rows if r["phase"] == p and "val_" + k in r]
            ax[i, j].plot(*zip(*train), lw=0.8, label="train")
            if val:
                ax[i, j].plot(*zip(*val), "o-", ms=3, label="held out")
            if all(v > 0 for _, v in train):
                ax[i, j].set_yscale("log")
            ax[i, j].set_title(f"{p}: {k}")
            ax[i, j].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--windows", type=int, default=64, help="held-out windows the dream numbers average over")
    args = p.parse_args()
    run, val = DATA / "runs" / args.run, DATA / "packs" / (args.pack + "_val")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CHECKS.mkdir(exist_ok=True)
    out = lambda kind, ext: CHECKS / f"{kind}_{args.run}.{ext}"
    curves(run, out("curves", "png"))
    print(out("curves", "png"))
    if (run / "tokenizer.pt").exists():
        numbers = tokenizer_check(run, val, out("tokenizer", "png"), device)
        out("tokenizer", "json").write_text(json.dumps(numbers, indent=1))
        print(out("tokenizer", "png"), numbers)
    if (run / "dynamics.pt").exists():
        numbers = dream_check(run, val, out("dream", "mp4"), device, n=args.windows)
        out("dream", "json").write_text(json.dumps(numbers, indent=1))
        last = lambda k: round(numbers[k][-1], 4)
        print(out("dream", "mp4"), {"dream_mae_last": last("dream_mae"), "still_mae_last": last("still_mae"),
                                    **{k: v for k, v in numbers.items() if k.startswith("ball")}})


if __name__ == "__main__":
    main()
