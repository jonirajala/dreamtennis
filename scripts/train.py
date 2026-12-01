"""Train one Dreamer 4 phase: ./run python scripts/train.py <phase> --run <name> --pack <pack> --steps <n> [--resume]

--steps is the phase's total. --resume continues from the last checkpoint (saved every 15 minutes and at the end),
after an interruption or to extend a finished phase with a larger --steps. Ctrl-C or `kill` pauses: the running
update is finished and the state saved, so nothing is lost. scripts/chain.sh runs all phases and continues them.

Phases in order: tokenizer, dynamics, agent, imagination. Each loads the previous phases from
$DREAMTENNIS_DATA/runs/<name>/ and saves its own weights there; the config is copied into the run on the first phase.
The phases after the tokenizer train on latents encoded once by the run's tokenizer (runs/<name>/latents_<pack>.npy).
Validation uses <pack>_val. Curves: ./run python scripts/check.py curves --run <name>.
"""
import argparse
import shutil
import signal

import torch
import yaml

from dreamtennis.data import Windows
from dreamtennis.paths import DATA, ROOT
from dreamtennis.train import PHASES, Paused, Stuck, cached_latents, set_latent_scale, train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=PHASES)
    p.add_argument("--run", required=True)
    p.add_argument("--pack", required=True)
    p.add_argument("--steps", type=int, required=True, help="total updates for this phase (with --until-flat: at most)")
    p.add_argument("--until-flat", action="store_true",
                   help="train until the held-out loss stops falling, then decay (not for imagination)")
    p.add_argument("--resume", action="store_true", help="continue from run/<phase>.state.pt")
    p.add_argument("--seed", type=int, default=0, help="of the weights' random start (a resumed run keeps its own)")
    p.add_argument("--val-every", type=int, default=500)
    p.add_argument("--config", default=str(ROOT / "configs" / "dreamer.yaml"))
    args = p.parse_args()
    if args.until_flat and args.phase == "imagination":
        raise SystemExit("imagination training has no held-out loss to judge by: give it --steps")

    run = DATA / "runs" / args.run
    run.mkdir(parents=True, exist_ok=True)
    if not (run / "dreamer.yaml").exists():
        shutil.copy(args.config, run / "dreamer.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    packs = [DATA / "packs" / name for name in (args.pack, args.pack + "_val")]
    loss_net = None
    if args.phase == "tokenizer":
        import lpips
        loss_net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        windows = [Windows(p) for p in packs]
    else:  # later phases read latents, encoded once with this run's tokenizer, at unit spread
        cfg = set_latent_scale(run, packs[0], device)
        windows = [Windows(p, latents=cached_latents(cfg, run, p, device)) for p in packs]
    cfg = yaml.safe_load((run / "dreamer.yaml").read_text())  # a run always uses its own copy of the config
    torch.manual_seed(args.seed)
    asked = []  # Ctrl-C or `kill` (scripts/pause.sh): finish the running update, save, stop
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: asked.append(1))
    try:
        train(args.phase, cfg, windows[0], run, args.steps, device, loss_net, resume=args.resume,
              val_windows=windows[1], val_every=args.val_every, until_flat=args.until_flat,
              val_batches=4 if args.phase == "imagination" else 16, pause=lambda: bool(asked))
    except Paused as e:
        raise SystemExit(f"{e}; continue with --resume")
    except Stuck as e:  # exit code 3: scripts/chain.sh starts the phase again with the next seed
        print(e, flush=True)
        (run / f"{args.phase}.state.pt").unlink(missing_ok=True)
        (run / "metrics.jsonl").rename(run / f"metrics.stuck-seed{args.seed}.jsonl")  # the curves show the new start
        raise SystemExit(3)
    print(run / f"{args.phase}.pt")


if __name__ == "__main__":
    main()
