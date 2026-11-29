# dreamtennis

A Dreamer 4-style world model and agent that learns to play Game Boy Tennis (1989) from a human's recorded play,
trained on one 8 GB GPU. The model code is the 2D stacking Dreamer of `../yari`; the game runs in the PyBoy emulator.

- Plan, status and the order of work: `docs/plan.md`
- The game as the model plays it, and the memory addresses used: `docs/game.md`
- Working rules: `CLAUDE.md`

## Setup
- `roms/tennis.gb`: your own cartridge dump (not in git).
- `./run <tool> ...` runs a tool from the venv at `/data/dreamtennis/venv`: `./run pytest`,
  `./run python scripts/play.py`. The venv was made by hard-linking yari's packages and adding `pyboy`, `pygame`,
  `imageio` and `imageio-ffmpeg`.
- Datasets, packs and runs live in `/data/dreamtennis`; pictures and videos for review in `checks/`.

## Scripts
| script | what it does |
|---|---|
| `play.py` | you play in a window; every point is recorded |
| `collect.py` | records the random player |
| `report.py` | replays and describes datasets; writes a report picture and a video of points |
| `pack.py` | packs datasets into training arrays (`<pack>` and `<pack>_val`) |
| `train.py` | trains one phase: tokenizer, dynamics, agent, imagination |
| `check.py` | loss curves, reconstructions and dream videos of a run |
| `dream.py` | you play inside the model's dream |
| `eval.py` | the agent plays the real game; counts points, writes a video |
| `watch.py` | the agent plays the real game live in a window |
