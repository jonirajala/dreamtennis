# dreamtennis

A Dreamer 4-style world model and agent that learns to play Game Boy Tennis (1989) from a human's recorded play,
trained on one local GPU. For fun; the model code is the 2D stacking Dreamer of `../yari` (its Stage 1).
Plan and status: `docs/plan.md`; the game and its memory: `docs/game.md`.

## Rules
- Copy Dreamer 4 as published. Change one thing at a time, and only for a stated reason.
- One task: win the point. No task token work here.
- Before any training run: look at the data (report + watched episodes).
- Don't skimp on data or training time.

## Code
- Minimal, clean, understandable; keep the folders tidy (`dreamtennis/` package, `scripts/` entry points,
  `configs/`, `tests/`).
- Everything tested before it is used: `./run pytest`.
- Delete temporary debug files when done.

## Human review
- The human confirms every step from pictures and videos in `checks/`. Bulk data goes in `/data/dreamtennis`.
- The cartridge dump (`roms/`) never goes into git.
