# Plan

Goal: an agent that plays Game Boy Tennis against the built-in computer opponent, learned the Dreamer 4 way: a
world model from recorded play, a policy that first imitates the human and is then improved inside the model's
dreams. One task (win the point), one local 8 GB GPU.

Status (2026-12-03): **runs `t1` and `t2` (a larger dynamics): tokenizer good, dreams not accurate enough to play
in (gate 3 not passed), imitation-only agents win 16% of points. The stop rule had ended both dynamics too early;
with a corrected rule `t1`'s dynamics trained on to 336,250 updates and ended at the same loss; imagination
training in that dream made the agent worse (19.5% -> 12%). Gate 3 and gate 4 not passed. Next: find why the
dynamics stops at this loss.** Results below.

## What is new against yari's Stage 1 (each for a stated reason)
| change | reason |
|---|---|
| The world is a Game Boy game in an emulator, not a MuJoCo scene | the point of the project |
| Actions are six buttons, each a two-way choice (pressed / released) | the paper's binary keyboard keys; Stage 1 had 21 bins per joint. Same head code, `action_bins: 2` |
| Frames are grey, 72 x 80 (the screen at half size), shown to the model as three equal channels | the screen is 144 x 160 in four greys; at 64 x 64 the ball was 1-2 pixels. Patch 8 gives 90 patch tokens (Stage 1: 64) |
| Reward is +1 / -1 per point, read from the console's memory | the game's own score |
| Demonstrations are a human's play; the random player replaces the explorer | no scripted expert exists |
| Training windows run across points (a pack joins the points of a match) | the agent plays whole matches, so its context also runs across points |
| Latents of long sequences are encoded in chunks with the needed history | a match is thousands of frames; Stage 1's episodes were 150 |
| No trackio / W&B, no multi-GPU | `scripts/check.py` draws the curves from the run's metrics file |

Everything else (tokenizer, shortcut-forcing dynamics, agent token, multi-token heads, PMPO imagination training,
sizes, optimiser, schedule) is Stage 1's code unchanged: `configs/dreamer.yaml`.

## Gates
1. **Data**: every episode replays bit-exactly; the human looks at `checks/report_<name>.png` and the video.
2. **Tokenizer**: in `checks/tokenizer_<run>.png` the ball is drawn in the reconstructions; `ball_error` clearly
   below `ball_error_if_missing`.
3. **Dream**: in `checks/dream_<run>.mp4` the imagined play follows the buttons (the player moves as pressed, the
   ball flies on) for the 2.8 s shown; `dream_mae` below `still_mae`.
4. **Agent** (the gate of the project): over 200 points against the level the human recorded on
   (`scripts/eval.py`), the agent after imagination training wins more points than it loses, and more than the
   imitation-only agent (after the agent phase) did.

If a gate fails: more data or more training first.

## Order of work (👁 = the human looks before continuing)
1. **Record play**: `./run python scripts/play.py` (arrows move, X = A, Z = B, P pauses, Esc stops and saves).
   - Pick one level and stay on it (`--level 2` etc.; default 1). The level is not visible on the court, so mixed
     levels would make the opponent unpredictable for the model.
   - First sitting: 10 minutes, then step 2, to see that the recording is right before spending hours.
   - Target: **at least 3 hours** in all (about 215,000 steps), over as many sittings as you like; sittings are
     appended. More is better: this is the only source of good play. Stage 1 trained on 400,000 frames.
   - Play to win, but normal mistakes are useful: they show the model what losing a point looks like.
2. 👁 **Report**: `./run python scripts/report.py human` writes `checks/report_human.png` and
   `checks/episodes_human.mp4`, and replays every point.
3. **Random play** for coverage (2 minutes): `./run python scripts/collect.py --name random --steps 100000 --level <L>`
4. 👁 **Report of both, then pack**: `./run python scripts/report.py human random --name train`,
   `./run python scripts/pack.py tennis human random`
5. **Train** run `t1`: `scripts/chain.sh t1 tennis` runs all phases and the checks and evaluations of step 6;
   `scripts/pause.sh` pauses it (the running update is finished and saved) and the same `chain.sh` line continues
   it exactly. Each phase is `./run python scripts/train.py <phase> --run t1 --pack tennis --steps <n>
   --until-flat`: the tokenizer and dynamics train until their held-out loss stops falling (its average over the
   last 50,000 updates is not 1% below the average over the 50,000 before, judged only after
   `train.flat.min_updates`), then decay the learning rate over the last
   `decay_fraction` of the run; `--steps` is only an upper limit (tokenizer 200,000, dynamics 600,000). The agent
   phase is a fixed 15,000 updates (its held-out imitation loss is lowest there, see run `t1`). Imagination
   training has no held-out loss that measures play: 6,000 updates, judged by step 6.
   👁 after each phase: `./run python scripts/check.py --run t1 --pack tennis`, and after the dynamics also
   `./run python scripts/dream.py --run t1 --pack tennis` to play inside the dream.
6. **Evaluate**: `./run python scripts/eval.py --run t1 --level <L>` after the agent phase (imitation only) and
   again after imagination; `./run python scripts/watch.py --run t1 --level <L>` to watch it live.

## Checks made so far
Pilot (2026-11-30): the whole pipeline on random play only, to see that every part runs and learns. Run `pilot`,
files `checks/*pilot*`.

| part | result |
|---|---|
| Data | 728 points, 120,120 steps (100 minutes of game time) of random play at level 1; the random player won 19 points (2.6%). All 728 episodes replay bit-exactly. `checks/report_pilot_random.png` |
| Tokenizer, 20,000 updates | held-out pixel error 1.0%; `ball_error` 0.082 against 0.209 if the ball were missing. Court, players and umpire are sharp; the ball is drawn in most frames but faint or missing in some. The held-out loss was still falling. `checks/tokenizer_pilot.png` |
| Dynamics, 40,000 updates | **not good yet**: after 2.8 s the dream's pixel error is 0.114 against 0.124 for repeating the last real frame; `ball_error` 0.190 against 0.204. The court, the score box and the players stay sharp, but the ball disappears, the opponent stands still and the picture smears when the court scrolls. The held-out loss was still falling steadily, so the first suspect is too little training (the real run has 5 times more); a bug is not ruled out. `checks/dream_pilot.png`, `.mp4` |
| Agent 6,000 + imagination 1,000 updates | run only to see that the phases work: random play has no human actions to imitate (policy loss 0). The agent won 3 of 40 points. `checks/eval_pilot.json`, `.mp4` |
| Windows | `scripts/dream.py` and `scripts/watch.py` ran without a screen for a minute each without error. A dream step takes 82 ms, so the dream plays at about 0.6 of the game's speed; the agent needs 26 ms per action of the 50 ms it has. |

Gate 2 passed in the pilot only weakly, gate 3 did not pass. Both are to be judged again on the real run.

Measured speeds on this GPU and what the real run costs:

| phase | per update | updates | time |
|---|---|---|---|
| tokenizer | 0.12 s | 40,000 | 1.4 h |
| dynamics | 0.215 s | 200,000 | 12 h |
| agent | 0.12 s | 60,000 | 2 h |
| imagination | 2.1 s | 6,000 | 3.5 h |

About 19 hours in all for these fixed numbers. The real run trains each phase until its held-out loss is flat
instead (step 5), so its length is not known in advance. Training checkpoints every 15 minutes and continues
with `--resume`.

First start of run `t1` (2026-12-01), abandoned: the tokenizer stayed at the mean picture (held-out pixel loss
0.035 from update 8,000 to 21,875, where the stop rule ended it; the pilot reached 0.0017). Short test starts on
the same data: one learned at once (0.011 at 3,000 updates), one only from update 1,500. A paused and resumed GPU
run gives bit-identical weights, so the pause made during that start was not the cause: whether the tokenizer
leaves the mean picture early depends on its random start. Since then: a seed, a start check (held-out pixel loss
below 0.02 at 5,000 updates, or a new seed), and a minimum number of updates before the stop rule counts.

Run `t1` (2026-12-01/02), data: human 764 points, 196,117 steps (164 minutes; 326 won, 434 lost, level 1) plus
the pilot's random play; packs `tennis` (287,005 frames) and `tennis_val` (29,547). Files `checks/*t1*`.

| part | result |
|---|---|
| Tokenizer, 200,000 updates (the limit; still gaining slowly) | held-out pixel loss 0.00044; `ball_error` 0.029 against 0.226 if the ball were missing. **Gate 2 passed.** `checks/tokenizer_t1.png` |
| Dynamics, 266,250 updates (flat at 213,000, then decay) | held-out loss 0.0041, equal to the training loss. After 2.8 s the dream's pixel error is 0.127-0.130 against 0.123 for repeating the last real frame; `ball_error` 0.18-0.19 against 0.196. **Gate 3 not passed.** `checks/dream_t1.mp4` |
| Playing in the dream (human, `scripts/dream.py`) | looks like the game and the player's movement is realistic, but the ball's flight is wrong, the ball is almost impossible to hit, and the player also moves without buttons. Not playable. |
| Agent, 15,000 updates | a first attempt with the stop rule (minimum 60,000) overfitted: the held-out imitation loss was lowest at 8,500-16,000 updates and rose after, so the phase is now a fixed 15,000 (held-out 1.014 at 12,500, 1.037 at 15,000). |
| Imitation-only agent, 200 real points | **won 32, lost 168 (16%)**; the random player wins 2.6%, the human won 43%. `checks/eval_t1_imitation.json`, `.mp4` |

Where the t1 dream is wrong (error of the dream / of repeating the last real frame, by region and time ahead):

| | 0.1 s | 0.3 s | 0.6 s | 1.2 s |
|---|---|---|---|---|
| ball | 0.093 / 0.115 | 0.117 / 0.147 | 0.139 / 0.158 | 0.167 / 0.188 |
| player | 0.076 / 0.098 | 0.114 / 0.162 | 0.150 / 0.202 | 0.204 / 0.230 |

The buttons do steer the player (with shuffled buttons its error at 0.3 s is 0.151); the opponent is predicted no
better than a frozen frame; 4, 16 or 64 sampling steps give the same error. Training and held-out loss are
equal, so the model underfits: a larger model and longer training come before more data.

Run `t2` (started 2026-12-02): t1's tokenizer and latents; dynamics 512 wide, 16 layers, 8 heads (t1: 384, 12, 6);
learning-rate decay over the last 30% (t1: 20%; t1's loss fell 17% in its decay against 8% in the 100,000 updates
before); stop rule counted from 150,000 updates. 0.22 s per update, 6.9 GB of the GPU's 8. Imagination training
was not run on t1: its dream is not good enough to learn in.

Result of `t2` (2026-12-03, 235,000 updates): held-out loss 0.0041 as t1; dream error after 2.8 s 0.129 (still
frame 0.123), `ball_error` 0.192 against 0.196; imitation-only 31 of 200 points (15.5%); in the dream it felt
worse than t1 to the human. Imagination training was paused at update 100.

**The stop rule was wrong** (found 2026-12-03). It asked for a single held-out value 0.5% below the best so far
within 10,000 updates; a single value is 3-4% off the trend, so one lucky low blocked it and both runs were
called flat as soon as the minimum allowed (t1 at 213,000, t2 at 164,500). Averaged over 50,000 updates the loss
was still falling: t1 by 3.3% per 50,000 updates, t2 by 10%. So neither run had levelled off, and t2 was cut
off earlier and while gaining faster: "the larger model is no better" is not shown. The rule now compares the
averages of the last two windows of 100 validations (gain under 1% per 50,000 updates ends the stable part);
replayed on both runs' recorded losses it does not fire. `t1`'s dynamics continues from its state at 213,000 at
the full learning rate (old results: `checks/*t1_266k*`, `dynamics.decayed-266250.pt`); t2's state at 164,500 is
kept for the same.

`t1` continued (2026-12-03), the whole chain: the corrected rule called the dynamics flat at 269,000 (average
held-out loss 0.00488 / 0.00495 over the two 25,000-update halves of its last window, 0.00499 before), decay to
336,250.

| part | result |
|---|---|
| Dynamics, 336,250 updates | held-out loss 0.00406 (at 266,250: 0.0041). Dream error after 2.8 s 0.123-0.131 over three checks (still frame 0.123), `ball_error` 0.190 against 0.196: unchanged. **Gate 3 not passed.** |
| Imitation-only agent, 200 points | won 39 (19.5%) |
| After 6,000 updates of imagination training | **won 24 (12%): worse. Gate 4 not passed**, as expected of training in a dream with wrong ball flight. `checks/eval_t1.json`, `.mp4` |

So 70,000 more updates did not help: at the full learning rate t1's dynamics levels off near 0.0049 and the decay
takes it to 0.0041 whenever it starts. More training of this model on this data is not the cure.

Fixed on the way: `play(points=n)` counted points per match, so an evaluation of an agent whose matches are
shorter than n points never ended (t1's was stopped by hand at 527 points: 78 won; the first 200 are the result
above).

## Known limits
- No sound in the play window.
- The agent's context starts empty at each match; a winners-only imitation set has not been tried.
- Tie-breaks have not been seen (docs/game.md).
- The player's winning transitions of the score are tested on the scoring function only, not on the real game.
- The play window was opened on this machine's screen and paced, but nobody has yet played a point by hand in it.
