# The game as the model plays it

Game Boy Tennis (Nintendo, 1989), run in the PyBoy emulator (`dreamtennis/game.py`). The cartridge dump is
`roms/tennis.gb` (not in git).

## A step
- One step holds a set of buttons for 3 emulator frames (19.9 steps per second) and returns the frame after them.
- **Buttons**: up, down, left, right, A, B, each +1 (pressed) or -1 (released). Opposite directions pressed together
  count as neither. START and SELECT are not used: START pauses the game.
- **Frame**: the 160 x 144 screen in grey at half size, 80 x 72, each pixel the mean of 2 x 2. The ball is about
  3 pixels wide in it.
- **Reward**: +1 on the step in which the player wins a point, -1 when the computer wins it, else 0.
- **Reset**: power-on, START on the title, DOWN to the level, START, START on the scoreboard, then wait until the
  player answers the buttons (frame 818). A reset waits 0 to 59 extra frames on the level menu, drawn from its
  seed; the computer then plays differently, so seeds give different matches.
- A match is two sets won. When it ends the play loop starts the next one (reset with seed + 1).
- Everything is deterministic: a seed or a saved state plus the actions always give the same frames. Every recorded
  point keeps its start state, so it can be replayed and checked.

## Memory (found by experiment on 2026-11-29; `tests/test_game.py` checks each use)
| address | what |
|---|---|
| C0DD, C0DE | points of player and computer in the running game: 1 = 0, 2 = 15, 3 = 30, 4 = 40 |
| | (5, 5) = deuce; (6, 0) = advantage player; (0, 6) = advantage computer; (0, 0) for a moment when a game ends |
| C0E0-C0E2 | games of the player in sets 1 to 3 |
| C0E3-C0E5 | games of the computer in sets 1 to 3 |
| C0DF | level, 1 to 4 |
| FE00 (sprite table) | sprites 16-22 the player, 23 the ball, 24 its shadow, 25-31 the opponent |

How they were found: random play with all memory logged showed which bytes change once per point or game; writing a
value into each candidate and reading the score box the game then draws ("C=30 P=15") showed which byte is whose
points; writing scores near deuce and losing a point showed the deuce and advantage codes.

Only transitions lost by the player are tested on the real game (the random player wins too rarely to script a
test); the player's side of `point_winner` mirrors them and is tested on the function alone. In 728 random-play
points the player won a few, and all 728 episodes carried exactly one reward.

## Not known
- Whether a set at 6-6 goes to a tie-break and how its points are coded. `point_winner` handles any counter that
  only rises; a tie-break has not been seen.
