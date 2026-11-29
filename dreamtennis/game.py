"""Game Boy Tennis (Nintendo, 1989) in the PyBoy emulator, stepped at a fixed rate.

One step holds a set of buttons for `frame_skip` emulator frames and returns the frame after them. The model sees the
screen at half size (72 x 80, grey); the score and the sprite positions are read from the console's memory for the
reward, the reports and the checks, and are never model input. Everything is deterministic: a reset seed, or a saved
state, and the same actions always give the same frames (docs/game.md says how the memory addresses were found).

Actions are (6,) arrays over BUTTONS, +1 pressed and -1 released. Opposite directions held together count as neither,
as on the real pad.
"""
import hashlib
import io

import numpy as np
import yaml
from pyboy import PyBoy

from dreamtennis.paths import ROOT

BUTTONS = ("up", "down", "left", "right", "a", "b")
ACTION_LIMIT = [1.0] * len(BUTTONS)  # the model's action range per button
STATE = ("ball_x", "ball_y", "shadow_x", "shadow_y", "player_x", "player_y", "opponent_x", "opponent_y",
         "scroll_x", "scroll_y", "player_points", "computer_points", "player_games", "computer_games")
CONFIG = ROOT / "configs" / "game.yaml"

# Console memory. Points in the running game are coded 1 = 0, 2 = 15, 3 = 30, 4 = 40; (5, 5) is deuce and a 6 against
# a 0 is advantage; both are 0 for a moment when a game ends. Games are kept per set (three sets).
POINTS_PLAYER, POINTS_COMPUTER, LEVEL = 0xC0DD, 0xC0DE, 0xC0DF
GAMES_PLAYER, GAMES_COMPUTER = slice(0xC0E0, 0xC0E3), slice(0xC0E3, 0xC0E6)
OAM, SCROLL_Y, SCROLL_X = 0xFE00, 0xFF42, 0xFF43
SPRITES = {"ball": slice(23, 24), "shadow": slice(24, 25), "player": slice(16, 23), "opponent": slice(25, 32)}
DEUCE, ADVANTAGE_PLAYER, ADVANTAGE_COMPUTER = (5, 5), (6, 0), (0, 6)


def point_winner(before, after):
    """Who won a point between two readings of (player points, computer points, player games, computer games):
    +1 the player, -1 the computer, 0 nobody (no point was decided)."""
    if after[2] > before[2]:
        return 1
    if after[3] > before[3]:
        return -1
    a, b = tuple(before[:2]), tuple(after[:2])
    if a == b:
        return 0
    if b == ADVANTAGE_PLAYER:
        return 1
    if b == ADVANTAGE_COMPUTER:
        return -1
    if b == DEUCE:  # from an advantage: the other side won; from 40-30 or 30-40: the side that was behind
        if a in (ADVANTAGE_PLAYER, ADVANTAGE_COMPUTER):
            return -1 if a == ADVANTAGE_PLAYER else 1
        return 1 if b[0] - a[0] > b[1] - a[1] else -1
    if 0 in a or 0 in b:  # a game is ending or starting: the games counter carries that point
        return 0
    return 1 if b[0] > a[0] else -1


def sets_won(games_player, games_computer):
    """(player, computer) sets won, from the games of each set."""
    won = lambda mine, theirs: (mine >= 6 and mine - theirs >= 2) or mine == 7
    return (sum(won(p, c) for p, c in zip(games_player, games_computer)),
            sum(won(c, p) for p, c in zip(games_player, games_computer)))


def resolve(action):
    """The buttons an action really presses: (6,) int8 of +1 / -1, opposite directions cancelled."""
    held = np.asarray(action) > 0
    for a, b in ((0, 1), (2, 3)):
        if held[a] and held[b]:
            held[a] = held[b] = False
    return np.where(held, 1, -1).astype(np.int8)


class Tennis:
    def __init__(self, config_path=None):
        path = config_path or CONFIG
        self.cfg = yaml.safe_load(open(path))
        rom = (ROOT / self.cfg["rom"]).read_bytes()
        # The hash covers the config and the cartridge: datasets of one hash replay on each other's start states.
        self.config_hash = hashlib.sha256(open(path, "rb").read() + rom).hexdigest()[:12]
        self.pb = PyBoy(str(ROOT / self.cfg["rom"]), window="null", sound_emulated=False)
        self.pb.set_emulation_speed(0)
        self._power_on = self.save()
        self.held = np.full(len(BUTTONS), -1, np.int8)
        self.level = self.cfg["level"]

    def reset(self, seed, level=None):
        """A new match against the computer at `level` (default: the config's), up to the first serve."""
        b, self.level = self.cfg["boot"], level or self.cfg["level"]
        idle = int(np.random.default_rng(seed).integers(b["idle_max"]))
        presses = {b["title"]: "start", b["level"] + idle: "start", b["court"] + idle: "start"}
        presses.update({b["title"] + (i + 2) * b["level_step"]: "down" for i in range(self.level - 1)})
        self.load(self._power_on)
        for f in range(b["ready"] + idle):
            if f in presses:
                self.pb.button(presses[f])
            self.pb.tick(1, False)
        self.pb.tick(1, True)
        return self.observe()

    def step(self, action, on_frame=None):
        """Hold the action's buttons for one step. on_frame(screen): called with every emulator frame (144 x 160 x 3),
        for a window that shows the game at full rate. Returns (obs, info); info: `action` (the buttons really held),
        `reward` (+1 / -1 when the player / the computer wins a point) and `match_over`."""
        before, applied = self.score(), resolve(action)
        self._hold(applied)
        if on_frame is None:
            self.pb.tick(self.cfg["frame_skip"], True)
        else:
            for _ in range(self.cfg["frame_skip"]):
                self.pb.tick(1, True)
                on_frame(self.screen())
        return self.observe(), {"action": applied, "reward": point_winner(before, self.score()),
                                "match_over": self.match_over()}

    def _hold(self, applied):
        for name, was, now in zip(BUTTONS, self.held, applied):
            if now != was:
                (self.pb.button_press if now > 0 else self.pb.button_release)(name)
        self.held = applied

    def observe(self):
        return {"frame": self.frame(), "state": self.state()}

    def screen(self):
        """The console's screen, (144, 160, 3) uint8."""
        return np.asarray(self.pb.screen.ndarray)[..., :3].copy()

    def frame(self):
        """What the model sees: the screen in grey at half size, (72, 80) uint8 (each pixel the mean of 2 x 2)."""
        grey = np.asarray(self.pb.screen.ndarray)[..., 0].astype(np.uint16)
        return ((grey.reshape(72, 2, 80, 2).sum((1, 3)) + 2) // 4).astype(np.uint8)

    def score(self):
        """(player points, computer points, player games, computer games); points as coded in memory (see above)."""
        m = self.pb.memory
        return m[POINTS_PLAYER], m[POINTS_COMPUTER], sum(m[GAMES_PLAYER]), sum(m[GAMES_COMPUTER])

    def match_over(self):
        m = self.pb.memory
        return max(sets_won(m[GAMES_PLAYER], m[GAMES_COMPUTER])) >= 2

    def state(self):
        """STATE as (14,) float32. Positions are screen pixels (x right, y down) of the sprites' centres; a hidden
        sprite sits off screen."""
        m = self.pb.memory
        oam = np.array(m[OAM:OAM + 160], np.float32).reshape(40, 4)
        centre = lambda s: oam[s, [1, 0]].mean(0) - (4, 12)  # OAM holds x + 8, y + 16 of the top-left corner
        return np.array([*centre(SPRITES["ball"]), *centre(SPRITES["shadow"]), *centre(SPRITES["player"]),
                         *centre(SPRITES["opponent"]), m[SCROLL_X], m[SCROLL_Y], *self.score()], np.float32)

    def save(self):
        """The whole console as bytes (load() returns to it)."""
        buf = io.BytesIO()
        self.pb.save_state(buf)
        return buf.getvalue()

    def load(self, state):
        """Return to a saved state, with no button held (the next step presses what its action holds; the game
        notices no difference, because it keeps its own record of the pad in the state)."""
        self.pb.load_state(io.BytesIO(state))
        self.held = np.full(len(BUTTONS), -1, np.int8)
        for name in BUTTONS:
            self.pb.button_release(name)

    def close(self):
        self.pb.stop(save=False)
