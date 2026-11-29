"""Players that need no model."""
import numpy as np

from dreamtennis.game import BUTTONS


class RandomPlayer:
    """Presses and releases every button at random: a released button is pressed with probability press[b] per
    step, a pressed one released with release[b]. Held directions make it wander over the court; it serves and
    swings by chance. Its play is footage for the world model of what any buttons do, not behaviour to copy."""

    def __init__(self, cfg):
        self.press, self.release = np.array(cfg["press"]), np.array(cfg["release"])

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        self.held = np.zeros(len(BUTTONS), bool)

    def act(self, obs):
        flip = self.rng.random(len(BUTTONS)) < np.where(self.held, self.release, self.press)
        self.held ^= flip
        return np.where(self.held, 1, -1)
