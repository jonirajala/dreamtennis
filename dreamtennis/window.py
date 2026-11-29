"""The game in a window, with the keyboard or a gamepad as the Game Boy's buttons.

Keys: arrows = the pad, X = A (swing, serve), Z = B (lob); P pauses (nothing is played or recorded meanwhile);
Esc or closing the window stops. Gamepad: stick or d-pad, button 0 = A, button 1 = B.
A Window is also a policy (reset, act): the human's.
"""
import time

import numpy as np
import pygame

from dreamtennis.game import BUTTONS

FPS = 59.7275  # the Game Boy's frame rate
KEYS = {pygame.K_UP: "up", pygame.K_DOWN: "down", pygame.K_LEFT: "left", pygame.K_RIGHT: "right",
        pygame.K_x: "a", pygame.K_z: "b"}
PAD_BUTTONS = {0: "a", 1: "b"}


class Window:
    def __init__(self, scale=4, caption="dreamtennis", realtime=True):
        pygame.display.init()
        pygame.joystick.init()
        self.pads = [pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())]
        self.surface = pygame.display.set_mode((160 * scale, 144 * scale))
        self.small = pygame.Surface((160, 144))
        self.realtime, self.due = realtime, time.perf_counter()
        self.down, self.closed, self.paused, self.text = set(), False, False, caption
        self.caption(caption)

    def caption(self, text):
        self.text = text
        pygame.display.set_caption(text + ("   [PAUSED: P continues]" if self.paused else ""))

    def poll(self):
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                self.closed = True
            elif e.type == pygame.KEYDOWN and e.key == pygame.K_p:
                self.paused = not self.paused
                self.caption(self.text)
            elif e.type in (pygame.KEYDOWN, pygame.KEYUP) and e.key in KEYS:
                (self.down.add if e.type == pygame.KEYDOWN else self.down.discard)(KEYS[e.key])

    def buttons(self):
        """The buttons held right now, (6,) of +1 / -1."""
        held = set(self.down)
        for pad in self.pads:
            x, y = pad.get_axis(0), pad.get_axis(1)
            if pad.get_numhats():
                hx, hy = pad.get_hat(0)
                x, y = x + hx, y - hy
            held |= {name for name, on in (("left", x < -0.5), ("right", x > 0.5), ("up", y < -0.5),
                                           ("down", y > 0.5)) if on}
            held |= {name for b, name in PAD_BUTTONS.items() if b < pad.get_numbuttons() and pad.get_button(b)}
        return np.array([1 if b in held else -1 for b in BUTTONS])

    def show(self, screen):
        """Draw one emulator frame (144, 160, 3) and wait for its share of real time."""
        pygame.surfarray.blit_array(self.small, screen.swapaxes(0, 1))
        pygame.transform.scale(self.small, self.surface.get_size(), self.surface)
        pygame.display.flip()
        if self.realtime:  # pygame's clock counts whole milliseconds, which would run the game 5% fast
            self.due = max(self.due + 1 / FPS, time.perf_counter() - 0.02)  # never more than 0.02 s to catch up
            time.sleep(max(0.0, self.due - time.perf_counter()))

    def reset(self, seed):
        pass

    def act(self, obs):
        self.poll()
        while self.paused and not self.closed:
            time.sleep(0.03)
            self.poll()
        return None if self.closed else self.buttons()

    def close(self):
        pygame.display.quit()
