"""The game wrapper, the play loop, episodes on disk, the window and the report."""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # the window tests need no screen

import json

import numpy as np
import pygame
import pytest
import yaml

from dreamtennis import episode
from dreamtennis.collect import play, replay
from dreamtennis.episode import Dataset
from dreamtennis.game import (BUTTONS, CONFIG, GAMES_COMPUTER, GAMES_PLAYER, LEVEL, POINTS_COMPUTER, POINTS_PLAYER,
                              STATE, Tennis, point_winner, resolve, sets_won)
from dreamtennis.policies import RandomPlayer
from dreamtennis.report import draw, measure
from dreamtennis.window import Window


@pytest.fixture(scope="module")
def game():
    g = Tennis()
    yield g
    g.close()


@pytest.fixture(scope="module")
def match(game):
    """A whole match of the random player (it loses): the list of its episodes."""
    eps = []
    for ep in play(game, RandomPlayer(game.cfg["random"]), 0, "random", "m"):
        if ep["meta"]["match"]:
            break
        eps.append(ep)
    return eps


def random_actions(n, seed=0):
    rng = np.random.default_rng(seed)
    return np.where(rng.random((n, len(BUTTONS))) < 0.25, 1, -1)


# --- score ---------------------------------------------------------------------------------------------------------

def test_point_winner_reads_every_kind_of_score_change():
    w = lambda a, b, games=((0, 0), (0, 0)): point_winner((*a, *games[0]), (*b, *games[1]))
    assert w((1, 1), (1, 1)) == 0
    assert w((1, 1), (2, 1)) == 1 and w((1, 1), (1, 2)) == -1          # 0-0 to 15-0 and to 0-15
    assert w((3, 4), (4, 4)) == 1 and w((4, 3), (4, 4)) == -1          # (never shown: 40-40 is coded as deuce)
    assert w((3, 4), (5, 5)) == 1 and w((4, 3), (5, 5)) == -1          # 30-40 and 40-30 to deuce
    assert w((5, 5), (6, 0)) == 1 and w((5, 5), (0, 6)) == -1          # deuce to advantage
    assert w((6, 0), (5, 5)) == -1 and w((0, 6), (5, 5)) == 1          # advantage lost
    assert w((0, 6), (0, 0)) == 0 and w((4, 2), (0, 2)) == 0           # a game ends: the counters clear first ...
    assert w((0, 0), (0, 0), ((1, 2), (1, 3))) == -1                   # ... and the games counter carries the point
    assert w((4, 2), (0, 2), ((1, 2), (2, 2))) == 1                    # (or both in one step)
    assert w((0, 0), (1, 1)) == 0                                      # the next game starts at 0-0


def test_sets_won():
    assert sets_won([6, 0, 0], [0, 0, 0]) == (1, 0)
    assert sets_won([6, 5, 0], [4, 7, 0]) == (1, 1)
    assert sets_won([5, 7, 3], [5, 6, 6]) == (1, 1)       # 5-5 is still open, 7-6 is a set, 3-6 one for the computer
    assert sets_won([0, 0, 0], [6, 6, 0]) == (0, 2)


def test_opposite_directions_cancel():
    assert resolve([1, 1, -1, 1, 1, -1]).tolist() == [-1, -1, -1, 1, 1, -1]
    assert resolve([1, -1, 1, 1, -1, 1]).tolist() == [1, -1, -1, -1, -1, 1]
    assert resolve([0.3, -0.2, -1, -1, 0.9, -0.9]).tolist() == [1, -1, -1, -1, 1, -1]
    assert resolve([1, 1, 1, 1, 1, 1]).dtype == np.int8


# --- the console ---------------------------------------------------------------------------------------------------

def test_reset_is_decided_by_its_seed(game):
    def run(seed):
        game.reset(seed)
        return np.stack([game.step(a)[0]["frame"] for a in random_actions(300)])

    a, b, c = run(0), run(0), run(1)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)  # another seed waits another number of frames: the computer plays differently


@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_reset_starts_a_match_at_the_level(game, level):
    obs = game.reset(0, level)
    assert game.pb.memory[LEVEL] == level and game.level == level
    assert game.score() == (1, 1, 0, 0) and not game.match_over()  # 0-0, no games
    assert obs["frame"].shape == (72, 80) and obs["frame"].dtype == np.uint8
    assert obs["state"].shape == (len(STATE),) and obs["state"].dtype == np.float32


def test_frame_is_the_screen_at_half_size(game):
    game.reset(0)
    for a in random_actions(40):
        obs, _ = game.step(a)
    screen = game.screen()
    assert screen.shape == (144, 160, 3) and (screen[..., 0] == screen[..., 1]).all()
    mean = screen[..., 0].astype(float).reshape(72, 2, 80, 2).mean((1, 3))
    assert np.abs(obs["frame"] - mean).max() <= 0.5
    assert len(np.unique(screen)) == 4 and len(np.unique(obs["frame"])) > 4  # four greys, averaged


def test_showing_every_frame_does_not_change_the_game(game):
    game.reset(0)
    plain = [game.step(a) for a in random_actions(60)]
    game.reset(0)
    shown = []
    watched = [game.step(a, on_frame=shown.append) for a in random_actions(60)]
    assert len(shown) == 60 * game.cfg["frame_skip"] and shown[0].shape == (144, 160, 3)
    assert all(np.array_equal(p[0]["frame"], w[0]["frame"]) and np.array_equal(p[0]["state"], w[0]["state"])
               for p, w in zip(plain, watched))
    assert np.array_equal(shown[-1], game.screen())


def test_a_saved_state_continues_exactly_even_with_buttons_held(game):
    game.reset(0)
    actions = random_actions(200, seed=3)
    actions[99] = [-1, -1, 1, -1, 1, -1]  # left and A are held when the state is saved
    for a in actions[:100]:
        game.step(a)
    state = game.save()
    rest = [game.step(a)[0] for a in actions[100:]]
    game.reset(5)  # anything else in between
    game.load(state)
    again = [game.step(a)[0] for a in actions[100:]]
    assert all(np.array_equal(x["frame"], y["frame"]) and np.array_equal(x["state"], y["state"])
               for x, y in zip(rest, again))


def test_buttons_do_what_they_say(game):
    """Holding left moves the player left, right moves it right; A tosses the ball for the serve."""
    px, by = STATE.index("player_x"), STATE.index("ball_y")
    xs = {}
    for name in ("left", "right"):
        obs = game.reset(0)
        for _ in range(20):
            obs, _ = game.step(np.where(np.array(BUTTONS) == name, 1, -1))
        xs[name] = obs["state"][px]
    start = game.reset(0)["state"]
    assert xs["left"] < start[px] - 5 and xs["right"] > start[px] + 5
    game.step(np.where(np.array(BUTTONS) == "a", 1, -1))
    tossed = min(game.step(-np.ones(6))[0]["state"][by] for _ in range(12))
    assert tossed < start[by] - 8  # the ball went up the screen


def test_state_marks_the_ball_on_the_screen(match, game):
    """Wherever the state says the ball is, the screen is not empty court there (the ball's dark pixels)."""
    ep = match[1]
    game.load(ep["start"])
    bx, by = STATE.index("ball_x"), STATE.index("ball_y")
    hits = total = 0
    for action in ep["action"]:
        obs, _ = game.step(action)
        x, y = obs["state"][[bx, by]].round().astype(int)
        if 4 <= x < 156 and 4 <= y < 140:
            total += 1
            hits += game.screen()[y - 3:y + 4, x - 3:x + 4, 0].min() < 100
    assert total > 30 and hits / total > 0.95


@pytest.mark.parametrize("before, after_lost", [((1, 1), (1, 2)), ((4, 3), (5, 5)), ((5, 5), (0, 6))])
def test_a_lost_point_gives_minus_one_once(game, before, after_lost):
    """The random player loses the first point (seed 0). Whatever the score was, that is one reward of -1, and the
    score moves as tennis says."""
    game.reset(0)
    game.pb.memory[POINTS_PLAYER], game.pb.memory[POINTS_COMPUTER] = before
    policy = RandomPlayer(game.cfg["random"])
    policy.reset(0)
    rewards = []
    for _ in range(400):
        _, info = game.step(policy.act(None))
        rewards.append(info["reward"])
        if rewards[-1]:
            break
    assert rewards[-1] == -1 and sum(map(abs, rewards)) == 1
    assert game.score()[:2] == after_lost


def test_a_game_won_from_advantage_is_one_point(game):
    game.reset(0)
    game.pb.memory[POINTS_PLAYER], game.pb.memory[POINTS_COMPUTER] = 0, 6  # advantage computer
    policy = RandomPlayer(game.cfg["random"])
    policy.reset(0)
    rewards = [game.step(policy.act(None))[1]["reward"] for _ in range(260)]
    assert sum(rewards) == -1 and sum(map(abs, rewards)) == 1
    assert game.score()[2:] == (0, 1)


# --- a whole match -------------------------------------------------------------------------------------------------

def test_rewards_add_up_to_the_games_of_a_match(match, game):
    """Per game, the points given by the rewards make a tennis game: its winner has at least four and two more than
    the loser. The match ends when one side has two sets, with the episode that holds its last point."""
    games, points = [], [0, 0]
    for ep in match:
        assert not ep["reward"][:-1].any() and ep["reward"][-1] in (-1, 1)
        points[ep["reward"][-1] < 0] += 1
        gp0, gc0 = ep["state"][0, -2:]
        gp1, gc1 = ep["state"][-1, -2:]
        if (gp1, gc1) != (gp0, gc0):
            assert (gp1 - gp0, gc1 - gc0) == ((1, 0) if ep["reward"][-1] > 0 else (0, 1))
            games.append(tuple(points))
            points = [0, 0]
    assert points == [0, 0] and len(games) >= 12
    assert all(max(g) >= 4 and abs(g[0] - g[1]) >= 2 for g in games)
    assert sum(g[0] > g[1] for g in games) == match[-1]["state"][-1, -2]
    game.load(match[-1]["start"])
    for a in match[-1]["action"]:
        assert not game.match_over()
        game.step(a)
    assert game.match_over()
    assert max(sets_won(game.pb.memory[GAMES_PLAYER], game.pb.memory[GAMES_COMPUTER])) == 2


def test_the_points_of_a_match_follow_each_other_without_a_gap(match):
    for a, b in zip(match, match[1:]):
        assert np.array_equal(a["frames"][-1], b["frames"][0]) and np.array_equal(a["state"][-1], b["state"][0])
        assert b["meta"]["index"] == a["meta"]["index"] + 1 and b["meta"]["session"] == a["meta"]["session"]
    assert match[0]["meta"] == {**match[0]["meta"], "source": "random", "match": 0, "index": 0, "level": 1,
                                "seed": 0, "cut": False, "frame_skip": 3}


def test_every_point_replays_bit_exactly_and_a_changed_action_is_noticed(match, game):
    assert all(replay(game, ep) == [] for ep in match[:12])
    ep = {**match[3], "action": match[3]["action"].copy()}
    ep["action"][5:40, BUTTONS.index("left")] *= -1
    assert "frames" in replay(game, ep)


def test_play_stops_at_its_limits_and_cuts_open_points(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(max_point_steps=40, rom=str(CONFIG.parents[1] / cfg["rom"]))
    (tmp_path / "game.yaml").write_text(yaml.safe_dump(cfg))
    game = Tennis(tmp_path / "game.yaml")
    policy = RandomPlayer(game.cfg["random"])
    eps = list(play(game, policy, 0, "random", "s", points=3))
    assert [len(e["action"]) for e in eps] == [40, 40, 40]  # no point is decided in two seconds
    assert all(e["meta"]["cut"] and not e["reward"].any() for e in eps)
    assert np.array_equal(eps[0]["frames"][-1], eps[1]["frames"][0])
    assert sum(len(e["action"]) for e in play(game, policy, 0, "random", "s", steps=100)) == 120

    class Quits(RandomPlayer):
        def act(self, obs, n=[0]):
            n[0] += 1
            return None if n[0] > 55 else super().act(obs)

    eps = list(play(game, Quits(game.cfg["random"]), 0, "human", "s"))
    assert [len(e["action"]) for e in eps] == [40, 15] and eps[1]["meta"]["cut"]  # the open point is kept
    game.close()


def test_points_are_counted_across_matches():
    class Short:  # a match of two points of two steps each
        cfg, level, config_hash = {"max_point_steps": 9, "frame_skip": 3}, 1, "h"

        def reset(self, seed, level=None):
            self.t = 0
            return {"frame": np.zeros((2, 2), np.uint8), "state": np.zeros(1)}

        def save(self):
            return b""

        def step(self, action, on_frame=None):
            self.t += 1
            return ({"frame": np.zeros((2, 2), np.uint8), "state": np.zeros(1)},
                    {"action": action, "reward": -(self.t % 2 == 0), "match_over": self.t >= 4})

    class Still:
        def reset(self, seed):
            pass

        def act(self, obs):
            return -np.ones(6, np.float32)

    eps = list(play(Short(), Still(), 7, "agent", "s", points=5))
    assert [(e["meta"]["match"], e["meta"]["index"], e["meta"]["seed"]) for e in eps] == [
        (0, 0, 7), (0, 1, 7), (1, 0, 8), (1, 1, 8), (2, 0, 9)]


def test_the_random_player_uses_every_button_and_repeats_with_its_seed(game):
    p = RandomPlayer(game.cfg["random"])
    runs = []
    for seed in (0, 0, 1):
        p.reset(seed)
        runs.append(np.stack([p.act(None) for _ in range(2000)]))
    assert np.array_equal(runs[0], runs[1]) and not np.array_equal(runs[0], runs[2])
    held = (runs[0] > 0).mean(0)
    assert (held > 0.02).all() and (held < 0.5).all() and set(np.unique(runs[0])) == {-1, 1}
    presses = ((runs[0][1:, 0] > 0) & (runs[0][:-1, 0] < 0)).sum()
    assert (runs[0][:, 0] > 0).sum() / presses > 4  # a direction is held for several steps


# --- episodes on disk ----------------------------------------------------------------------------------------------

def test_episode_round_trip_and_validation(match, tmp_path):
    episode.save(tmp_path / "e.npz", match[0])
    back = episode.load(tmp_path / "e.npz")
    assert all(np.array_equal(back[k], match[0][k]) for k in episode.SHAPES)
    assert back["start"] == match[0]["start"] and back["meta"] == match[0]["meta"]
    for change in ({"frames": match[0]["frames"][:-1]}, {"action": match[0]["action"] * 0},
                   {"reward": np.roll(match[0]["reward"], 1)}, {"meta": {**match[0]["meta"], "cut": True}},
                   {"state": match[0]["state"].astype(np.float64)}, {"meta": {"source": "random"}}):
        with pytest.raises(ValueError):
            episode.validate({**match[0], **change})


def test_a_dataset_grows_over_sittings_and_refuses_another_cartridge(match, tmp_path):
    d = Dataset(tmp_path / "d", CONFIG, "abc")
    d.add(match[0])
    d.add(match[1])
    again = Dataset(tmp_path / "d", CONFIG, "abc")  # the next sitting
    again.add(match[2])
    listed = json.loads((tmp_path / "d" / "manifest.json").read_text())["episodes"]
    assert [e["file"] for e in listed] == ["ep_000000.npz", "ep_000001.npz", "ep_000002.npz"]
    assert [e["steps"] for e in listed] == [len(m["action"]) for m in match[:3]]
    assert [e["reward"] for e in listed] == [int(m["reward"][-1]) for m in match[:3]]
    assert np.array_equal(again.load(2)["frames"], match[2]["frames"])
    assert (tmp_path / "d" / "config.yaml").read_text() == CONFIG.read_text()
    with pytest.raises(ValueError):
        Dataset(tmp_path / "d", CONFIG, "other")


# --- the window ----------------------------------------------------------------------------------------------------

def key(kind, k):
    pygame.event.post(pygame.event.Event(kind, key=k))


def test_window_turns_keys_into_buttons_and_pauses_and_closes():
    w = Window(scale=1, realtime=False)
    assert w.act(None).tolist() == [-1] * 6
    key(pygame.KEYDOWN, pygame.K_LEFT)
    key(pygame.KEYDOWN, pygame.K_x)
    assert w.act(None).tolist() == [-1, -1, 1, -1, 1, -1]
    key(pygame.KEYUP, pygame.K_x)
    key(pygame.KEYDOWN, pygame.K_z)
    key(pygame.KEYDOWN, pygame.K_UP)
    assert w.act(None).tolist() == [1, -1, 1, -1, -1, 1]
    w.show(np.full((144, 160, 3), 170, np.uint8))
    assert tuple(w.surface.get_at((80, 70)))[:3] == (170, 170, 170)
    key(pygame.KEYDOWN, pygame.K_p)   # pause ...
    key(pygame.KEYDOWN, pygame.K_p)   # ... and continue: act() returns only then
    assert w.act(None) is not None and not w.paused
    key(pygame.KEYDOWN, pygame.K_ESCAPE)
    assert w.act(None) is None and w.closed
    w.close()


def test_a_human_sitting_is_recorded_until_the_window_closes(game):
    w = Window(scale=1, realtime=False)
    steps = [0]

    def act(obs, real=w.act):  # the "human": A at step 5, left from step 10, Esc at step 30
        steps[0] += 1
        for at, kind, k in ((5, pygame.KEYDOWN, pygame.K_x), (8, pygame.KEYUP, pygame.K_x),
                            (10, pygame.KEYDOWN, pygame.K_LEFT), (30, pygame.KEYDOWN, pygame.K_ESCAPE)):
            if steps[0] == at:
                key(kind, k)
        return real(obs)

    w.act = act
    eps = list(play(game, w, 0, "human", "sitting", on_frame=w.show))
    w.close()
    assert len(eps) == 1 and eps[0]["meta"]["cut"] and eps[0]["meta"]["source"] == "human"
    a = eps[0]["action"]
    assert len(a) == 29 and (a[4:7, 4] == 1).all() and (a[9:, 2] == 1).all() and (a[:4] == -1).all()
    assert replay(game, eps[0]) == []


# --- the report ----------------------------------------------------------------------------------------------------

def test_report_counts_what_was_played(match, tmp_path):
    d = Dataset(tmp_path / "r", CONFIG, "abc")
    for ep in match[:6]:
        d.add(ep)
    e = Dataset(tmp_path / "h", CONFIG, "abc")
    e.add({**match[6], "meta": {**match[6]["meta"], "source": "human"}})
    metrics, arrays = measure([tmp_path / "r", tmp_path / "h"])
    lost = sum(ep["reward"][-1] < 0 for ep in match[:6])
    steps = sum(len(ep["action"]) for ep in match[:6])
    assert metrics["random"]["episodes"] == 6 and metrics["random"]["steps"] == steps
    assert metrics["random"]["points_lost"] == lost and metrics["random"]["points_won"] == 6 - lost
    assert metrics["human"]["episodes"] == 1 and metrics["all"]["steps"] == steps + len(match[6]["action"])
    assert metrics["random"]["minutes"] == round(steps * 3 / 59.7275 / 60, 1)
    held = np.concatenate([ep["action"] for ep in match[:6]]) > 0
    assert metrics["random"]["held"]["a"] == round(float(held[:, 4].mean()), 3)
    assert metrics["random"]["no_button"] == round(float((~held.any(1)).mean()), 3)
    assert 0.5 < metrics["all"]["ball_on_screen"] <= 1
    draw(metrics, arrays, tmp_path / "report.png")
    assert (tmp_path / "report.png").stat().st_size > 10_000
