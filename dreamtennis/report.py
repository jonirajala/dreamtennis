"""Numbers and a picture that describe datasets before anything is trained on them."""
import numpy as np

from dreamtennis.episode import Dataset
from dreamtennis.game import BUTTONS, STATE

RATE = 59.7275  # emulator frames per second


def measure(dataset_dirs):
    """Per source (human, random, agent) and for "all": steps, minutes, points won and lost, cut episodes, how often
    each button is held, the share of steps with no button, and the share of frames that show the ball. Also the
    arrays the picture needs: point lengths, ball and player positions."""
    eps = [d.load(i) for d in map(Dataset, dataset_dirs) for i in range(len(d.episodes()))]
    out, arrays = {}, {}
    for src in ("all", *sorted({e["meta"]["source"] for e in eps})):
        mine = [e for e in eps if src in ("all", e["meta"]["source"])]
        action = np.concatenate([e["action"] for e in mine]) > 0
        state = np.concatenate([e["state"][1:] for e in mine])
        ball = state[:, [STATE.index("ball_x"), STATE.index("ball_y")]]
        seen = (ball[:, 0] >= 0) & (ball[:, 0] < 160) & (ball[:, 1] >= 0) & (ball[:, 1] < 144)
        last = np.array([e["reward"][-1] for e in mine])
        out[src] = {"episodes": len(mine), "steps": int(len(action)),
                    "minutes": round(len(action) * mine[0]["meta"]["frame_skip"] / RATE / 60, 1),
                    "points_won": int((last > 0).sum()), "points_lost": int((last < 0).sum()),
                    "cut": int((last == 0).sum()),
                    "held": {b: round(float(action[:, i].mean()), 3) for i, b in enumerate(BUTTONS)},
                    "no_button": round(float((~action.any(1)).mean()), 3),
                    "ball_on_screen": round(float(seen.mean()), 3)}
        arrays[src] = {"lengths": np.array([len(e["action"]) for e in mine]), "ball": ball[seen],
                       "player": state[:, [STATE.index("player_x"), STATE.index("player_y")]]}
    return out, arrays


def draw(metrics, arrays, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sources = [s for s in metrics if s != "all"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    w = 0.8 / len(sources)
    for k, s in enumerate(sources):
        m = metrics[s]
        ax[0, 0].bar(np.arange(len(BUTTONS)) + k * w, [m["held"][b] for b in BUTTONS], w, label=s)
        ax[0, 1].hist(arrays[s]["lengths"] * 3 / RATE, bins=40, range=(0, 40), alpha=0.6, label=s)
        ax[0, 2].bar([k], [m["points_won"] / max(m["points_won"] + m["points_lost"], 1)], label=s)
    ax[0, 0].set_xticks(np.arange(len(BUTTONS)) + 0.4 - w / 2, BUTTONS)
    ax[0, 0].set_title("share of steps each button is held")
    ax[0, 1].set_title("length of a point (s)")
    ax[0, 2].set_title("share of points won")
    ax[0, 2].set_xticks(range(len(sources)), sources)
    ax[0, 2].set_ylim(0, 1)
    for a in (ax[0, 0], ax[0, 1]):
        a.legend()
    for a, key, title in ((ax[1, 0], "ball", "where the ball is on screen (all play)"),
                          (ax[1, 1], "player", "where the player is on screen (all play)")):
        xy = arrays["all"][key]
        a.hist2d(xy[:, 0], xy[:, 1], bins=(40, 36), range=((0, 160), (0, 144)), cmap="magma")
        a.invert_yaxis()
        a.set_title(title)
    ax[1, 2].axis("off")
    lines = [f"{s}: {m['minutes']} min, {m['steps']} steps, {m['episodes']} points "
             f"(won {m['points_won']}, lost {m['points_lost']}, cut {m['cut']})\n"
             f"    no button {m['no_button']:.0%}, ball on screen {m['ball_on_screen']:.0%}"
             for s, m in metrics.items()]
    ax[1, 2].text(0, 1, "\n\n".join(lines), va="top", family="monospace", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)
