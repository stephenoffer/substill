"""Draw docs/assets/substill.gif, the README's four-step picture of LRD.

pip install matplotlib pillow && python scripts/make_overview_gif.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#c9c8c2"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
STEPS = [
    (
        "Profile",
        "Run calibration data through\nthe teacher. Find the few\n"
        "directions V its activations use.",
    ),
    (
        "Restrict",
        "Project every weight onto them:\nW_s = Vᵀ W V. The student starts\n"
        "as the teacher, seen through\nfewer dimensions.",
    ),
    (
        "Train",
        "Rotate V (kept orthonormal) and\nthe student's weights together\n"
        "to match the teacher's outputs.",
    ),
    (
        "Fold",
        "Fold V into the weights. The\nstudent is a plain, smaller\nmodel: nothing custom to run.",
    ),
]
MOVE, HOLD, MS = 30, 14, 80  # frames animating, frames holding, ms per frame
PCA_DEG, LEARNED_DEG = 30.0, 14.0

rng = np.random.default_rng(0)
cloud = rng.normal(size=(170, 2)) * [1.0, 0.3]
cloud = cloud @ np.array([[np.cos(0.52), np.sin(0.52)], [-np.sin(0.52), np.cos(0.52)]])
W = rng.normal(size=(8, 8))
V = np.linalg.qr(rng.normal(size=(8, 4)))[0]
maps = {c: LinearSegmentedColormap.from_list(c, [SURFACE, c]) for c in (BLUE, ORANGE, AQUA)}


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def chips(fig, active):
    for i, (name, _) in enumerate(STEPS):
        x = 0.05 + i * 0.235
        done, now = i < active, i == active
        fig.patches.append(
            FancyBboxPatch(
                (x, 0.83),
                0.19,
                0.11,
                boxstyle="round,pad=0,rounding_size=0.02",
                transform=fig.transFigure,
                linewidth=1.5,
                facecolor=BLUE if now else SURFACE,
                edgecolor=BLUE if now or done else MUTED,
            )
        )
        fig.text(
            x + 0.095,
            0.885,
            f"{i + 1}  {name}",
            ha="center",
            va="center",
            fontsize=13,
            weight="bold",
            color="white" if now else BLUE if done else INK2,
        )
        if i < 3:
            fig.text(x + 0.2125, 0.885, "›", ha="center", va="center", fontsize=18, color=MUTED)


def line(ax, deg, color, style="-", label=None, length=2.6):
    d = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))]) * length
    ax.plot([-d[0], d[0]], [-d[1], d[1]], style, color=color, lw=2.5, solid_capstyle="round")
    if label:
        ax.text(d[0] * 1.02, d[1] * 1.02 + 0.12, label, color=color, fontsize=12, weight="bold")


def profile(ax, t):
    ax.set(xlim=(-3.2, 3.6), ylim=(-2.0, 2.0))
    n = int(len(cloud) * ease(t / 0.6))
    ax.scatter(*cloud[:n].T, s=14, color=BLUE, alpha=0.55, linewidths=0)
    if t > 0.6:
        line(ax, PCA_DEG, ORANGE, label="V", length=2.6 * ease((t - 0.6) / 0.35))


def matrix(ax, M, x, y, cmap, alpha, label):
    h, w = M.shape
    c = 0.2
    ax.imshow(
        np.abs(M),
        cmap=cmap,
        vmin=0,
        vmax=np.abs(M).max(),
        alpha=alpha,
        extent=(x, x + w * c, y - h * c / 2, y + h * c / 2),
        interpolation="nearest",
    )
    ax.add_patch(
        Rectangle((x, y - h * c / 2), w * c, h * c, fill=False, ec=INK2, lw=1, alpha=alpha)
    )
    ax.text(
        x + w * c / 2, y - h * c / 2 - 0.28, label, ha="center", fontsize=12, color=INK, alpha=alpha
    )
    return x + w * c


def restrict(ax, t):
    ax.set(xlim=(0, 6.8), ylim=(-1.6, 1.6))
    a_w, a_v, a_s = ease(t / 0.25), ease((t - 0.25) / 0.3), ease((t - 0.6) / 0.3)
    x = matrix(ax, V.T, 0.15, 0, maps[ORANGE], a_v, "Vᵀ")
    x = matrix(ax, W, x + 0.15, 0, maps[BLUE], a_w, "W  (teacher)")
    x = matrix(ax, V, x + 0.15, 0, maps[ORANGE], a_v, "V")
    ax.text(x + 0.3, 0, "=", fontsize=22, ha="center", va="center", color=INK2, alpha=a_s)
    matrix(ax, V.T @ W @ V, x + 0.6, 0, maps[AQUA], a_s, "W_s  (student)")


def train(ax, t, fig):
    ax.set(xlim=(-3.2, 3.6), ylim=(-2.0, 2.0))
    ax.scatter(*cloud.T, s=14, color=BLUE, alpha=0.25, linewidths=0)
    line(ax, PCA_DEG, MUTED, "--", "start")
    line(ax, PCA_DEG + (LEARNED_DEG - PCA_DEG) * ease(t / 0.85), ORANGE, label="V")
    inset = fig.add_axes((0.6, 0.1, 0.3, 0.22), facecolor=SURFACE)
    steps = np.linspace(0, 1, 60)
    loss = 0.25 + 0.75 * np.exp(-4.5 * steps)
    k = max(2, int(len(steps) * ease(t / 0.85)))
    inset.plot(steps[:k], loss[:k], color=ORANGE, lw=2)
    inset.set(xlim=(0, 1), ylim=(0, 1.1), xticks=[], yticks=[])
    inset.set_title("loss to teacher", fontsize=10, color=INK2)
    for s in inset.spines.values():
        s.set_color(MUTED)


def fold(ax, t):
    ax.set(xlim=(0, 6.8), ylim=(-1.6, 1.6))
    shrink = 1 - 0.5 * ease(t / 0.7)
    for i in range(6):
        y = -1.05 + i * 0.36
        ax.add_patch(Rectangle((0.3, y), 2.4, 0.26, color=BLUE, alpha=0.85))
        ax.add_patch(
            Rectangle((3.9 + 1.2 * (1 - shrink), y), 2.4 * shrink, 0.26, color=AQUA, alpha=0.9)
        )
    ax.text(1.5, -1.42, "teacher", ha="center", fontsize=12, color=INK)
    ax.text(5.1, -1.42, "student", ha="center", fontsize=12, color=INK)
    ax.text(3.3, 0.0, "→", ha="center", va="center", fontsize=24, color=INK2)


def frame(step, t):
    fig = plt.figure(figsize=(9, 4.2), dpi=100, facecolor=SURFACE)
    chips(fig, step)
    ax = fig.add_axes((0.04, 0.06, 0.56, 0.7))
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    if step == 2:
        train(ax, t, fig)
    else:
        [profile, restrict, None, fold][step](ax, t)
    fig.text(0.6, 0.7, STEPS[step][1], fontsize=12.5, color=INK, va="top", linespacing=1.6)
    fig.canvas.draw()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert(
        "RGB"
    )
    plt.close(fig)
    return img


def main():
    frames = [frame(s, i / MOVE) for s in range(4) for i in range(MOVE + HOLD)]
    sample = Image.new("RGB", (frames[0].width, frames[0].height * 4))
    for s in range(4):
        sample.paste(frames[(s + 1) * (MOVE + HOLD) - 1], (0, s * frames[0].height))
    palette = sample.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    out = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    path = Path(__file__).parents[1] / "docs" / "assets" / "substill.gif"
    out[0].save(path, save_all=True, append_images=out[1:], duration=MS, loop=0, optimize=True)
    print(path, f"{path.stat().st_size / 1e6:.2f} MB, {len(out)} frames")


if __name__ == "__main__":
    main()
