"""Draw the README and docs figures into docs/assets/, each in a light and a -dark variant.

Charts read docs/results/capacity_2026-12-22.json, so they show the measured numbers.

pip install matplotlib pillow && python scripts/make_figures.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).parents[1]
ASSETS = ROOT / "docs" / "assets"
RESULTS = json.loads((ROOT / "docs" / "results" / "capacity_2026-12-22.json").read_text())
THEMES = {  # the dataviz reference palette, light and dark steps
    "light": {
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#c9c8c2",
        "grid": "#e8e7e2",
        "blue": "#2a78d6",
        "orange": "#eb6834",
        "aqua": "#1baf7a",
    },
    "dark": {
        "surface": "#1a1a19",
        "ink": "#f0efec",
        "ink2": "#c3c2b7",
        "muted": "#5c5b56",
        "grid": "#2e2e2b",
        "blue": "#3987e5",
        "orange": "#d95926",
        "aqua": "#199e70",
    },
}
MOVE, HOLD, MS = 30, 14, 80  # animation: frames moving, frames holding, ms per frame
C = THEMES["light"]  # current theme, set by draw_all


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def chips(fig, names, active):
    width = 0.94 / len(names)
    for i, name in enumerate(names):
        x = 0.05 + i * width
        done, now = i < active, i == active
        fig.patches.append(
            FancyBboxPatch(
                (x, 0.83),
                width - 0.045,
                0.11,
                boxstyle="round,pad=0,rounding_size=0.02",
                transform=fig.transFigure,
                linewidth=1.5,
                facecolor=C["blue"] if now else C["surface"],
                edgecolor=C["blue"] if now or done else C["muted"],
            )
        )
        color = "white" if now else C["blue"] if done else C["ink2"]
        fig.text(
            x + (width - 0.045) / 2,
            0.885,
            f"{i + 1}  {name}",
            ha="center",
            va="center",
            fontsize=13,
            weight="bold",
            color=color,
        )
        if i < len(names) - 1:
            fig.text(
                x + width - 0.0225,
                0.885,
                "›",
                ha="center",
                va="center",
                fontsize=18,
                color=C["muted"],
            )


def animation(name, steps, draw):
    """steps: [(chip, caption)]; draw(ax, fig, step, t) paints one frame's visual."""
    frames = []
    for s in range(len(steps)):
        for i in range(MOVE + HOLD):
            fig = plt.figure(figsize=(9, 4.2), dpi=100, facecolor=C["surface"])
            chips(fig, [c for c, _ in steps], s)
            ax = fig.add_axes((0.04, 0.06, 0.56, 0.7))
            ax.set_facecolor(C["surface"])
            ax.axis("off")
            draw(ax, fig, s, i / MOVE)
            fig.text(
                0.6, 0.7, steps[s][1], fontsize=12.5, color=C["ink"], va="top", linespacing=1.6
            )
            fig.canvas.draw()
            rgba = fig.canvas.buffer_rgba()
            frames.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), rgba))
            plt.close(fig)
    frames = [f.convert("RGB") for f in frames]
    sheet = Image.new("RGB", (frames[0].width, frames[0].height * len(steps)))
    for s in range(len(steps)):
        sheet.paste(frames[(s + 1) * (MOVE + HOLD) - 1], (0, s * frames[0].height))
    palette = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    out = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    out[0].save(name, save_all=True, append_images=out[1:], duration=MS, loop=0, optimize=True)


# --- the LRD overview ---------------------------------------------------------------------

rng = np.random.default_rng(0)
CLOUD = rng.normal(size=(170, 2)) * [1.0, 0.3]
CLOUD = CLOUD @ np.array([[np.cos(0.52), np.sin(0.52)], [-np.sin(0.52), np.cos(0.52)]])
W = rng.normal(size=(8, 8))
V = np.linalg.qr(rng.normal(size=(8, 4)))[0]
PCA_DEG, LEARNED_DEG = 30.0, 14.0
OVERVIEW = [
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


def line(ax, deg, color, style="-", label=None, length=2.6):
    d = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))]) * length
    ax.plot([-d[0], d[0]], [-d[1], d[1]], style, color=color, lw=2.5, solid_capstyle="round")
    if label:
        ax.text(d[0] * 1.02, d[1] * 1.02 + 0.12, label, color=color, fontsize=12, weight="bold")


def matrix(ax, M, x, y, color, alpha, label):
    h, w = M.shape
    c = 0.2
    cmap = LinearSegmentedColormap.from_list(color, [C["surface"], color])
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
        Rectangle((x, y - h * c / 2), w * c, h * c, fill=False, ec=C["ink2"], lw=1, alpha=alpha)
    )
    ax.text(
        x + w * c / 2,
        y - h * c / 2 - 0.28,
        label,
        ha="center",
        fontsize=12,
        color=C["ink"],
        alpha=alpha,
    )
    return x + w * c


def layers(ax, t, left_color, right_color, shrink_to):
    shrink = 1 - (1 - shrink_to) * ease(t / 0.7)
    for i in range(6):
        y = -1.05 + i * 0.36
        ax.add_patch(Rectangle((0.3, y), 2.4, 0.26, color=left_color, alpha=0.85))
        ax.add_patch(
            Rectangle(
                (3.9 + 1.2 * (1 - shrink), y), 2.4 * shrink, 0.26, color=right_color, alpha=0.9
            )
        )
    ax.text(1.5, -1.42, "teacher", ha="center", fontsize=12, color=C["ink"])
    ax.text(5.1, -1.42, "student", ha="center", fontsize=12, color=C["ink"])
    ax.text(3.3, 0.0, "→", ha="center", va="center", fontsize=24, color=C["ink2"])


def overview(ax, fig, step, t):
    if step in (0, 2):
        ax.set(xlim=(-3.2, 3.6), ylim=(-2.0, 2.0))
    else:
        ax.set(xlim=(0, 6.8), ylim=(-1.6, 1.6))
    if step == 0:
        n = int(len(CLOUD) * ease(t / 0.6))
        ax.scatter(*CLOUD[:n].T, s=14, color=C["blue"], alpha=0.55, linewidths=0)
        if t > 0.6:
            line(ax, PCA_DEG, C["orange"], label="V", length=2.6 * ease((t - 0.6) / 0.35))
    elif step == 1:
        a_w, a_v, a_s = ease(t / 0.25), ease((t - 0.25) / 0.3), ease((t - 0.6) / 0.3)
        x = matrix(ax, V.T, 0.15, 0, C["orange"], a_v, "Vᵀ")
        x = matrix(ax, W, x + 0.15, 0, C["blue"], a_w, "W  (teacher)")
        x = matrix(ax, V, x + 0.15, 0, C["orange"], a_v, "V")
        ax.text(x + 0.3, 0, "=", fontsize=22, ha="center", va="center", color=C["ink2"], alpha=a_s)
        matrix(ax, V.T @ W @ V, x + 0.6, 0, C["aqua"], a_s, "W_s  (student)")
    elif step == 2:
        ax.scatter(*CLOUD.T, s=14, color=C["blue"], alpha=0.25, linewidths=0)
        line(ax, PCA_DEG, C["muted"], "--", "start")
        line(ax, PCA_DEG + (LEARNED_DEG - PCA_DEG) * ease(t / 0.85), C["orange"], label="V")
        inset = fig.add_axes((0.6, 0.1, 0.3, 0.22), facecolor=C["surface"])
        steps = np.linspace(0, 1, 60)
        loss = 0.25 + 0.75 * np.exp(-4.5 * steps)
        k = max(2, int(len(steps) * ease(t / 0.85)))
        inset.plot(steps[:k], loss[:k], color=C["orange"], lw=2)
        inset.set(xlim=(0, 1), ylim=(0, 1.1), xticks=[], yticks=[])
        inset.set_title("loss to teacher", fontsize=10, color=C["ink2"])
        for s in inset.spines.values():
            s.set_color(C["muted"])
    else:
        layers(ax, t, C["blue"], C["aqua"], 0.5)


# --- MLP narrowing, with SmolVLA's measured errors -----------------------------------------

ARMS = RESULTS["smolvla_compression"]["arms"]
ERR = [
    ARMS[k]["test"]["mean_teacher_mse"]
    for k in ("halved_energy_no_refit", "halved_energy_refit", "recovered_multi")
]
UNITS = np.random.default_rng(3).gamma(1.4, 1.0, 16) + 0.15
KEEP = set(np.argsort(UNITS)[-8:])
NARROW = [
    ("Score", "Run calibration data. Score each\nhidden unit by the output energy\nit writes."),
    (
        "Keep",
        "Keep the half that writes the most.\nCutting alone leaves a large error\n"
        "in SmolVLA's actions.",
    ),
    (
        "Refit",
        "Refit the layer's output weights so\nthe kept units cover for the\n"
        f"dropped ones: {ERR[0] / ERR[1]:.0f}× less error,\nbefore any training.",
    ),
    (
        "Recover",
        "Distill against the original, in\ntwo stages. SmolVLA ends 39%\n"
        "smaller, its actions close to\nthe full policy's.",
    ),
]


def narrowing(ax, fig, step, t):
    ax.set(xlim=(0, 10), ylim=(-0.2, 10))
    grow = ease(t / 0.8) if step == 0 else 1.0
    fade = ease(t / 0.6) if step == 1 else float(step > 1)
    tint = ease(t / 0.6) if step == 2 else float(step > 2)
    top = UNITS.max()
    for j, u in enumerate(UNITS):
        kept = j in KEEP
        color = C["blue"] if kept or fade == 0 else C["muted"]
        if kept and tint:
            color = C["aqua"]
        alpha = 0.9 if kept else 0.9 - 0.55 * fade
        ax.add_patch(
            Rectangle((0.3 + j * 0.6, 4.2), 0.45, 5.2 * grow * u / top, color=color, alpha=alpha)
        )
    ax.text(0.3, 3.5, "hidden units, by output energy", fontsize=11, color=C["ink2"])
    if step == 0:
        return
    # error meter: action MSE to the full policy, linear scale
    start, end = {1: (0.0, ERR[0]), 2: (ERR[0], ERR[1]), 3: (ERR[1], ERR[2])}[step]
    value = start + (end - start) * ease(t / 0.7)
    ax.text(0.3, 2.35, "action error to the full policy", fontsize=11, color=C["ink2"])
    ax.add_patch(Rectangle((0.3, 0.6), 9.4, 1.2, color=C["grid"]))
    ax.add_patch(
        Rectangle(
            (0.3, 0.6), 9.4 * value / 0.45, 1.2, color=C["orange"] if step == 1 else C["aqua"]
        )
    )
    ax.text(
        0.3 + 9.4 * value / 0.45 + 0.2,
        1.2,
        f"{value:.3f}",
        va="center",
        fontsize=14,
        weight="bold",
        color=C["ink"],
    )


# --- result charts -----------------------------------------------------------------------


def style(ax):
    ax.set_facecolor(C["surface"])
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(C["muted"])
    ax.tick_params(colors=C["ink2"], labelsize=10, length=0)
    ax.grid(axis="x", color=C["grid"], lw=1)
    ax.set_axisbelow(True)


def vla_chart(path):
    vla = RESULTS["smolvla_compression"]
    lat = vla["latency_seconds_batch1"]
    teacher, small = vla["teacher_parameters"], ARMS["recovered_multi"]["parameters"]
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(10, 3.4),
        dpi=200,
        facecolor=C["surface"],
        gridspec_kw={"wspace": 0.75, "left": 0.13, "right": 0.97, "top": 0.8, "bottom": 0.17},
    )
    rows = [
        ("Parameters", small / teacher, f"{small / 1e6:.0f}M of {teacher / 1e6:.0f}M"),
        (
            "CPU latency",
            lat["halved"]["cpu"] / lat["teacher"]["cpu"],
            f"{lat['halved']['cpu']:.2f} s vs {lat['teacher']['cpu']:.2f} s",
        ),
        (
            "GPU latency",
            lat["halved"]["gpu"] / lat["teacher"]["gpu"],
            f"{lat['halved']['gpu']:.3f} s vs {lat['teacher']['gpu']:.3f} s",
        ),
    ]
    style(a)
    y = np.arange(len(rows))[::-1]
    a.barh(y, [r[1] * 100 for r in rows], height=0.5, color=C["blue"])
    for yi, (_, frac, text) in zip(y, rows, strict=True):
        a.text(
            frac * 100 - 2,
            yi,
            f"−{(1 - frac) * 100:.1f}%",
            ha="right",
            va="center",
            fontsize=11,
            weight="bold",
            color="white",
        )
        a.text(106, yi, text, va="center", fontsize=10, color=C["ink2"])
    a.axvline(100, color=C["ink2"], lw=1.2, ls="--")
    a.set(yticks=y, yticklabels=[r[0] for r in rows], xlim=(0, 175), xticks=[0, 50, 100])
    a.set_xticklabels(["0%", "50%", "100% = full"])
    a.tick_params(axis="y", labelsize=11, labelcolor=C["ink"])
    a.set_title("Smaller and faster", loc="left", fontsize=13, weight="bold", color=C["ink"])

    style(b)
    arms = [
        ("Cut only", "halved_energy_no_refit"),
        ("Cut + refit", "halved_energy_refit"),
        ("Random cut + distill", "recovered_random"),
        ("substill: cut + refit\n+ distill", "recovered_multi"),
    ]
    vals = [ARMS[k]["test"]["mean_teacher_mse"] for _, k in arms]
    y = np.arange(len(arms))[::-1]
    colors = [C["muted"]] * 3 + [C["blue"]]
    b.barh(y, vals, height=0.5, color=colors)
    for yi, v in zip(y, vals, strict=True):
        b.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=10, color=C["ink"])
    b.set(yticks=y, yticklabels=[n for n, _ in arms], xlim=(0, 0.5))
    b.tick_params(axis="y", labelsize=11, labelcolor=C["ink"])
    b.set_title("Close to the full policy", loc="left", fontsize=13, weight="bold", color=C["ink"])
    b.set_xlabel(
        "action error to the full policy (MSE, lower is better)", fontsize=9, color=C["ink2"]
    )
    fig.suptitle(
        "SmolVLA (450M), SO-100 pick-and-place, 30 held-out episodes",
        x=0.02,
        ha="left",
        fontsize=10,
        color=C["ink2"],
    )
    fig.savefig(path, facecolor=C["surface"])
    plt.close(fig)


def llm_chart(path):
    runs = RESULTS["permanence_small_batch"]["runs"]
    base = {
        2048: [f"energy/seed{s}/steps2048" for s in range(3)],
        8192: [
            "energy/seed0/steps8192/guard",
            "energy/seed1/steps8192",
            "energy/seed2/steps8192/no-bos-row",
        ],
    }
    ours = {n: [f"lrd/seed{s}/steps{n}/lr0.0002" for s in range(3)] for n in (2048, 8192)}
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 2.9),
        dpi=200,
        facecolor=C["surface"],
        gridspec_kw={"wspace": 0.12, "left": 0.17, "right": 0.97, "top": 0.72, "bottom": 0.2},
    )
    for ax, n in zip(axes, (2048, 8192), strict=True):
        style(ax)
        rows = [("Prune, then distill", base[n], C["orange"]), ("substill", ours[n], C["blue"])]
        for yi, (_, keys, color) in zip((1, 0), rows, strict=True):
            ppl = [runs[k]["wiki"]["ppl"]["base"] for k in keys]
            ax.scatter(
                ppl, [yi] * 3, s=90, color=color, edgecolors=C["surface"], linewidths=2, zorder=3
            )
            ax.text(
                np.mean(ppl),
                yi + 0.32,
                f"{np.mean(ppl):.1f}",
                ha="center",
                fontsize=11,
                weight="bold",
                color=C["ink"],
            )
        ax.set(yticks=[1, 0], ylim=(-0.5, 1.7))
        ax.set_yticklabels([r[0] for r in rows] if n == 2048 else [], fontsize=11, color=C["ink"])
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo - 0.6, hi + 0.6)
        ax.set_title(f"after {n:,} steps", loc="left", fontsize=12, weight="bold", color=C["ink"])
        ax.set_xlabel("perplexity, lower is better (one dot per seed)", fontsize=9, color=C["ink2"])
    fig.suptitle(
        "Llama-160M compressed 3.07× to 53M parameters, WikiText-2: every substill "
        "seed beats every baseline seed",
        x=0.02,
        ha="left",
        fontsize=10,
        color=C["ink2"],
    )
    fig.savefig(path, facecolor=C["surface"])
    plt.close(fig)


def draw_all():
    global C
    for theme, colors in THEMES.items():
        C = colors
        suffix = "" if theme == "light" else "-dark"
        animation(ASSETS / f"substill{suffix}.gif", OVERVIEW, overview)
        animation(ASSETS / f"mlp_narrowing{suffix}.gif", NARROW, narrowing)
        vla_chart(ASSETS / f"results_vla{suffix}.png")
        llm_chart(ASSETS / f"results_llm{suffix}.png")
    for p in sorted(ASSETS.iterdir()):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    draw_all()
