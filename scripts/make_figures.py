"""Draw the README and docs figures into docs/assets/, each in a light and a -dark variant.

Charts read docs/results/capacity_2026-12-22.json and docs/results/junk/, so they show the
measured numbers.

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
    ("Measure", "Run sample data through your\nmodel. Find the few directions\nit actually uses."),
    (
        "Shrink",
        "Build a smaller model from the\noriginal's own weights, kept to\n"
        "those directions. It starts from\nwhat the original learned.",
    ),
    (
        "Train",
        "Train the small model to copy\nthe original, adjusting the\ndirections as it learns.",
    ),
    ("Export", "Get back an ordinary, smaller\nPyTorch model. Nothing custom\nto run."),
]


def line(ax, deg, color, style="-", label=None, length=2.6, low=False):
    d = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))]) * length
    ax.plot([-d[0], d[0]], [-d[1], d[1]], style, color=color, lw=2.5, solid_capstyle="round")
    if label and low:
        ax.text(-d[0], -d[1] - 0.38, label, color=color, fontsize=12, weight="bold")
    elif label:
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
    ax.text(1.5, -1.42, "original", ha="center", fontsize=12, color=C["ink"])
    ax.text(5.1, -1.42, "smaller model", ha="center", fontsize=12, color=C["ink"])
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
            line(
                ax, PCA_DEG, C["orange"], "-", "key directions", 2.6 * ease((t - 0.6) / 0.35), True
            )
    elif step == 1:
        a_w, a_v, a_s = ease(t / 0.25), ease((t - 0.25) / 0.3), ease((t - 0.6) / 0.3)
        x = matrix(ax, V.T, 0.15, 0, C["orange"], a_v, "Vᵀ")
        x = matrix(ax, W, x + 0.15, 0, C["blue"], a_w, "original")
        x = matrix(ax, V, x + 0.15, 0, C["orange"], a_v, "V")
        ax.text(x + 0.3, 0, "=", fontsize=22, ha="center", va="center", color=C["ink2"], alpha=a_s)
        matrix(ax, V.T @ W @ V, x + 0.6, 0, C["aqua"], a_s, "smaller")
    elif step == 2:
        ax.scatter(*CLOUD.T, s=14, color=C["blue"], alpha=0.25, linewidths=0)
        line(ax, PCA_DEG, C["muted"], "--", "start")
        line(
            ax,
            PCA_DEG + (LEARNED_DEG - PCA_DEG) * ease(t / 0.85),
            C["orange"],
            "-",
            "learned",
        )
        inset = fig.add_axes((0.6, 0.1, 0.3, 0.22), facecolor=C["surface"])
        steps = np.linspace(0, 1, 60)
        loss = 0.25 + 0.75 * np.exp(-4.5 * steps)
        k = max(2, int(len(steps) * ease(t / 0.85)))
        inset.plot(steps[:k], loss[:k], color=C["orange"], lw=2)
        inset.set(xlim=(0, 1), ylim=(0, 1.1), xticks=[], yticks=[])
        inset.set_title("gap to the original", fontsize=10, color=C["ink2"])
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
    ("Score", "Run sample data through the\nmodel. Measure how much each\nneuron contributes."),
    (
        "Keep",
        "Keep the half that contributes\nmost. Cutting alone changes\nthe robot's actions a lot.",
    ),
    (
        "Refit",
        "Re-solve the layer's output\nweights so the kept neurons\n"
        f"cover for the cut ones: {ERR[0] / ERR[1]:.0f}×\ncloser, before any training.",
    ),
    (
        "Train",
        "Train it to copy the original.\nThe robot policy ends 39%\nsmaller and acts close to\n"
        "the original.",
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
    ax.text(0.3, 3.5, "neurons, by contribution", fontsize=11, color=C["ink2"])
    if step == 0:
        return
    # error meter: action MSE to the full policy, linear scale
    start, end = {1: (0.0, ERR[0]), 2: (ERR[0], ERR[1]), 3: (ERR[1], ERR[2])}[step]
    value = start + (end - start) * ease(t / 0.7)
    ax.text(0.3, 2.35, "difference from the original's actions", fontsize=11, color=C["ink2"])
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
        gridspec_kw={"wspace": 0.75, "left": 0.17, "right": 0.97, "top": 0.8, "bottom": 0.17},
    )
    rows = [
        ("Model size", small / teacher, f"{small / 1e6:.0f}M of {teacher / 1e6:.0f}M"),
        (
            "Response time, CPU",
            lat["halved"]["cpu"] / lat["teacher"]["cpu"],
            f"{lat['halved']['cpu']:.2f} s vs {lat['teacher']['cpu']:.2f} s",
        ),
        (
            "Response time, GPU",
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
    a.set_xticklabels(["0%", "50%", "100% = original"])
    a.tick_params(axis="y", labelsize=11, labelcolor=C["ink"])
    a.set_title("Smaller and faster", loc="left", fontsize=13, weight="bold", color=C["ink"])

    style(b)
    arms = [
        ("Cut in half", "halved_energy_no_refit"),
        ("Cut + refit", "halved_energy_refit"),
        ("Random cut + train", "recovered_random"),
        ("substill: cut + refit\n+ train", "recovered_multi"),
    ]
    vals = [ARMS[k]["test"]["mean_teacher_mse"] for _, k in arms]
    y = np.arange(len(arms))[::-1]
    colors = [C["muted"]] * 3 + [C["blue"]]
    b.barh(y, vals, height=0.5, color=colors)
    for yi, v in zip(y, vals, strict=True):
        b.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=10, color=C["ink"])
    b.set(yticks=y, yticklabels=[n for n, _ in arms], xlim=(0, 0.5))
    b.tick_params(axis="y", labelsize=11, labelcolor=C["ink"])
    b.set_title("Acts like the original", loc="left", fontsize=13, weight="bold", color=C["ink"])
    b.set_xlabel(
        "difference from the original's actions (lower is better)", fontsize=9, color=C["ink2"]
    )
    fig.suptitle(
        "SmolVLA robot policy (450M parameters), tested on 30 recorded pick-and-place episodes",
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
        rows = [
            ("Prune + distill", base[n], C["orange"]),
            ("substill", ours[n], C["blue"]),
        ]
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
        ax.set_title(
            {2048: "Short training", 8192: "Longer training"}[n] + f" ({n:,} steps)",
            loc="left",
            fontsize=12,
            weight="bold",
            color=C["ink"],
        )
        ax.set_xlabel(
            "perplexity: lower is better · one dot per training run", fontsize=9, color=C["ink2"]
        )
    fig.suptitle(
        "Llama-160M shrunk 3× (160M → 53M parameters): substill beats the usual "
        "prune-then-distill approach on every training run",
        x=0.02,
        ha="left",
        fontsize=10,
        color=C["ink2"],
    )
    fig.savefig(path, facecolor=C["surface"])
    plt.close(fig)


# Parameter counts as stated by each model's paper: OpenVLA (arXiv 2406.09246), pi0 (arXiv
# 2410.24164, Section IV: "a total of 3.3 billion parameters"), SmolVLA (arXiv 2506.01844).
VLA_SIZES = [("OpenVLA", 7.0e9), ("π0", 3.3e9), ("SmolVLA", 450e6)]

# Frozen-subspace methods rebuilt and distilled identically: docs/learned_restriction.md, 11b
# and 11f (Llama-160M, 3.07x; mean, sd, runs). Measured before 0.5's learning-rate change.
SVD_METHODS = [
    ("Activation SVD\n(LASER, ASVD)", 74.96, 1.13, 6),
    ("Activation + influence\n(AIR)", 75.00, 1.07, 6),
    ("Whitened SVD\n(SVD-LLM)", 74.97, 1.28, 3),
    ("substill\n(learned subspace)", 71.25, 1.12, 6),
]


def size_chart(path):
    rows = [*VLA_SIZES, ("SmolVLA + substill", ARMS["recovered_multi"]["parameters"])]
    fig, ax = plt.subplots(figsize=(10, 2.6), dpi=200, facecolor=C["surface"])
    fig.subplots_adjust(left=0.2, right=0.97, top=0.74, bottom=0.12)
    style(ax)
    y = np.arange(len(rows))[::-1]
    colors = [C["muted"]] * (len(rows) - 1) + [C["blue"]]
    ax.barh(y, [n / 1e9 for _, n in rows], height=0.55, color=colors)
    for yi, (_, n) in zip(y, rows, strict=True):
        text = f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.0f}M"
        ax.text(n / 1e9 + 0.08, yi, text, va="center", fontsize=11, weight="bold", color=C["ink"])
    ax.set(yticks=y, xlim=(0, 7.8), xticks=[0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_yticklabels([r[0] for r in rows], fontsize=11, color=C["ink"])
    ax.set_xticklabels([f"{t}B" if t else "0" for t in range(8)])
    fig.suptitle(
        "For scale: parameters of open robot policies",
        x=0.02,
        ha="left",
        fontsize=13,
        weight="bold",
        color=C["ink"],
    )
    fig.text(
        0.02,
        0.83,
        "Size only. The compressed policy was compared against SmolVLA, not against these models.",
        fontsize=9,
        color=C["ink2"],
    )
    fig.savefig(path, facecolor=C["surface"])
    plt.close(fig)


def svd_chart(path):
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=200, facecolor=C["surface"])
    fig.subplots_adjust(left=0.24, right=0.97, top=0.76, bottom=0.17)
    style(ax)
    y = np.arange(len(SVD_METHODS))[::-1]
    for yi, (_, mean, sd, _) in zip(y, SVD_METHODS, strict=True):
        ours = yi == 0
        color = C["blue"] if ours else C["ink2"]
        ax.plot([mean - sd, mean + sd], [yi, yi], color=color, lw=2, solid_capstyle="round")
        ax.scatter(
            [mean], [yi], s=110, color=color, edgecolors=C["surface"], linewidths=2, zorder=3
        )
        ax.text(
            mean + sd + 0.2,
            yi,
            f"{mean:.2f}",
            va="center",
            fontsize=11,
            weight="bold" if ours else "normal",
            color=C["ink"],
        )
    ax.set(yticks=y, ylim=(-0.6, len(SVD_METHODS) - 0.4), xlim=(69, 77.5))
    ax.set_yticklabels([m[0] for m in SVD_METHODS], fontsize=10.5, color=C["ink"])
    ax.set_xlabel(
        "perplexity: lower is better · mean ± sd over 6 runs (SVD-LLM: 3)",
        fontsize=9,
        color=C["ink2"],
    )
    fig.suptitle(
        "Every SVD-style method ties. Learning the subspace beats them all.",
        x=0.02,
        ha="left",
        fontsize=13,
        weight="bold",
        color=C["ink"],
    )
    fig.text(
        0.02,
        0.85,
        "Llama-160M shrunk 3×; each method picks the subspace, then all are "
        "distilled identically. Measured before 0.5's learning-rate change.",
        fontsize=9,
        color=C["ink2"],
    )
    fig.savefig(path, facecolor=C["surface"])
    plt.close(fig)


# --- junk: how much of a popular model can be deleted ------------------------------------


def junk_data():
    import sys

    sys.path.insert(0, str(ROOT))
    from scripts.junk import summarize

    return summarize


def junk_chart(path):
    """Quality kept when half of every MLP's units are deleted, no training, one bar a model."""
    sm = junk_data()
    rows = []
    for tag, d in sm.load().items():
        if tag in ("smolvla", "openvla"):
            continue
        r = next(
            r
            for r in d["runs"]
            if r["keep"] == 0.5
            and r["refit"]
            and r["allocation"] == "uniform"
            and r["selection"] == "energy"
        )
        rows.append((sm.NAMES[tag], d["family"], sm.quality(d, r), r["removed_fraction"]))
    rows.sort(key=lambda r: r[2])
    tall = 1.6 + 0.3 * len(rows)
    fig, ax = plt.subplots(figsize=(10, tall), dpi=200, facecolor=C["surface"])
    fig.subplots_adjust(left=0.17, right=0.97, top=1 - 0.92 / tall, bottom=0.55 / tall)
    style(ax)
    y = np.arange(len(rows))
    color = {"vision": C["blue"], "llm": C["orange"]}
    ax.barh(y, [r[2] * 100 for r in rows], height=0.62, color=[color[r[1]] for r in rows])
    for yi, (_, _, q, removed) in zip(y, rows, strict=True):
        ax.text(
            q * 100 + 1,
            yi,
            f"{q:.0%} kept  ·  {removed:.0%} of parameters gone",
            va="center",
            fontsize=9.5,
            color=C["ink"],
        )
    ax.set(yticks=y, xlim=(0, 140), xticks=[0, 25, 50, 75, 100])
    ax.set_yticklabels([r[0] for r in rows], fontsize=10.5, color=C["ink"])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100% = original"])
    ax.set_xlabel(
        "quality kept: ImageNetV2 top-1 (vision) or ARC-Easy and HellaSwag accuracy above chance "
        "(LLMs)",
        fontsize=9,
        color=C["ink2"],
    )
    handles = [plt.Rectangle((0, 0), 1, 1, color=color[k]) for k in ("vision", "llm")]
    ax.legend(
        handles,
        ["Vision models", "Language models"],
        loc="lower right",
        frameon=False,
        fontsize=9.5,
        labelcolor=C["ink"],
    )
    fig.suptitle(
        "Delete half of every MLP, no retraining: vision transformers keep 81–95%, LLMs about half",
        x=0.02,
        ha="left",
        fontsize=13,
        weight="bold",
        color=C["ink"],
    )
    fig.text(
        0.02,
        1 - 0.6 / tall,
        "Units ranked by the output energy they write, output weights refitted by least squares. "
        "Held-out data; nothing trained.",
        fontsize=9,
        color=C["ink2"],
    )
    fig.savefig(path, facecolor=C["surface"])
    plt.close(fig)


def weight_runs():
    """Per LLM: name, substill's sweep [(removed, quality)], and the 50% runs by rule."""
    sm = junk_data()
    out = []
    for f in sorted((ROOT / "docs" / "results" / "junk").glob("*-weights.json")):
        tag = f.stem.removesuffix("-weights")
        d = json.loads(f.read_text())
        if d.get("family", "llm") != "llm" or tag not in sm.NAMES or tag == "openvla":
            continue
        flat = [r for r in d["runs"] if r["pattern"] == "unstructured"]
        sweep = sorted((r["removed_fraction"], r["quality"]) for r in flat if r["how"] == "refit")
        half = {r["how"]: r for r in flat if r["sparsity"] == 0.5}
        out.append((sm.NAMES[tag], sweep, half))
    return out


def weights_chart(path):
    """Half of every decoder weight zeroed, no training: substill against magnitude, per LLM."""
    rows = sorted(weight_runs(), key=lambda r: r[2]["refit"]["quality"])
    sub = [r[2]["refit"]["quality"] * 100 for r in rows]
    mag = [r[2]["magnitude"]["quality"] * 100 for r in rows]
    tall = 1.7 + 0.33 * len(rows)
    fig, ax = plt.subplots(figsize=(10, tall), dpi=200, facecolor=C["surface"])
    fig.subplots_adjust(left=0.2, right=0.97, top=1 - 1.0 / tall, bottom=0.6 / tall)
    style(ax)
    y = np.arange(len(rows))
    ax.hlines(y, mag, sub, color=C["muted"], lw=3, zorder=1)
    ax.scatter(mag, y, s=70, color=C["ink2"], zorder=2, label="magnitude pruning")
    ax.scatter(sub, y, s=90, color=C["orange"], zorder=3, label="substill")
    for yi, a, b in zip(y, mag, sub, strict=True):
        ax.text(b + 1.5, yi, f"{b:.0f}%", va="center", fontsize=10, weight="bold", color=C["ink"])
        ax.text(a - 1.5, yi, f"{a:.0f}%", va="center", ha="right", fontsize=9, color=C["ink2"])
    ax.set(yticks=y, xlim=(0, 108), xticks=[0, 25, 50, 75, 100])
    ax.set_yticklabels([r[0] for r in rows], fontsize=10.5, color=C["ink"])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100% = original"])
    ax.set_xlabel(
        "quality kept: ARC-Easy and HellaSwag accuracy above chance", fontsize=9, color=C["ink2"]
    )
    ax.legend(loc="lower left", frameon=False, fontsize=10, labelcolor=C["ink"])
    fig.suptitle(
        f"Half of every weight gone, no training: substill keeps {min(sub):.0f}–{max(sub):.0f}% "
        f"on all {len(rows)} LLMs",
        x=0.02,
        ha="left",
        fontsize=13,
        weight="bold",
        color=C["ink"],
    )
    fig.text(
        0.02,
        1 - 0.62 / tall,
        f"Magnitude pruning, the usual rule, keeps {min(mag):.0f}–{max(mag):.0f}% of the same "
        "models. Every linear layer of the decoder at 50% sparsity; held-out benchmarks.",
        fontsize=9,
        color=C["ink2"],
    )
    fig.savefig(path, facecolor=C["surface"])
    plt.close(fig)


def weights_animation(path):
    """Substill's single-weight sweep drawn left to right on every LLM, magnitude at the end."""
    runs = weight_runs()
    free = [max((x for x, q in sw if q >= 0.99), default=0) * 100 for _, sw, _ in runs]
    reveal, hold = 46, 26
    frames = []
    for i in range(reveal + hold):
        t = ease(i / (reveal - 1))
        edge = 70 * t
        fig, ax = plt.subplots(figsize=(9, 4.6), dpi=100, facecolor=C["surface"])
        fig.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.13)
        style(ax)
        ax.grid(axis="y", color=C["grid"], lw=1)
        for _, sw, _ in runs:
            x = np.array([0] + [r * 100 for r, _ in sw])
            q = np.array([100] + [v * 100 for _, v in sw])
            xs = np.linspace(0, min(edge, x[-1]), 120)
            ax.plot(xs, np.interp(xs, x, q), color=C["orange"], lw=1.6, alpha=0.8)
        for f, (_, sw, _) in zip(free, runs, strict=True):
            if f and edge >= f:
                q = np.interp(f, [0] + [r * 100 for r, _ in sw], [100] + [v * 100 for _, v in sw])
                ax.scatter(f, q, s=42, color=C["aqua"], zorder=4, edgecolor=C["surface"], lw=1)
        if i >= reveal:
            k = min(1.0, (i - reveal + 1) / 8)
            for _, _, half in runs:
                m = half["magnitude"]
                ax.scatter(
                    m["removed_fraction"] * 100,
                    m["quality"] * 100,
                    marker="x",
                    s=46,
                    color=C["ink2"],
                    alpha=k,
                    lw=1.8,
                )
            ax.text(
                3, 30, "×  magnitude pruning, same 50% cut", fontsize=10.5, color=C["ink2"], alpha=k
            )
        ax.text(
            3,
            10,
            f"●  free cut, quality within 1%: {min(free):.0f}–{max(free):.0f}% of each model",
            fontsize=10.5,
            color=C["aqua"],
            weight="bold",
        )
        ax.set(xlim=(0, 70), ylim=(0, 106), xticks=range(0, 71, 10), yticks=range(0, 101, 25))
        ax.set_xticklabels([f"{v}%" for v in range(0, 71, 10)], color=C["ink2"])
        ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)], color=C["ink2"])
        ax.set_xlabel("share of all parameters zeroed, no training", color=C["ink2"])
        ax.set_ylabel("quality kept", color=C["ink2"])
        fig.text(
            0.02,
            0.92,
            f"{len(runs)} LLMs, weight by weight: the first slice is free",
            fontsize=15,
            weight="bold",
            color=C["ink"],
        )
        fig.text(
            0.02,
            0.85,
            "substill scores every weight by the signal it carries, then "
            "refits the rest. Each orange line is one model.",
            fontsize=10.5,
            color=C["ink2"],
        )
        fig.canvas.draw()
        rgba = fig.canvas.buffer_rgba()
        frames.append(Image.frombuffer("RGBA", fig.canvas.get_width_height(), rgba).convert("RGB"))
        plt.close(fig)
    palette = frames[-1].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    out = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    out[0].save(path, save_all=True, append_images=out[1:], duration=MS, loop=0, optimize=True)


def recovery_chart(path):
    """Original, deleted (no training) and recovered quality, one row a model and deletion."""
    sm = junk_data()
    rows = []
    order = ("vitl", "convnext-b", "vitb", "rn50", "llama32-1b")
    files = sorted(  # tag-rec, tag-rec67-lr1e5; tag-rec-<arm> files are the granularity study
        (
            f
            for f in sm.RESULTS.glob("*-rec*.json")
            if f.stem.split("-rec")[0] in order and not f.stem.split("-rec")[1].startswith("-")
        ),
        key=lambda f: (order.index(f.stem.split("-rec")[0]), f.stem),
    )
    for f in files:
        tag = f.stem.split("-rec")[0]
        d = json.loads(f.read_text())
        fam = "llm" if "wikitext2_ppl" in d["base"] else "vision"
        meta = {"family": fam, "base": d["base"]}
        for r in d["runs"]:
            if r["selection"] != "energy":
                continue
            rows.append(
                (
                    f"{sm.NAMES[tag]}, {r['removed_fraction']:.0%} deleted"
                    + (f", lr {sm.rate(d['args']['lr'])}" if fam == "llm" else ""),
                    sm.quality(meta, r["one_shot"]),
                    sm.quality(meta, r["recovered"]),
                )
            )
    height = 0.45 * len(rows) + 1.5
    fig, ax = plt.subplots(figsize=(10, height), dpi=200, facecolor=C["surface"])
    fig.subplots_adjust(left=0.31, right=0.97, top=1 - 0.75 / height, bottom=0.55 / height)
    style(ax)
    y = np.arange(len(rows))[::-1]
    for yi, (_, before, after) in zip(y, rows, strict=True):
        ax.plot([before * 100, after * 100], [yi, yi], color=C["muted"], lw=2, zorder=1)
        ax.scatter(
            [before * 100],
            [yi],
            s=70,
            color=C["ink2"],
            edgecolors=C["surface"],
            linewidths=2,
            zorder=3,
        )
        ax.scatter(
            [after * 100],
            [yi],
            s=90,
            color=C["blue"],
            edgecolors=C["surface"],
            linewidths=2,
            zorder=3,
        )
        ax.text(
            max(before, after) * 100 + 1.5,
            yi,
            f"{after:.0%}",
            va="center",
            fontsize=10,
            weight="bold",
            color=C["ink"],
        )
    ax.axvline(100, color=C["ink2"], lw=1.2, ls="--")
    ax.set(yticks=y, xlim=(0, 108), ylim=(-0.6, len(rows) - 0.4), xticks=[0, 25, 50, 75, 100])
    ax.set_yticklabels([r[0] for r in rows], fontsize=10, color=C["ink"])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100% = original"])
    ax.scatter([], [], s=70, color=C["ink2"], label="deleted, no training")
    ax.scatter([], [], s=90, color=C["blue"], label="after a short distillation")
    fig.legend(
        loc="upper left",
        bbox_to_anchor=(0.01, 1 - 0.38 / height),
        ncol=2,
        frameon=False,
        fontsize=9.5,
        labelcolor=C["ink"],
    )
    ax.set_xlabel(
        "quality kept: ImageNetV2 top-1, or ARC-Easy and HellaSwag accuracy above chance",
        fontsize=9,
        color=C["ink2"],
    )
    fig.suptitle(
        "Minutes of distillation win back the cut: ViT-L returns to 98% at two-thirds the size",
        x=0.02,
        ha="left",
        fontsize=13,
        weight="bold",
        color=C["ink"],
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
        size_chart(ASSETS / f"vla_sizes{suffix}.png")
        svd_chart(ASSETS / f"results_svd{suffix}.png")
        junk_chart(ASSETS / f"junk_oneshot{suffix}.png")
        recovery_chart(ASSETS / f"junk_recovery{suffix}.png")
        weights_chart(ASSETS / f"junk_weights{suffix}.png")
        weights_animation(ASSETS / f"junk_weights{suffix}.gif")
    for p in sorted(ASSETS.iterdir()):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    draw_all()
