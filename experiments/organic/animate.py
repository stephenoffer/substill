"""Schematic animation of experiments/organic phase 1: prune locally, grow distant synapses.

python -m experiments.organic.animate experiments/organic/organic.gif
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import FancyBboxPatch, PathPatch  # noqa: E402
from matplotlib.path import Path  # noqa: E402

C = {  # scripts/make_figures.py's light theme (the dataviz reference palette)
    "surface": "#fcfcfb",
    "ink": "#0b0b0b",
    "ink2": "#52514e",
    "muted": "#c9c8c2",
    "grid": "#e8e7e2",
    "local": "#8d8c86",
    "grown": "#eb6834",
    "blue": "#2a78d6",
}
LAYERS, UNITS, EVENTS = 6, 9, 6
START, TARGET = 0.5, 0.7
rng = np.random.default_rng(3)

# local connections: each unit of layer ly+1 reads 6 random units of layer ly
local = [
    (ly, a, b)
    for ly in range(LAYERS - 1)
    for b in range(UNITS)
    for a in rng.choice(UNITS, 6, replace=False)
]
activity = rng.random(len(local))
# each target unit loses the same share, its least active inputs first: rank within the unit
rank = np.zeros(len(local))
for ly in range(LAYERS - 1):
    for b in range(UNITS):
        idx = [k for k, (ll, _, bb) in enumerate(local) if ll == ly and bb == b]
        order = np.argsort(activity[idx])
        rank[np.array(idx)[order]] = (np.arange(len(idx)) + 0.5) / len(idx)

# distant synapses converge on a few hub units in the middle layers (as phase 0 found)
hubs = [(2, 3), (3, 6), (4, 2)]
grown = []
for e in range(EVENTS):
    for _ in range(3):
        j, b = hubs[rng.integers(len(hubs))]
        i = int(rng.integers(max(0, j - 4), j - 1)) if j >= 2 else 0
        grown.append((e, i, int(rng.integers(UNITS)), j, b))

FRAMES = [("dense", 0, 10), ("oneshot", 0, 10)]
for e in range(EVENTS):
    FRAMES += [("prune", e, 5), ("grow", e, 6)]
FRAMES += [("final", 0, 22)]
TIMELINE = [(stage, e, f / (n - 1)) for stage, e, n in FRAMES for f in range(n)]


def schedule(t):
    """Share of weights removed at training time ``t``: cubic, over the first 60%."""
    return TARGET + (START - TARGET) * (1 - min(1.0, t / 0.6)) ** 3


def state(stage, e, p):
    """(sparsity reached, training time, synapses alive with their ages, title, subtitle)."""
    if stage == "dense":
        return (
            0.0,
            None,
            [],
            "A trained transformer: clean, regular layers",
            "every unit of a layer reads the layer below; all layers share the residual stream",
        )
    if stage == "oneshot":
        return (
            START * p,
            0.0,
            [],
            "Substill cuts half the weights in one shot",
            "the best-signal weights stay, and the survivors are refitted",
        )
    t_ev = 0.6 * (e + 1) / EVENTS
    prev = schedule(0.6 * e / EVENTS) if e else START
    if stage == "prune":
        s = prev + (schedule(t_ev) - prev) * p
        alive = [(g, 1.0) for g in grown if g[0] < e]
        return (
            s,
            t_ev,
            alive,
            f"Pruning event {e + 1} of {EVENTS}: each unit loses its least active inputs",
            "every unit gives up the same share, so no neuron is starved",
        )
    if stage == "grow":
        alive = [(g, 1.0 if g[0] < e else p) for g in grown if g[0] <= e]
        return (
            schedule(t_ev),
            t_ev,
            alive,
            "...and direct synapses grow from units up to 8 layers back",
            "where error at the target meets activity at the source; each starts at 0 and trains",
        )
    return (
        TARGET,
        1.0,
        [(g, 1.0) for g in grown],
        "Fewer local weights, a few long synapses: a more organic shape",
        "in the real runs, extra local pruning pays for each synapse: totals match pruning alone",
    )


def pos(ly, u):
    """Where unit ``u`` of layer ``ly`` is drawn."""
    return ly * 1.6, u * 0.62


fig = plt.figure(figsize=(10.8, 6.0), dpi=100, facecolor=C["surface"])
net = fig.add_axes([0.03, 0.08, 0.66, 0.72])
side = fig.add_axes([0.75, 0.42, 0.22, 0.30])


def draw(i):
    """Draw frame ``i``."""
    stage, e, p = TIMELINE[i]
    s, t, alive, title, sub = state(stage, e, p)
    fig.texts.clear()
    fig.text(0.03, 0.93, title, fontsize=16, color=C["ink"], weight="bold")
    fig.text(0.03, 0.885, sub, fontsize=11, color=C["ink2"])
    fig.text(
        0.03, 0.025,
        "Schematic of experiments/organic phase 1: the method, not a result. Illustrative counts.",
        fontsize=9, color=C["ink2"],
    )  # fmt: skip

    net.clear()
    net.set_axis_off()
    net.set_xlim(-0.6, (LAYERS - 1) * 1.6 + 0.6)
    net.set_ylim(-1.9, UNITS * 0.62 + 0.9)
    # residual stream: the shared channel every layer reads and writes
    net.add_patch(
        FancyBboxPatch(
            (-0.4, -1.55),
            (LAYERS - 1) * 1.6 + 0.8,
            0.38,
            boxstyle="round,pad=0.02,rounding_size=0.15",
            fc=C["grid"],
            ec="none",
        )
    )
    net.text(
        (LAYERS - 1) * 0.8,
        -1.36,
        "residual stream: one shared channel",
        ha="center",
        va="center",
        fontsize=10,
        color=C["ink2"],
    )
    for ly in range(LAYERS):
        x, _ = pos(ly, 0)
        net.plot([x, x], [-1.17, -0.3], color=C["grid"], lw=2, zorder=0)
        net.text(
            x, UNITS * 0.62 + 0.25, f"layer {ly + 1}", ha="center", fontsize=10, color=C["ink2"]
        )
    cut = s if stage != "dense" else 0.0
    for k, (ly, a, b) in enumerate(local):
        if rank[k] < cut:
            continue
        (x0, y0), (x1, y1) = pos(ly, a), pos(ly + 1, b)
        net.plot([x0, x1], [y0, y1], color=C["local"], lw=0.9, alpha=0.55, zorder=1)
    hub_units = {(j, b) for (_, _, _, j, b), _ in alive}
    for (_, i0, a, j, b), age in alive:
        (x0, y0), (x1, y1) = pos(i0, a), pos(j, b)
        ctrl = ((x0 + x1) / 2, max(y0, y1) + 0.9 + 0.25 * (j - i0))
        path = Path([(x0, y0), ctrl, (x1, y1)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        net.add_patch(
            PathPatch(
                path, fc="none", ec=C["grown"], lw=0.6 + 1.8 * age, alpha=0.35 + 0.6 * age, zorder=2
            )
        )
    for ly in range(LAYERS):
        for u in range(UNITS):
            x, y = pos(ly, u)
            hub = (ly, u) in hub_units
            net.scatter(
                x,
                y,
                s=150 if hub else 60,
                color=C["grown"] if hub else C["blue"],
                edgecolor=C["surface"],
                linewidth=1.5,
                zorder=3,
            )

    side.clear()
    side.set_facecolor(C["surface"])
    ts = np.linspace(0, 1, 100)
    side.plot(ts, [100 * schedule(x) for x in ts], color=C["muted"], lw=2)
    if t is not None:
        side.scatter(
            [t], [100 * (s if stage != "oneshot" else START * p)], s=70, color=C["blue"], zorder=3
        )
    side.set_xlim(0, 1)
    side.set_ylim(0, 80)
    side.set_xticks([0, 0.6, 1], ["start", "60%", "end"])
    side.set_yticks([0, 50, 70], ["0%", "50%", "70%"])
    side.set_title("weights removed, over training", fontsize=10, color=C["ink2"], loc="left")
    for sp in ("top", "right"):
        side.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        side.spines[sp].set_color(C["muted"])
    side.tick_params(colors=C["ink2"], labelsize=9)
    n_loc = sum(rank >= (s if stage != "dense" else 0.0))
    n_syn = sum(age > 0 for _, age in alive)
    fig.text(0.75, 0.31, f"local connections: {n_loc}", fontsize=11, color=C["ink"])
    fig.text(0.75, 0.26, f"grown synapses: {n_syn}", fontsize=11, color=C["ink"])
    fig.text(
        0.75,
        0.11,
        "grey: local weights\norange: direct synapses, and\nthe hub units they converge on",
        fontsize=9,
        color=C["ink2"],
        linespacing=1.5,
    )


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "experiments/organic/organic.gif"
    if out.endswith(".png"):  # one frame per stage, for review
        for k in (5, 15, 30, 55, len(TIMELINE) - 1):
            draw(k)
            fig.savefig(out.replace(".png", f"-{k}.png"), facecolor=C["surface"])
    else:
        FuncAnimation(fig, draw, frames=len(TIMELINE)).save(out, writer=PillowWriter(fps=8))
    print("wrote", out)
