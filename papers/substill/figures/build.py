"""Draw the paper's figures as vector PDFs at print size, from the repository's result files.

Figures are drawn at the size they print (6.75 in page width, 3.25 in column width), so 7 pt here
is 7 pt on paper. Data comes from docs/results/ through scripts/make_figures.py and
scripts/junk/summarize.py, the same sources as the README charts.

python papers/substill/figures/build.py   (needs matplotlib and pillow)
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import make_figures as mf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.junk import summarize as sm  # noqa: E402

C = mf.THEMES["light"]
RESULTS = ROOT / "docs" / "results" / "junk"
VISION = {"vitl": "#1f5fae", "vitb": "#4a90e2", "convnext-b": "#1baf7a", "rn50": "#7a5cc4"}
LLM = C["orange"]
GRAY = "#9a9994"
NUDGE = {"vitl": (-4, 8), "rn50": (4, -3)}  # label offsets, points
plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
    }
)


def grid(ax, axis="both"):
    """Light gridlines behind the data."""
    ax.grid(axis=axis, color=C["grid"], lw=0.6)
    ax.set_axisbelow(True)


def survey(path):
    """Quality kept against parameters removed, no training: (a) MLP units, (b) LLM weights."""
    data = {t: d for t, d in sm.load().items() if t not in ("smolvla", "openvla")}
    fig, (a, b) = plt.subplots(
        1,
        2,
        figsize=(6.75, 2.35),
        gridspec_kw={"width_ratios": [1.05, 1], "wspace": 0.42},
    )
    fig.subplots_adjust(left=0.065, right=0.985, top=0.92, bottom=0.17)

    grid(a)
    for tag, d in data.items():
        runs = sorted(
            (r for r in d["runs"] if r["allocation"] == "uniform" and r["refit"]),
            key=lambda r: r["removed_fraction"],
        )
        x = [0] + [r["removed_fraction"] * 100 for r in runs]
        y = [100] + [sm.quality(d, r) * 100 for r in runs]
        if d["family"] == "vision":
            a.plot(x, y, color=VISION[tag], lw=1.5, marker="o", ms=2.6, zorder=3)
            end = max(i for i, v in enumerate(y) if v > 20)
            a.annotate(
                sm.NAMES[tag],
                (x[end], y[end]),
                xytext=NUDGE.get(tag, (3, 0)),
                textcoords="offset points",
                va="center",
                fontsize=7,
                color=VISION[tag],
                weight="bold",
            )
        else:
            a.plot(x, y, color=LLM, lw=0.8, alpha=0.75, zorder=2)
    a.text(2, 14, "9 language models\n(0.5B–8B)", color=LLM, fontsize=7, weight="bold")
    a.set(xlim=(0, 72), ylim=(0, 104), xticks=range(0, 71, 10), yticks=range(0, 101, 25))
    a.set_xticklabels([f"{v}%" for v in range(0, 71, 10)])
    a.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    a.set_xlabel("share of the whole model's parameters removed")
    a.set_ylabel("quality kept (original = 100%)")
    a.set_title("(a) No training: delete MLP units, refit", loc="left", fontsize=7.5)

    grid(b)
    for f in sorted(RESULTS.glob("*-weights.json")):
        d = json.loads(f.read_text())
        runs = sorted(
            (r for r in d["runs"] if r["how"] == "refit" and r["pattern"] == "unstructured"),
            key=lambda r: r["removed_fraction"],
        )
        x = [0] + [r["removed_fraction"] * 100 for r in runs]
        b.plot(x, [100] + [r["quality"] * 100 for r in runs], color=LLM, lw=0.9, alpha=0.8)
        mag = next(
            r for r in d["runs"] if r["how"] == "magnitude" and r["pattern"] == "unstructured"
        )
        b.scatter(
            mag["removed_fraction"] * 100,
            mag["quality"] * 100,
            s=12,
            marker="x",
            color=GRAY,
            lw=0.9,
            zorder=3,
        )
    b.axhline(99, color=C["ink2"], lw=0.6, ls=":")
    b.plot([], [], color=LLM, lw=1.2, label="substill: signal score + refit")
    b.scatter([], [], s=12, marker="x", color=GRAY, label="weight magnitude, 50% of weights")
    b.legend(loc="lower left", frameon=False, handletextpad=0.4, fontsize=6.8)
    b.set(xlim=(0, 72), ylim=(0, 104), xticks=range(0, 71, 10), yticks=range(0, 101, 25))
    b.set_xticklabels([f"{v}%" for v in range(0, 71, 10)])
    b.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    b.set_xlabel("share of the whole model's parameters removed")
    b.set_title("(b) The 9 language models, individual weights", loc="left", fontsize=7.5)
    fig.savefig(path)
    plt.close(fig)


def vla(path):
    """SmolVLA: size and latency as a share of the original; action error by recipe."""
    v = mf.RESULTS["smolvla_compression"]
    lat, arms = v["latency_seconds_batch1"], mf.ARMS
    teacher, small = v["teacher_parameters"], arms["recovered_multi"]["parameters"]
    fig, (a, b) = plt.subplots(
        2, 1, figsize=(3.25, 2.55), gridspec_kw={"height_ratios": [3, 4], "hspace": 0.95}
    )
    fig.subplots_adjust(left=0.34, right=0.97, top=0.93, bottom=0.13)

    rows = [
        ("Parameters", small / teacher, f"{small / 1e6:.0f}M vs {teacher / 1e6:.0f}M"),
        (
            "Latency, CPU",
            lat["halved"]["cpu"] / lat["teacher"]["cpu"],
            f"{lat['halved']['cpu']:.2f} s vs {lat['teacher']['cpu']:.2f} s",
        ),
        (
            "Latency, GPU",
            lat["halved"]["gpu"] / lat["teacher"]["gpu"],
            f"{lat['halved']['gpu'] * 1e3:.0f} ms vs {lat['teacher']['gpu'] * 1e3:.0f} ms",
        ),
    ]
    grid(a, "x")
    y = np.arange(len(rows))[::-1]
    a.barh(y, [r[1] * 100 for r in rows], height=0.6, color=C["blue"])
    for yi, (_, frac, text) in zip(y, rows, strict=True):
        a.text(
            frac * 100 - 2,
            yi,
            f"−{(1 - frac) * 100:.1f}%",
            ha="right",
            va="center",
            color="white",
            weight="bold",
            fontsize=7,
        )
        a.text(103, yi, text, va="center", fontsize=6.5, color=C["ink2"])
    a.axvline(100, color=C["ink2"], lw=0.7, ls="--")
    a.set(yticks=y, xlim=(0, 150), xticks=[0, 50, 100])
    a.set_yticklabels([r[0] for r in rows])
    a.set_xticklabels(["0%", "50%", "100%"])
    a.set_title("(a) Smaller and faster", loc="left", fontsize=7.5)

    recipes = [
        ("Delete half", "halved_energy_no_refit"),
        ("Delete half + refit", "halved_energy_refit"),
        ("Random half + train", "recovered_random"),
        ("substill: refit + train", "recovered_multi"),
    ]
    vals = [arms[k]["test"]["mean_teacher_mse"] for _, k in recipes]
    grid(b, "x")
    y = np.arange(len(recipes))[::-1]
    b.barh(y, vals, height=0.6, color=[C["muted"]] * 3 + [C["blue"]])
    for yi, val in zip(y, vals, strict=True):
        b.text(val + 0.006, yi, f"{val:.3f}", va="center", fontsize=7)
    b.set(yticks=y, xlim=(0, 0.46), xticks=[0, 0.1, 0.2, 0.3, 0.4])
    b.set_yticklabels([n for n, _ in recipes])
    b.set_xlabel("difference from the original policy's actions (MSE)")
    b.set_title("(b) Acts like the original (lower is better)", loc="left", fontsize=7.5)
    fig.savefig(path)
    plt.close(fig)


def schematic(path):
    """Score, delete, refit, drawn on twelve illustrative units (not measured data)."""
    energy = np.array([0.9, 0.15, 0.55, 0.08, 1.0, 0.3, 0.12, 0.7, 0.05, 0.4, 0.2, 0.62])
    keep = energy >= np.sort(energy)[6]
    gain = np.where(keep, energy / energy[keep].sum() * energy[~keep].sum(), 0)
    fig, axes = plt.subplots(1, 3, figsize=(3.25, 1.05), sharey=True)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.05, wspace=0.12)
    x = np.arange(len(energy))
    titles = ["1. Score each unit", "2. Delete the weakest", "3. Refit the rest"]
    for i, (ax, title) in enumerate(zip(axes, titles, strict=True)):
        ax.set_axis_off()
        ax.set_title(title, fontsize=7, loc="left")
        ax.axhline(0, color=C["ink2"], lw=0.6)
        if i == 0:
            ax.bar(x, energy, width=0.7, color=C["blue"])
        elif i == 1:
            ax.bar(x[keep], energy[keep], width=0.7, color=C["blue"])
            ax.bar(x[~keep], energy[~keep], width=0.7, color=C["muted"])
            ax.scatter(x[~keep], energy[~keep] + 0.12, marker="x", s=9, color=C["orange"], lw=0.8)
        else:
            ax.bar(x[keep], energy[keep], width=0.7, color=C["blue"])
            ax.bar(x[keep], gain[keep], bottom=energy[keep], width=0.7, color=C["aqua"])
    axes[0].set_ylim(0, 1.2)
    fig.savefig(path)
    plt.close(fig)


def svd(path):
    """Perplexity after identical distillation from four subspaces."""
    fig, ax = plt.subplots(figsize=(3.25, 1.45))
    fig.subplots_adjust(left=0.36, right=0.97, top=0.97, bottom=0.27)
    grid(ax, "x")
    y = np.arange(len(mf.SVD_METHODS))[::-1]
    for yi, (_, mean, sd, _) in zip(y, mf.SVD_METHODS, strict=True):
        color = C["blue"] if yi == 0 else C["ink2"]
        ax.plot([mean - sd, mean + sd], [yi, yi], color=color, lw=1.2, solid_capstyle="round")
        ax.scatter([mean], [yi], s=18, color=color, zorder=3)
        ax.text(
            mean + sd + 0.2,
            yi,
            f"{mean:.2f}",
            va="center",
            fontsize=7,
            weight="bold" if yi == 0 else "normal",
        )
    labels = ["Activation SVD", "AIR", "SVD-LLM", "LRD (learned)"]
    ax.set(yticks=y, ylim=(-0.6, len(y) - 0.4), xlim=(69.5, 77.5))
    ax.set_yticklabels(labels)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_xlabel("WikiText-2 perplexity (lower is better)")
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    for name, draw in {
        "survey": survey,
        "schematic": schematic,
        "smolvla": vla,
        "svd": svd,
    }.items():
        draw(HERE / f"{name}.pdf")
        print(f"{name}.pdf")
