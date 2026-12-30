"""Draw the paper's figures as vector PDFs at print size, from the repository's result files.

Figures are drawn at the size they print (6.75 in page width, 3.25 in column width), so 7 pt here
is 7 pt on paper. Data comes from docs/results/ through scripts/make_figures.py and
scripts/junk/summarize.py, the same sources as the README charts, and from
experiments/anynet/results/.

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
MORE_VISION = "#9dbbe0"  # Swin-B, DeiT-B and CLIP ViT-B/16: one color, one shared label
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
        if d["family"] == "vision" and tag not in VISION:
            a.plot(x, y, color=MORE_VISION, lw=1.0, zorder=2.5)
        elif d["family"] == "vision":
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
    a.text(2, 14, "12 language models\n(0.5B–9B)", color=LLM, fontsize=7, weight="bold")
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


def teaser(path):
    """Robot policies first: SmolVLA and OpenVLA, then the fourteen LLMs, all with no training."""
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(6.75, 2.25), gridspec_kw={"wspace": 0.34, "width_ratios": [1, 1, 1]}
    )
    fig.subplots_adjust(left=0.085, right=0.99, top=0.88, bottom=0.18)
    for ax in (a, b, c):
        grid(ax)

    smol = json.loads((RESULTS / "smolvla.json").read_text())
    own, teacher = smol["teacher_vs_demo"]["test"], smol["teacher_parameters"]
    dead = 54.7e6 / teacher * 100
    for refit, color, label in ((True, C["aqua"], "substill (refit)"), (False, GRAY, "no refit")):
        runs = sorted((r for r in smol["runs"] if r["refit"] == refit), key=lambda r: -r["keep"])
        x = [0, dead] + [(1 - r["parameters"] / teacher) * 100 for r in runs]
        y = [0, 0] + [r["test"] / own * 100 for r in runs]
        a.plot(x, y, color=color, lw=1.5 if refit else 1.0, marker="o", ms=2.4, label=label)
    a.axvspan(0, dead, color=C["aqua"], alpha=0.12, lw=0)
    a.text(dead / 2, 38, "never\nread", ha="center", fontsize=6.3, color=C["ink2"])
    a.set(xlim=(0, 52), ylim=(0, 62), xticks=range(0, 51, 10), yticks=range(0, 61, 20))
    a.set_xticklabels([f"{v}%" for v in range(0, 51, 10)])
    a.set_yticklabels([f"{v}%" for v in range(0, 61, 20)])
    a.set_ylabel("added action error\n(% of the policy's own error)")
    a.legend(loc="upper left", bbox_to_anchor=(0.18, 1.0), frameon=False, fontsize=6.5)
    a.set_title("(a) SmolVLA robot policy", loc="left", fontsize=7.5)

    # Arm-action error against the recorded demonstrations, relative to the full policy's own.
    for name, keep, color, lw, label in (
        (
            "openvla.json",
            lambda r: r["allocation"] == "uniform" and r["refit"] and r["selection"] == "energy",
            GRAY,
            1.0,
            "whole MLP units",
        ),
        (
            "openvla-weights.json",
            lambda r: r["how"] == "refit" and r["pattern"] == "unstructured",
            C["aqua"],
            1.5,
            "single weights (substill)",
        ),
    ):
        d = json.loads((RESULTS / name).read_text())
        own = d["base"]["arm_l1_to_recorded"]
        runs = sorted(filter(keep, d["runs"]), key=lambda r: r["removed_fraction"])
        b.plot(
            [0] + [r["removed_fraction"] * 100 for r in runs],
            [0] + [(r["arm_l1_to_recorded"] / own - 1) * 100 for r in runs],
            color=color,
            lw=lw,
            marker="o",
            ms=2.4,
            label=label,
        )
    b.axhline(0, color=C["ink2"], lw=0.6, ls=":")
    b.set(xlim=(0, 52), ylim=(-5, 50), xticks=range(0, 51, 10), yticks=range(0, 41, 10))
    b.set_xticklabels([f"{v}%" for v in range(0, 51, 10)])
    b.set_yticklabels([f"{v}%" for v in range(0, 41, 10)])
    b.set_ylabel("added action error vs. demos")
    b.text(19, 35, "whole MLP units", ha="right", fontsize=6.5, color=C["ink2"])
    b.text(2, 4, "single weights", fontsize=6.5, color=C["aqua"], weight="bold")
    b.set_title("(b) OpenVLA-7B robot policy", loc="left", fontsize=7.5)

    data = {t: d for t, d in sm.load().items() if d.get("family") == "llm"}
    for d in data.values():
        runs = sorted(
            (r for r in d["runs"] if r["allocation"] == "uniform" and r["refit"]),
            key=lambda r: r["removed_fraction"],
        )
        c.plot(
            [0] + [r["removed_fraction"] * 100 for r in runs],
            [100] + [sm.quality(d, r) * 100 for r in runs],
            color=GRAY,
            lw=0.7,
            alpha=0.8,
        )
    for f in sorted(RESULTS.glob("*-weights.json")):
        if f.name.startswith("openvla"):
            continue
        d = json.loads(f.read_text())
        runs = sorted(
            (r for r in d["runs"] if r["how"] == "refit" and r["pattern"] == "unstructured"),
            key=lambda r: r["removed_fraction"],
        )
        c.plot(
            [0] + [r["removed_fraction"] * 100 for r in runs],
            [100] + [r["quality"] * 100 for r in runs],
            color=LLM,
            lw=0.9,
            alpha=0.85,
        )
    c.plot([], [], color=LLM, lw=1.2, label="single weights")
    c.plot([], [], color=GRAY, lw=1.0, label="whole MLP units")
    c.legend(loc="lower left", frameon=False, fontsize=6.5)
    c.set(xlim=(0, 62), ylim=(0, 104), xticks=range(0, 61, 10), yticks=range(0, 101, 25))
    c.set_xticklabels([f"{v}%" for v in range(0, 61, 10)])
    c.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    c.set_ylabel("quality kept")
    c.set_title("(c) Fourteen language models, 0.5B-14B", loc="left", fontsize=7.5)
    for ax in (a, b, c):
        ax.set_xlabel("share of all parameters removed")
    fig.savefig(path)
    plt.close(fig)


def vision(path):
    """Vision models: quality kept as substill deletes MLP units, no training."""
    data = {t: d for t, d in sm.load().items() if d.get("family") == "vision"}
    fig, ax = plt.subplots(figsize=(3.25, 1.45))
    fig.subplots_adjust(left=0.14, right=0.97, top=0.97, bottom=0.26)
    grid(ax)
    for tag, d in data.items():
        runs = sorted(
            (r for r in d["runs"] if r["allocation"] == "uniform" and r["refit"]),
            key=lambda r: r["removed_fraction"],
        )
        x = [0] + [r["removed_fraction"] * 100 for r in runs]
        y = [100] + [sm.quality(d, r) * 100 for r in runs]
        if tag not in VISION:
            ax.plot(x, y, color=MORE_VISION, lw=1.0, zorder=1)
            continue
        ax.plot(x, y, color=VISION[tag], lw=1.4, marker="o", ms=2.3)
        end = max(i for i, v in enumerate(y) if v > 20)
        ax.annotate(
            sm.NAMES[tag],
            (x[end], y[end]),
            xytext=NUDGE.get(tag, (3, 0)),
            textcoords="offset points",
            va="center",
            fontsize=6.8,
            color=VISION[tag],
            weight="bold",
        )
    if any(t not in VISION for t in data):
        ax.text(
            3,
            46,
            "light: Swin-B, DeiT-B,\nCLIP ViT-B/16",
            color=MORE_VISION,
            fontsize=6.5,
            weight="bold",
        )
    ax.set(xlim=(0, 80), ylim=(0, 104), xticks=range(0, 71, 10), yticks=range(0, 101, 25))
    ax.set_xticklabels([f"{v}%" for v in range(0, 71, 10)])
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    ax.set_xlabel("share of all parameters removed (MLP units)")
    ax.set_ylabel("ImageNetV2 top-1 kept")
    fig.savefig(path)
    plt.close(fig)


def signal(path):
    """Magnitude against signal on one illustrative 5 x 10 layer (made-up weights, not measured)."""
    rng = np.random.default_rng(7)
    w = np.abs(rng.normal(0, 1, (5, 10)))
    act = np.array([0.9, 0.7, 0.02, 1.0, 0.5, 0.8, 0.03, 0.6, 0.95, 0.4])
    dead = [2, 6]
    w[:, dead] = w[:, dead] * 0.6 + 1.6  # big weights on inputs that almost never fire
    score = w**2 * act
    by_size = w <= np.median(w)
    by_signal = score <= np.median(score)
    fig, axes = plt.subplots(
        2,
        4,
        figsize=(6.75, 1.7),
        gridspec_kw={"height_ratios": [5, 1.25], "hspace": 0.1, "wspace": 0.14},
    )
    fig.subplots_adjust(left=0.005, right=0.995, top=0.84, bottom=0.02)
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list
    blues, greens = cmap("b", ["#ffffff", C["blue"]]), cmap("g", ["#ffffff", C["aqua"]])
    panels = [
        ("1. Weights by size, $|W_{ij}|$", w, blues, None),
        ("2. Magnitude pruning: drop the smallest", w, blues, by_size),
        ("3. Substill: weight $\\times$ input signal", score, greens, None),
        ("4. Drop what writes least, refit the rest", score, greens, by_signal),
    ]
    for col, (title, val, cm, gone) in enumerate(panels):
        ax = axes[0, col]
        ax.imshow(np.zeros_like(val), cmap="Greys", vmin=0, vmax=12, aspect="auto")
        shown = val if gone is None else np.where(gone, np.nan, val)
        ax.imshow(shown, cmap=cm, vmin=0, vmax=val.max(), aspect="auto")
        ax.set_xticks(np.arange(-0.5, 10), minor=True)
        ax.set_yticks(np.arange(-0.5, 5), minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if col < 2:
            for d in dead:
                ax.add_patch(
                    plt.Rectangle(
                        (d - 0.45, -0.45), 0.9, 4.9, fill=False, ec=C["orange"], lw=1.2, zorder=5
                    )
                )
        ax.set_title(title, fontsize=7, loc="left", pad=3)
        bar = axes[1, col]
        silent = [C["orange"] if j in dead else C["ink2"] for j in range(10)]
        bar.bar(np.arange(10), act, width=0.8, color=silent if col < 2 else C["ink2"])
        bar.set_xlim(-0.5, 9.5)
        bar.set_ylim(0, 1.05)
        bar.set_axis_off()
    fig.savefig(path)
    plt.close(fig)


def arms(path):
    """A third of Llama-3.2-1B cut seven ways: quality before and after the same distillation."""
    names = {
        "sparse": "Single weights (substill)",
        "sparse24": "Single weights, 2:4 (39% cut)",
        "vocab_mlp": "Vocabulary + MLP units",
        "vocab_heads_mlp": "Vocabulary + heads + units",
        "mlp": "MLP units (the usual cut)",
        "heads_mlp": "Heads + MLP units",
        "layers": "Whole layers",
    }
    rows = []
    for tag, name in names.items():
        r = json.loads((RESULTS / f"llama32-1b-rec-{tag}.json").read_text())["runs"][0]
        rows.append((name, r["one_shot"]["quality"] * 100, r["recovered"]["quality"] * 100, tag))
    rows.sort(key=lambda r: r[2])
    fig, ax = plt.subplots(figsize=(3.25, 1.45))
    fig.subplots_adjust(left=0.40, right=0.97, top=0.97, bottom=0.27)
    grid(ax, "x")
    for y, (_, before, after, tag) in enumerate(rows):
        hot = tag.startswith("sparse")
        color = C["aqua"] if hot else C["ink2"]
        ax.annotate(
            "",
            (after, y),
            (before, y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 1.0,
                "shrinkA": 2,
                "shrinkB": 3,
                "mutation_scale": 6,
            },
        )
        ax.scatter([before], [y], s=12, facecolors="white", edgecolors=color, lw=0.9, zorder=3)
        ax.scatter([after], [y], s=16, color=color, zorder=3)
        ax.text(
            after + 1.5,
            y,
            f"{after:.0f}%",
            va="center",
            fontsize=6.8,
            weight="bold" if tag == "sparse" else "normal",
        )
    ax.set(yticks=range(len(rows)), xlim=(15, 108), xticks=range(20, 101, 20))
    ax.set_yticklabels([r[0] for r in rows])
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_xticklabels([f"{v}%" for v in range(20, 101, 20)])
    ax.set_xlabel("quality kept: before ($\\circ$) and after ($\\bullet$) distillation")
    fig.savefig(path)
    plt.close(fig)


def svd(path):
    """Test perplexity per seed: LRD with V trained against the same run with V frozen."""
    by_seed = mf.V_RESULTS["result"]["by_seed"]
    fig, ax = plt.subplots(figsize=(3.25, 1.2))
    fig.subplots_adjust(left=0.36, right=0.97, top=0.95, bottom=0.33)
    grid(ax, "x")
    rows = [
        ("$V$ frozen", "frozen_basis_ppl", C["ink2"]),
        ("$V$ trained (LRD)", "lrd_ppl", C["blue"]),
    ]
    for yi, (_, field, color) in zip((1, 0), rows, strict=True):
        ppl = [r[field] for r in by_seed]
        ax.scatter(ppl, [yi] * len(ppl), s=16, color=color, zorder=3)
        ax.text(
            max(ppl) + 0.25,
            yi,
            f"{np.mean(ppl):.2f}",
            va="center",
            fontsize=7,
            weight="bold" if yi == 0 else "normal",
        )
    ax.set(yticks=[1, 0], ylim=(-0.6, 1.6), xlim=(68.6, 74.2))
    ax.set_yticklabels([r[0] for r in rows])
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_xlabel("WikiText-2 test perplexity, one point per seed")
    fig.savefig(path)
    plt.close(fig)


ANYNET = ROOT / "experiments" / "anynet" / "results"
NETWORKS = [  # (result file, model name prefix, label), in the order drawn
    ("any-cnn", "tv_resnet50", "ResNet-50"),
    ("any-cnn", "tv_mobilenet_v3_large", "MobileNetV3-L"),
    ("any-cnn", "tv_efficientnet_b0", "EfficientNet-B0"),
    ("any-cnn", "tv_convnext_tiny", "ConvNeXt-T"),
    ("any-vit", "tv_vit_b_16", "ViT-B/16"),
    ("any-vit", "tv_swin_t", "Swin-T"),
    ("any-sst2", "distilbert", "DistilBERT-SST2"),
    ("any-mamba-d", "state-spaces/mamba", "Mamba-790m"),
    ("any-olmoe", "allenai/OLMoE", "OLMoE-1B-7B"),
]


def anynet_rows():
    """(label, magnitude, substill): quality kept at 50% with no training, per network."""
    rows = []
    for tag, model, label in NETWORKS:
        f = ANYNET / f"{tag}.json"
        if not f.exists():
            continue
        entry = next(e for e in json.loads(f.read_text())["models"] if e["model"].startswith(model))
        q = {r["arm"]: r["score"]["quality"] for r in entry["runs"] if "score" in r}
        rows.append((label, q["magnitude-50"], q["substill-50"]))
    return rows


def anynet(path):
    """Half of every pruned matrix, no training: magnitude against substill on new networks."""
    rows = anynet_rows()
    height = 0.24 * len(rows) + 0.75  # inches: a row each, plus room for the axis and legend
    fig, ax = plt.subplots(figsize=(3.25, height))
    fig.subplots_adjust(left=0.27, right=0.97, top=1 - 0.28 / height, bottom=0.42 / height)
    grid(ax, "x")
    y = np.arange(len(rows))[::-1]
    for yi, (_, mag, sub) in zip(y, rows, strict=True):
        ax.plot([mag * 100, sub * 100], [yi, yi], color=C["muted"], lw=1.2, zorder=1)
        ax.scatter(mag * 100, yi, s=22, color=GRAY, zorder=2, lw=0)
        ax.scatter(sub * 100, yi, s=22, color=C["aqua"], zorder=3, lw=0)
        ax.text(sub * 100 + 2.5, yi, f"{sub:.0%}", va="center", fontsize=6.3, color=C["ink"])
    ax.set_yticks(y, [f"{label}" for label, *_ in rows])
    ax.set_xlim(-2, 112)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("quality kept, half of every matrix removed, no training")
    ax.tick_params(axis="y", length=0)
    ax.scatter([], [], s=22, color=C["aqua"], label="substill")
    ax.scatter([], [], s=22, color=GRAY, label="magnitude, same matrices")
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=2,
        frameon=False,
        handletextpad=0.2,
        columnspacing=1.0,
        borderaxespad=0.1,
    )
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    for name, draw in {
        "teaser": teaser,
        "vision": vision,
        "signal": signal,
        "arms": arms,
        "smolvla": vla,
        "svd": svd,
        "anynet": anynet,
    }.items():
        draw(HERE / f"{name}.pdf")
        print(f"{name}.pdf")
