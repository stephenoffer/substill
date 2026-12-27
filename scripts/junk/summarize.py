"""Summarize docs/results/junk/*.json: the tables in docs/junk.md and the numbers its figures plot.

    python scripts/junk/summarize.py

"Free" deletion is the largest measured deletion (energy ranking and refit, no training, either
allocation) whose quality loss stays within 1%:

* vision: top-1 at least 99% of the original's;
* LLMs: mean of ARC-Easy and HellaSwag accuracy above chance (25%) at least 99% of the
  original's;
* SmolVLA: added action error (MSE to the full policy) at most 1% of the full policy's own error
  to the recorded demonstrations, on both frame sets;
* OpenVLA: at least 99% of the full policy's greedy action tokens unchanged.
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS = Path(__file__).parents[2] / "docs" / "results" / "junk"
NAMES = {
    "llama31-8b": "Llama-3.1-8B",
    "mistral-7b": "Mistral-7B",
    "qwen25-7b": "Qwen2.5-7B",
    "qwen3-8b": "Qwen3-8B",
    "olmo2-7b": "OLMo-2-7B",
    "smollm2": "SmolLM2-1.7B",
    "q15": "Qwen2.5-1.5B",
    "llama32-1b": "Llama-3.2-1B",
    "q05": "Qwen2.5-0.5B",
    "gemma2-9b": "Gemma-2-9B",
    "phi4mini": "Phi-4-mini",
    "gemma3-1b": "Gemma-3-1B",
    "olmoe": "OLMoE-1B-7B",
    "qwen15moe": "Qwen1.5-MoE-A2.7B",
    "vitl": "ViT-L/16",
    "vitb": "ViT-B/16",
    "convnext-b": "ConvNeXt-B",
    "rn50": "ResNet-50",
    "swinb": "Swin-B",
    "deitb": "DeiT-B",
    "clipb": "CLIP ViT-B/16",
    "openvla": "OpenVLA-7B",
    "smolvla": "SmolVLA",
}


def quality(d, r):
    """Quality kept, as a fraction of the original model's (1.0 = unchanged)."""
    if d["family"] == "vision":
        return r["top1"] / d["base"]["top1"]
    if d["family"] == "llm":
        above = lambda x: (x["arc_easy"] + x["hellaswag"]) / 2 - 0.25  # noqa: E731
        return above(r) / above(d["base"])
    return r["token_match"]  # OpenVLA


def load():
    out = {}
    for tag in NAMES:
        f = RESULTS / f"{tag}.json"
        if f.exists():
            out[tag] = json.loads(f.read_text())
    return out


def free_deletion(d):
    """(fraction of parameters, run) for the largest deletion within 1%, or (0, None)."""
    best = (0.0, None)
    for r in d["runs"]:
        ok = r["refit"] and r["selection"] == "energy" and quality(d, r) >= 0.99
        if ok and r["removed_fraction"] > best[0]:
            best = (r["removed_fraction"], r)
    return best


def smolvla(d):
    """SmolVLA's sweep uses its own format: MSE to the full policy per frame set."""
    total = d["teacher_parameters"]
    ok = [
        r
        for r in d["runs"]
        if r["refit"] and all(r[s] <= 0.01 * d["teacher_vs_demo"][s] for s in ("test", "late"))
    ]
    best = max(ok, key=lambda r: -r["parameters"])
    return 1 - best["parameters"] / total, best


def run_at(d, keep, refit=True, selection="energy"):
    return next(
        r
        for r in d["runs"]
        if r["allocation"] == "uniform"
        and r["keep"] == keep
        and r["refit"] == refit
        and r["selection"] == selection
    )


def pct(x):
    return f"{x:.0%}"


def rate(lr):
    """A learning rate as 1e-4 or 3e-5."""
    return f"{lr:.0e}".replace("e-0", "e-")


def main():
    data = load()
    print("Deletion with no training\n")
    print(
        "| Model | Parameters | Deletable within 1% | Half of every MLP deleted: "
        "parameters gone, quality kept | Energy written by the weakest half of MLP units |"
    )
    print("|---|---:|---:|---:|---:|")
    for tag, d in data.items():
        if tag == "smolvla":
            frac, _ = smolvla(d)
            print(f"| {NAMES[tag]} | {d['teacher_parameters'] / 1e6:,.0f}M | {pct(frac)} | | |")
            continue
        frac, _ = free_deletion(d)
        half = run_at(d, 0.5)
        weak = sum(d["energy"]["weakest_half"]) / len(d["energy"]["weakest_half"])
        print(
            f"| {NAMES[tag]} | {d['parameters'] / 1e6:,.0f}M | {pct(frac)} "
            f"| {pct(half['removed_fraction'])}, {pct(quality(d, half))} | {pct(weak)} |"
        )

    print("\nControls: quality kept with half of every MLP's units deleted, no training\n")
    print("| Model | Energy ranking + refit | Energy ranking, no refit | Random units, no refit |")
    print("|---|---:|---:|---:|")
    for tag, d in data.items():
        if tag == "smolvla":
            continue
        q = [quality(d, run_at(d, 0.5, *a)) for a in ((True,), (False,), (False, "random"))]
        print(f"| {NAMES[tag]} | " + " | ".join(pct(x) for x in q) + " |")

    print("\nAfter a short distillation (quality kept; original = 100%)\n")
    print(
        "| Model | Parameters deleted | No training | Distilled | Random units, distilled "
        "| Steps × batch, peak learning rate | Training time |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for f in sorted(RESULTS.glob("*-rec*.json")):
        d = json.loads(f.read_text())
        if any("arm" in r for r in d["runs"]):
            continue  # llm_recover.py's arms (granularity study), not recover.py's sweep
        meta = {"family": "llm" if "wikitext2_ppl" in d["base"] else "vision", "base": d["base"]}
        control = {r["keep"]: r for r in d["runs"] if r["selection"] == "random"}
        a = d["args"]
        budget = f"{a['steps']:,} × {a['batch']}, {rate(a['lr'])}"
        for r in d["runs"]:
            if r["selection"] != "energy":
                continue
            c = control.get(r["keep"])
            cq = pct(quality(meta, c["recovered"])) if c else ""
            print(
                f"| {NAMES[f.stem.split('-rec')[0]]} | {pct(r['removed_fraction'])} "
                f"| {pct(quality(meta, r['one_shot']))} | {pct(quality(meta, r['recovered']))} "
                f"| {cq} | {budget} | {r['train_seconds'] / 60:.0f} min |"
            )


if __name__ == "__main__":
    main()
