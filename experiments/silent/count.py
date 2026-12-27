"""Silent units: do some MLP units almost never fire, so that their weights could go?

Cortical neurons fire sparsely: under 1% of them may be active at once (Lennie 2003). LLM MLPs
can be thresholded to about 50% activation sparsity with little loss (CATS, Lee et al. 2024),
but that skips weights per token; a weight can only be *removed* if its unit is quiet for
nearly every token. This counts, on the dense model, how often each MLP unit's activation
(the input of the down projection) clears the per-layer CATS threshold that silences 50% of
activations, and how much of the down projection's saliency (``E[h_a^2] ||W_down[:, a]||^2``)
the rarely firing units hold. No training.

    python -m experiments.silent.count out.json unsloth/Llama-3.2-1B
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from scripts.junk.sweep import DEV, llm_setup

FLOORS = (0.001, 0.01, 0.05)  # firing frequency below which a unit counts as silent


@torch.no_grad()
def thresholds(model, seqs, batch, sample=1 << 16):
    """Per layer, the median |h| over a sample of activations: CATS's 50% cut."""
    layers = model.get_decoder().layers
    got = [[] for _ in layers]

    def hook(j):
        def f(m, a):
            h = a[0].reshape(-1)
            got[j].append(h[torch.randint(0, h.numel(), (sample,), device=h.device)].abs().float())

        return f

    hs = [layer.mlp.down_proj.register_forward_pre_hook(hook(j)) for j, layer in enumerate(layers)]
    try:
        for i in range(0, len(seqs), batch):
            model(seqs[i : i + batch].to(DEV))
    finally:
        for h in hs:
            h.remove()
    return [torch.cat(g).median() for g in got]


@torch.no_grad()
def firing(model, seqs, thr, batch):
    """Per layer: each unit's firing frequency above ``thr`` and its ``E[h^2]``."""
    layers = model.get_decoder().layers
    fire, energy, n = [None] * len(layers), [None] * len(layers), [0]

    def hook(j):
        def f(m, a):
            h = a[0].reshape(-1, a[0].shape[-1]).float()
            c, e = (h.abs() > thr[j]).sum(0).float(), h.square().sum(0)
            fire[j] = c if fire[j] is None else fire[j] + c
            energy[j] = e if energy[j] is None else energy[j] + e
            if j == 0:
                n[0] += len(h)

        return f

    hs = [layer.mlp.down_proj.register_forward_pre_hook(hook(j)) for j, layer in enumerate(layers)]
    try:
        for i in range(0, len(seqs), batch):
            model(seqs[i : i + batch].to(DEV))
    finally:
        for h in hs:
            h.remove()
    return [f / n[0] for f in fire], [e / n[0] for e in energy], n[0]


def main():
    """Count silent units on one model and write the results as JSON."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--batch", type=int, default=4)
    args = p.parse_args()
    tic = time.monotonic()
    setup = argparse.Namespace(seq=2048, calib=128, ppl_windows=64, mc=10, batch=4)
    model, _, _, evaluate = llm_setup(args.model, setup)
    model.config.use_cache = False
    model.eval()
    # thresholds from C4, frequencies on C4 and WikiText together (about 400k tokens)
    thr = thresholds(model, evaluate.data["calib"], args.batch)
    seqs = torch.cat([evaluate.data["calib"], evaluate.data["windows"]])
    freq, energy, tokens = firing(model, seqs, thr, args.batch)
    rec = {"model": args.model, "tokens": tokens, "layers": []}
    for j, layer in enumerate(model.get_decoder().layers):
        w = layer.mlp.down_proj.weight.float()
        sal = energy[j] * w.square().sum(0)
        row = {"threshold": float(thr[j]), "units": len(freq[j])}
        for fl in FLOORS:
            quiet = freq[j] < fl
            row[f"below_{fl}"] = int(quiet.sum())
            row[f"saliency_share_{fl}"] = float(sal[quiet].sum() / sal.sum())
        row["freq_quantiles"] = [float(freq[j].quantile(q)) for q in (0.001, 0.01, 0.1, 0.5)]
        rec["layers"].append(row)
        print(j, row, flush=True)
    units = sum(r["units"] for r in rec["layers"])
    rec["total"] = {
        f"below_{fl}": sum(r[f"below_{fl}"] for r in rec["layers"]) / units for fl in FLOORS
    }
    rec["seconds"] = time.monotonic() - tic
    print("total", rec["total"], flush=True)
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
