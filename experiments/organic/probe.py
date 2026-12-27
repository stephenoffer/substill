"""Phase 0: is a direct synapse from a neuron layers back worth more than restoring a local one?

A substill-pruned model is run on calibration text. For a few target layers ``j`` it measures,
for every possible new synapse from MLP unit ``b`` of layer ``j - d`` to MLP unit ``a`` of layer
``j`` (added to the input of ``j``'s down projection), and for every weight pruned from layer
``j``'s own linear layers, the estimated loss decrease if that one connection were added at its
best value:

    gain = g^2 / (2 F),  g = sum_t dL/dy_t x_t,  F = sum_t (dL/dy_t)^2 x_t^2

(first order term and diagonal Fisher curvature, over every token ``t``; ``x`` is the source
activity and ``dL/dy`` the error at the target). Then, for budgets of ``K`` new connections,
it sums the ``K`` best gains in each pool: the same number of parameters spent locally or at
distance ``d``. Each gain ignores the others, so sums overstate what ``K`` together would do,
for every pool alike. The curvature is per token, not per sequence, so gains compare pools
and do not predict the loss itself; they are unchanged by rescaling a layer's activity.
Local pools report ``targets`` and ``sources`` of 1 and ``K``: they are flattened.

    python -m experiments.organic.probe out.json unsloth/Llama-3.2-1B --sparsity 0.7
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.sweep import DEV, llm_setup


def top_gains(g: torch.Tensor, f: torch.Tensor, budgets, allowed=None) -> dict:
    """Sum of the ``K`` largest ``g^2 / 2F`` for each ``K``, and how many rows and columns they use.

    Also the sum of the ``K`` largest ``|g|`` (RigL's growth rule), which unlike the gain
    depends on the scale of the source activity. ``allowed`` restricts the pool.
    """
    gain = g.square() / (2 * f.clamp_min(1e-30))
    grad = g.abs()
    if allowed is not None:
        gain, grad = gain.masked_fill(~allowed, 0), grad.masked_fill(~allowed, 0)
    flat = gain.flatten()
    out = {}
    for k in budgets:
        vals, idx = flat.topk(min(k, flat.numel()))
        out[k] = {
            "gain": vals.sum().item(),
            "grad": grad.flatten().topk(min(k, flat.numel())).values.sum().item(),
            "targets": len(torch.unique(idx // gain.shape[1])),
            "sources": len(torch.unique(idx % gain.shape[1])),
        }
    return out


def probe(model, calib, targets, distances, budgets):
    """Gains of local and distant new connections into each target layer (see module doc)."""
    layers = model.get_decoder().layers
    pairs = [(j, j - d) for j in targets for d in distances if j - d >= 0]
    sources = {i for _, i in pairs}
    acc = {}  # (j, i) -> [g, F] for distant synapses; (j, name) -> [F] for local weights
    held = {}
    local = {
        j: {n: lin for n, lin in layers[j].named_modules() if lin in linears(layers[j])}
        for j in targets
    }
    for p in model.parameters():
        p.requires_grad_(False)
    for j in targets:
        for lin in local[j].values():
            lin.weight.requires_grad_(True)
            lin.weight.grad = None

    def add(key, i, v):
        acc.setdefault(key, [torch.zeros_like(v) for _ in range(2)])[i] += v

    def on_hidden(j):  # input of down_proj: the MLP units of layer j
        def hook(module, a):
            h = a[0].detach().reshape(-1, a[0].shape[-1]).float()
            if j in sources:
                held[j] = h
            if j in targets and a[0].requires_grad:

                def on_grad(d, j=j):
                    d = d.reshape(-1, d.shape[-1]).float()
                    for jj, i in pairs:
                        if jj == j:
                            add((j, i), 0, d.T @ held[i])
                            add((j, i), 1, d.square().T @ held[i].square())

                a[0].register_hook(on_grad)

        return hook

    def on_local(j, name):  # Fisher of each local weight: sum_t dL/dy^2 x^2
        def hook(module, a, out):
            x = a[0].detach().reshape(-1, a[0].shape[-1]).float()
            out.register_hook(
                lambda d: add(
                    (j, name), 1, d.reshape(-1, d.shape[-1]).float().square().T @ x.square()
                )
            )

        return hook

    handles = [
        layer.mlp.down_proj.register_forward_pre_hook(on_hidden(k))
        for k, layer in enumerate(layers)
    ]
    for j in targets:
        handles += [lin.register_forward_hook(on_local(j, n)) for n, lin in local[j].items()]
    handles.append(
        model.get_input_embeddings().register_forward_hook(lambda m, a, o: o.requires_grad_(True))
    )
    for ids in calib:
        ids = ids[None].to(DEV)
        model(ids, labels=ids).loss.backward()
        held.clear()
    for h in handles:
        h.remove()

    out = {}
    for j in targets:
        row = {"local": {}}
        g = torch.cat([lin.weight.grad.float().flatten() for lin in local[j].values()])
        f = torch.cat([acc[(j, n)][1].flatten() for n in local[j]])
        pruned = torch.cat([(lin.weight == 0).flatten() for lin in local[j].values()])
        row["local"] = top_gains(g[None], f[None], budgets, pruned[None])
        for jj, i in pairs:
            if jj == j:
                gi, fi = acc.pop((j, i))
                row[f"d{j - i}"] = top_gains(gi, fi, budgets)
        out[j] = row
        for lin in local[j].values():
            lin.weight.requires_grad_(False)
            lin.weight.grad = None
    return out


def main():
    """Prune one model with substill, probe it, and write the gains as JSON."""
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--sparsity", type=float, default=0.7)
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--seqs", type=int, default=32, help="calibration sequences probed")
    p.add_argument(
        "--targets", type=float, nargs="+", default=[0.5, 0.75, 1.0], help="depth fractions"
    )
    p.add_argument("--distances", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--budgets", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    args = p.parse_args()
    tic = time.monotonic()
    setup = argparse.Namespace(seq=args.seq, calib=128, ppl_windows=1, mc=1, batch=4)
    model, _, _, evaluate = llm_setup(args.model, setup)
    model.float()
    model.config.use_cache = False
    calib = evaluate.data["calib"]
    n = len(model.get_decoder().layers)
    targets = sorted({min(n - 1, round(t * n)) for t in args.targets})
    with torch.no_grad():
        xs, kw = layer_inputs(model, calib, 4)
        prune_model(model, xs, kw, args.sparsity, "refit")
    del xs
    rec = {"model": args.model, "args": vars(args), "layers": n}
    rec["probe"] = probe(model, calib[: args.seqs], targets, args.distances, args.budgets)
    rec["seconds"] = time.monotonic() - tic
    for j, row in rec["probe"].items():
        print(
            f"layer {j}: "
            + "  ".join(f"{k} {v[args.budgets[1]]['gain']:.3e}" for k, v in row.items())
        )
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
