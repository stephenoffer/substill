"""Phase 1 of the topology experiment: do two multi-layer criteria beat substill's weight pruning?

Every method zeroes the same number of weights in every decoder linear layer of a dense LLM,
layer by layer, each layer from the inputs the already-pruned layers before it produce. Data,
calibration and evaluation are the junk survey's (scripts/junk/sweep.py), so the ``substill``
rows reproduce docs/results/junk/<model>-weights.json. Nothing is trained.

Methods (experiments/topology/criteria.py):
    substill            substill.compression.weight_prune, per-row OBS refit on E[x x^T]
    centered            same, on the input covariance, with the mean moved into a bias
    global              rows compete within each block (SparseGPT's original choice); control
    sensitive           rows compete, weighted by downstream sensitivity E[(dL/dy_i)^2]
    sensitive+centered  both
    dense-target        refit each layer to the dense model's output, not its own (idea 3)
    dense-target+centered  that, on covariances, with a bias
    dense-writers       dense target only for o_proj and down_proj; substill elsewhere
    layer-sensitive     substill's per-row pruning, each layer's sparsity set by one threshold
                        on the estimated loss increase s_i E[x_j^2] W_ij^2 (target +- 0.1)
    layer-energy        the same allocation by output energy E[x_j^2] W_ij^2 alone; control

Biases added to layers that had none are counted against the weights removed.

    python -m experiments.topology.run out.json unsloth/Llama-3.2-1B
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from experiments.topology.criteria import (
    MomentRecorder,
    OutputSensitivity,
    dense_bias,
    dense_target,
    layer_sparsities,
    loss_saliency,
    prune_centered,
    prune_weighted,
)
from scripts.junk.llm_dead import quality
from scripts.junk.llm_weights import layer_inputs, linears, per_layer_kwargs
from scripts.junk.sweep import DEV, count, llm_setup
from substill.compression.weight_prune import prune_weights

METHODS = (
    "substill",
    "centered",
    "global",
    "sensitive",
    "sensitive+centered",
    "dense-target",
    "dense-target+centered",
    "dense-writers",
    "layer-sensitive",
    "layer-energy",
)
WRITERS = ("o_proj", "down_proj")  # write into the residual stream; no nonlinearity follows


def decoder_linears(model):
    """Every prunable linear layer of the decoder, by module name."""
    return {
        n: m
        for n, m in model.named_modules()
        if isinstance(m, nn.Linear) and ".layers." in n and m.out_features > 1
    }


def sensitivities(model, calib):
    """``(E[(dL/dy)^2], E[x^2])`` of every decoder linear layer, by module name.

    ``L`` is the dense model's next-token loss; one calibration sequence per backward pass.
    """
    names, mods = zip(*decoder_linears(model).items(), strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    emb = model.get_input_embeddings().register_forward_hook(lambda m, a, o: o.requires_grad_())
    with torch.enable_grad(), OutputSensitivity(list(mods)) as rec:
        for ids in calib:
            ids = ids[None].to(DEV)
            model(ids, labels=ids).loss.backward()
    emb.remove()
    return {n: (rec.sensitivity(i), rec.input_energy(i)) for i, n in enumerate(names)}


@torch.no_grad()
def allocate(model, sens, target, use_sensitivity, sample=1 << 18, spread=0.1):
    """Per-layer sparsity for the ``layer-*`` methods, from the dense model's saliencies."""
    g = torch.Generator().manual_seed(0)
    samples, sizes = {}, {}
    for name, lin in decoder_linears(model).items():
        s, e = sens[name]
        sal = loss_saliency(lin.weight, s if use_sensitivity else torch.ones_like(s), e)
        idx = torch.randint(sal.numel(), (min(sample, sal.numel()),), generator=g)
        samples[name], sizes[name] = sal.flatten()[idx.to(sal.device)].cpu(), sal.numel()
    return layer_sparsities(samples, sizes, target, spread)


def _out(o):
    return o[0] if isinstance(o, tuple) else o


@torch.no_grad()
def prune_model(model, xs, kw, method, sparsity, sens, n=0, m=0):
    """Prune every decoder linear layer; returns (weights zeroed, bias entries added).

    ``dense-target`` methods carry the dense model's activations beside the pruned ones, so
    each layer can be fitted to what the dense model computes there.
    """
    names = {mod: name for name, mod in model.named_modules()}
    dense = [x.clone() for x in xs] if method.startswith("dense") else None
    zeroed = added = 0
    layers = model.get_decoder().layers
    kws = per_layer_kwargs(kw, len(xs), len(layers))
    for li, layer in enumerate(layers):
        lins = linears(layer)
        with MomentRecorder(lins) as rec:
            for b, x in enumerate(xs):
                if dense is not None:  # the layer is still dense here: its output is the dense one
                    rec.capture = True
                    dense[b] = _out(layer(dense[b], **kws[b][li]))
                    rec.capture = False
                layer(x, **kws[b][li])
        for i, lin in enumerate(lins):
            second, mean = rec.moments(i)
            rw = sens[names[lin]][0] if method.startswith("sensitive") else None
            sp = sparsity[names[lin]] if isinstance(sparsity, dict) else sparsity
            delta = None
            if method in ("substill", "layer-sensitive", "layer-energy") or (
                method == "dense-writers" and not names[lin].endswith(WRITERS)
            ):
                new = prune_weights(lin.weight, second, sp, n=n, m=m, how="refit")
            elif method.startswith("dense"):
                centered = method.endswith("centered")
                wc, h = dense_target(
                    lin.weight, second, mean, *rec.dense_moments(i), centered=centered
                )
                new = prune_weighted(wc, h, sp, per_row=True, n=n, m=m).to(lin.weight.dtype)
                if centered:
                    delta = dense_bias(lin.weight, new, mean, rec.dense_moments(i)[1])
            elif method.endswith("centered"):
                new, delta = prune_centered(
                    lin.weight, second, mean, sp, rw, per_row=method == "centered", n=n, m=m
                )
            else:
                new = prune_weighted(lin.weight, second, sp, rw, n=n, m=m)
            zeroed += int((new == 0).sum()) - int((lin.weight == 0).sum())
            lin.weight.copy_(new)
            if delta is not None:
                if lin.bias is None:
                    lin.bias = nn.Parameter(torch.zeros_like(delta, dtype=lin.weight.dtype))
                    added += lin.out_features
                lin.bias.add_(delta.to(lin.bias.dtype))
        for b, x in enumerate(xs):  # the next layer sees this one pruned
            xs[b] = _out(layer(x, **kws[b][li]))
    return zeroed, added


def main():
    """Run every method at every sparsity on one model and write the results as JSON."""
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--calib", type=int, default=128)
    p.add_argument("--ppl-windows", type=int, default=64)
    p.add_argument("--mc", type=int, default=1000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--sparsity", type=float, nargs="+", default=[0.5, 0.6, 0.7])
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--spread", type=float, default=0.1, help="layer-* sparsity limit around target")
    args = p.parse_args()
    torch.manual_seed(0)
    tic = time.monotonic()
    model, _, _, evaluate = llm_setup(args.model, args)
    model.config.use_cache = False
    calib, total = evaluate.data["calib"], count(model)
    saved = {
        name: (
            mod.weight.detach().cpu().clone(),
            None if mod.bias is None else mod.bias.detach().cpu().clone(),
        )
        for name, mod in decoder_linears(model).items()
    }
    rec = {"model": args.model, "args": vars(args), "parameters": total, "base": evaluate()}
    print(args.model, rec["base"], flush=True)
    t0 = time.monotonic()
    needs = any(x.startswith(("sensitive", "layer")) for x in args.methods)
    sens = sensitivities(model, calib) if needs else {}
    rec["sensitivity_seconds"] = time.monotonic() - t0
    plan = [(meth, s, 0, 0) for s in args.sparsity for meth in args.methods]
    plan += [
        (meth, 0.5, 2, 4)
        for meth in (
            "substill",
            "centered",
            "dense-target",
            "dense-target+centered",
            "dense-writers",
        )
        if meth in args.methods
    ]
    rec["runs"] = []
    for method, sparsity, n, m in plan:
        t0 = time.monotonic()
        xs, kw = layer_inputs(model, calib, args.batch)
        layer_sp = None
        if method.startswith("layer"):
            layer_sp = allocate(
                model, sens, sparsity, method == "layer-sensitive", spread=args.spread
            )
        zeroed, added = prune_model(model, xs, kw, method, layer_sp or sparsity, sens, n, m)
        del xs
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        out = evaluate()
        run = {
            "method": method,
            "sparsity": sparsity,
            "pattern": f"{n}:{m}" if m else "unstructured",
            "zeroed": zeroed,
            "bias_added": added,
            "removed_fraction": (zeroed - added) / total,
            "layer_sparsity": layer_sp,
            "quality": quality(rec["base"], out),
            **out,
            "seconds": time.monotonic() - t0,
        }
        rec["runs"].append(run)
        print(run, flush=True)
        mods = decoder_linears(model)
        with torch.no_grad():
            for name, (w, b) in saved.items():
                mods[name].weight.copy_(w.to(DEV))
                mods[name].bias = (
                    None if b is None else nn.Parameter(b.to(DEV), requires_grad=False)
                )
    rec["after_restore"] = evaluate()
    rec["seconds"] = time.monotonic() - tic
    rec["device"] = torch.cuda.get_device_name() if DEV.type == "cuda" else "cpu"
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
