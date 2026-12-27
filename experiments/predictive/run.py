"""Predict, then prune the residual: each layer as a low-rank part plus a sparse part.

Predictive coding sends only what a prediction misses (Rao and Ballard 1999). Here a cheap
low-rank map predicts each layer's output and a sparse matrix carries the rest: ``W = A B + S``
(sparse plus low rank, OATS, Zhang and Papyan 2025). Per decoder linear layer, layer by layer
as substill prunes: ``A B`` is the rank-``r`` truncation of ``(W - S) D`` mapped back by
``D^-1`` (``D`` the input's RMS per channel, OATS's activation-aware scaling), and ``S`` is
substill's prune and refit of ``W - A B`` against the layer's input Gram; three alternations.
Then ``experiments/topology/grow.py``'s ``gradual`` recipe (imported unchanged) prunes ``S``
further during distillation while ``A`` and ``B`` train with everything else.

Arm ``lrs-<kappa>`` gives the low-rank part ``kappa`` of each layer's kept budget, so
``r = kappa * keep * out * in / (out + in)``, and ``S`` keeps the rest: every arm stores the
same number of values as ``g`` (the plain recipe) at ``--target``.

    python -m experiments.predictive.run out.json unsloth/Llama-3.2-1B --arms g lrs-0.2
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer

from experiments.topology.grow import Pruner
from scripts.junk.llm_recover import score
from scripts.junk.llm_weights import layer_inputs, linears, per_layer_kwargs, prune_model
from scripts.junk.recover import llm_trainer
from scripts.junk.sweep import llm_setup
from substill.compression.mlp_width import GramRecorder
from substill.compression.weight_prune import prune_weights


def rank_for(lin: nn.Linear, kappa: float, keep: float) -> int:
    """The low-rank part's rank: ``kappa`` of the layer's kept values."""
    o, i = lin.weight.shape
    return max(1, round(kappa * keep * o * i / (o + i)))


@torch.no_grad()
def split(w: torch.Tensor, gram: torch.Tensor, count: int, rank: int, sparsity: float, rounds=3):
    """``w ~ A B + S``: ``A`` (out x rank), ``B`` (rank x in), ``S`` with ``sparsity`` zeros."""
    w = w.float()
    d = (gram.diagonal().float() / count).sqrt().clamp_min(1e-6)
    s = torch.zeros_like(w)
    for _ in range(rounds):
        u, sv, vh = torch.linalg.svd((w - s) * d, full_matrices=False)
        a, b = u[:, :rank] * sv[:rank], vh[:rank] / d
        s = prune_weights(w - a @ b, gram, sparsity, how="refit").float()
    return a, b, s


def attach(lin: nn.Linear, a: torch.Tensor, b: torch.Tensor):
    """Give ``lin`` a trainable low-rank path: ``y = x S^T + (x B^T) A^T``."""
    lin.lr_a = nn.Parameter(a.to(lin.weight.dtype))
    lin.lr_b = nn.Parameter(b.to(lin.weight.dtype))
    return lin.register_forward_hook(
        lambda m, inp, out: out + (inp[0] @ m.lr_b.T.to(inp[0].dtype)) @ m.lr_a.T.to(inp[0].dtype)
    )


@torch.no_grad()
def decompose(model, xs, kw, kappa, keep, sparsity):
    """Split every decoder linear layer, layer by layer; returns the hooks and stored values."""
    hooks, stored = [], 0
    layers = model.get_decoder().layers
    kws = per_layer_kwargs(kw, len(xs), len(layers))
    for li, layer in enumerate(layers):
        lins = linears(layer)
        with GramRecorder(lins) as rec:
            for b, x in enumerate(xs):
                layer(x, **kws[b][li])
        for lin, g, c in zip(lins, rec.gram, rec.count, strict=True):
            r = rank_for(lin, kappa, keep)
            a, b, s = split(lin.weight, g, c, r, sparsity)
            lin.weight.copy_(s)
            hooks.append(attach(lin, a, b))
            stored += r * sum(lin.weight.shape)
        del rec
        for i, x in enumerate(xs):  # the next layer sees this one decomposed
            out = layer(x, **kws[i][li])
            xs[i] = out[0] if isinstance(out, tuple) else out
    return hooks, stored


def main():
    """Run every arm on one model and write the results as JSON."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--arms", nargs="+", default=["g", "lrs-0.1", "lrs-0.2", "lrs-0.3"])
    p.add_argument("--target", type=float, default=0.7, help="share of values not stored")
    p.add_argument("--ramp", type=float, default=0.6)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--mc", type=int, default=1000)
    p.add_argument("--ppl-windows", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    for arm in args.arms:
        if not re.fullmatch(r"g|lrs-0?\.\d+", arm):
            p.error(f"bad arm {arm!r}")
    args.swap, args.develop_every, args.features = 0.0, 0, 0.0  # what Pruner and distill read
    keep = 1 - args.target
    tic = time.monotonic()
    setup = argparse.Namespace(
        seq=2048, calib=128, ppl_windows=args.ppl_windows, mc=args.mc, batch=4
    )
    model, _, _, evaluate = llm_setup(args.model, setup)
    model.config.use_cache = False
    model.float()  # train in float32 under bf16 autocast, as grow.py does
    rec = {"model": args.model, "args": vars(args), "base": evaluate(), "runs": []}
    print("base", rec["base"], flush=True)
    teacher = model.eval().requires_grad_(False)
    train = llm_trainer(args, AutoTokenizer.from_pretrained(args.model))
    target = args.target
    for arm in args.arms:
        kappa = float(arm[4:]) if arm != "g" else 0.0
        args.target = 1 - keep * (1 - kappa)  # S's final sparsity
        args.start = args.target - 0.2
        torch.manual_seed(args.seed)
        student = copy.deepcopy(teacher)
        lins = [lin for layer in student.get_decoder().layers for lin in linears(layer)]
        xs, kw = layer_inputs(student, evaluate.data["calib"], 4)
        hooks, low_rank = [], 0
        if kappa:
            hooks, low_rank = decompose(student, xs, kw, kappa, keep, args.start)
        else:
            with torch.no_grad():
                prune_model(student, xs, kw, args.start, "refit")
        del xs
        torch.cuda.empty_cache()
        student.requires_grad_(True)
        run = {"arm": arm, "kappa": kappa, "sparse_start": args.start, "sparse_target": args.target}
        run["one_shot"] = score(student, evaluate.data, None, rec["base"])
        print(arm, "one shot", run, flush=True)
        student.gradient_checkpointing_enable()
        pruner = Pruner(lins, args, "gradual")
        t0 = time.monotonic()
        trace = train(teacher, student, on_step=pruner)
        student.eval()
        pruner.remove()
        run["recovered"] = score(student, evaluate.data, None, rec["base"])
        run["train_seconds"] = time.monotonic() - t0
        total = sum(lin.weight.numel() for lin in lins)
        nnz = sum(int((lin.weight != 0).sum()) for lin in lins)
        run["sparse_kept"], run["low_rank_values"] = nnz / total, low_rank / total
        run["stored"] = (nnz + low_rank) / total  # every arm should store 1 - target
        run["kd_trace"] = trace[::50]
        rec["runs"].append(run)
        print(arm, {k: v for k, v in run.items() if k != "kd_trace"}, flush=True)
        for h in hooks:
            h.remove()
        del student, pruner, lins, hooks  # each holds the student: free it before the next arm
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(rec, indent=1))
    args.target = target
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
