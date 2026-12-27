"""Bits, not synapses: quantize the weights that survive gradual pruning.

A synapse stores about 4.1-4.7 bits (Bartol et al. 2015), so brains save by precision as well
as by connection count. Every arm runs ``experiments/topology/grow.py``'s ``gradual`` recipe
(imported unchanged) with the same data, steps and loss; the ``-qN`` arms switch on N-bit
fake quantization (symmetric, per group of ``--group`` inputs, straight-through gradient) of
every decoder linear layer from the end of the pruning ramp, so the last 40% of training
adapts the surviving weights to their grid. Symmetric rounding keeps a cut weight at exactly
zero, and every group's range is set by its surviving weights.

Arms are ``g<removed %>[-q<bits>]`` or ``dense-q<bits>``: ``g70`` is the clean recipe,
``g70-q4`` the same with 4-bit survivors, ``g50-q4`` prunes less and quantizes, and
``dense-q3`` prunes nothing. A gradual arm starts at 20 points below its target.

    python -m experiments.quantal.run out.json unsloth/Llama-3.2-1B
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from experiments.topology.grow import Pruner
from scripts.junk.llm_recover import score
from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.recover import llm_trainer
from scripts.junk.sweep import llm_setup


def fake_quant(w: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    """Symmetric per-group rounding of ``w`` to ``bits``, with a straight-through gradient."""
    qmax = (1 << (bits - 1)) - 1
    rows, cols = w.shape
    g = F.pad(w, (0, -cols % group)).reshape(rows, -1, group)  # zeros leave a range unchanged
    scale = (g.detach().abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-8)
    q = g / scale
    return ((q + (q.round().clamp(-qmax, qmax) - q).detach()) * scale).reshape(rows, -1)[:, :cols]


def quantize(lins, bits: int, group: int) -> None:
    """From now on, every layer in ``lins`` computes with its weight fake-quantized."""
    for lin in lins:
        lin.forward = lambda x, lin=lin: F.linear(
            x, fake_quant(lin.weight, bits, group).to(x.dtype), lin.bias
        )


def bits_per_weight(removed: float, bits: int | None, group: int, pruned: bool) -> dict:
    """Storage per original weight: kept values, their groups' scales, and the mask as a bitmap.

    :func:`fake_quant` quantizes the original contiguous groups of ``group`` inputs, pruned
    zeros included, so every group keeps its fp16 scale however few of its weights survive:
    ``16 / group`` bits per original weight, not scaled by the kept share. ``pruned`` says
    whether the arm pruned at all: a dense model whose weights include a few exact zeros
    stores no mask. Non-eligible weights, padding and file overhead are not counted.
    """
    kept = 1 - removed
    values = kept * (16.0 if bits is None else bits)
    scales = 0.0 if bits is None else 16 / group
    mask = 1.0 if pruned else 0.0
    return {"values": values, "scales": scales, "mask": mask, "total": values + scales + mask}


def main():
    """Run every arm on one model and write the results as JSON."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--arms", nargs="+", default=["g70", "g70-q4", "g50-q4", "dense-q4", "dense-q3"])
    p.add_argument("--group", type=int, default=128)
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
        if not re.fullmatch(r"(g\d\d|dense)(-q\d)?", arm) or arm == "dense":
            p.error(f"bad arm {arm!r}")
    args.swap, args.develop_every, args.features = 0.0, 0, 0.0  # what Pruner and distill read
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
    qstart = max(1, round(args.ramp * args.steps))
    for arm in args.arms:
        shape, _, q = arm.partition("-q")
        bits = int(q) if q else None
        target = 0.0 if shape == "dense" else int(shape[1:]) / 100
        args.target, args.start = target, max(0.0, target - 0.2)
        torch.manual_seed(args.seed)
        student = copy.deepcopy(teacher).requires_grad_(True)
        lins = [lin for layer in student.get_decoder().layers for lin in linears(layer)]
        if args.start > 0:
            xs, kw = layer_inputs(student, evaluate.data["calib"], 4)
            with torch.no_grad():
                prune_model(student, xs, kw, args.start, "refit")
            del xs
            torch.cuda.empty_cache()
        student.gradient_checkpointing_enable()
        pruner = Pruner(lins, args, "gradual" if target > args.start else "oneshot")

        def on_step(step, opt, pruner=pruner, lins=lins, bits=bits):
            pruner(step, opt)
            if bits is not None and step + 1 == qstart:
                quantize(lins, bits, args.group)
                print("quantized to", bits, "bits at step", step + 1, flush=True)

        t0 = time.monotonic()
        trace = train(teacher, student, on_step=on_step)
        student.eval()
        pruner.remove()
        run = {"arm": arm, "bits": bits, "target": target}
        run["recovered"] = score(student, evaluate.data, None, rec["base"])
        run["train_seconds"] = time.monotonic() - t0
        total = sum(lin.weight.numel() for lin in lins)
        run["sparsity"] = sum(int((lin.weight == 0).sum()) for lin in lins) / total
        run["bits_per_weight"] = bits_per_weight(run["sparsity"], bits, args.group, target > 0)
        run["kd_trace"] = trace[::50]
        rec["runs"].append(run)
        print(arm, {k: v for k, v in run.items() if k != "kd_trace"}, flush=True)
        del student, pruner, lins, on_step  # each holds the student: free it before the next arm
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(rec, indent=1))
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
