"""Consolidated recovery: keep the teacher's important weights while distillation moves the rest.

Synapses that carry important, old memories become hard to change; new learning goes to the
plastic ones (metaplasticity, Abraham and Bear 1996; cascade synapses, Benna and Fusi 2016;
elastic weight consolidation, Kirkpatrick et al. 2017). Every arm runs
``experiments/topology/grow.py``'s ``gradual`` recipe (imported unchanged) to 70% removed with
the same data, steps and loss. Importance is the teacher's diagonal empirical Fisher ``F`` of
the language-model loss on 128 sequences of the ``mixed`` calibration set
(``experiments/experience``), normalised to mean 1 within each layer.

* ``g70``: the recipe.
* ``ewc-<lam>``: after every optimizer step, each surviving weight moves back toward the
  teacher's value by ``min(1, lam F)`` of the gap: the proximal step of the penalty
  ``lam/2 sum F (W - W0)^2`` taken outside Adam, so its pull does not depend on Adam's scaling.
* ``meta-<alpha>``: each weight's optimizer step is shrunk to ``1 / (1 + alpha F)`` of itself:
  important weights stay plastic, but slow.

    python -m experiments.consolidate.run out.json unsloth/Llama-3.2-1B --arms g70 ewc-1e-3
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from experiments.experience.calibrate import calibration_sets
from experiments.topology.grow import Pruner
from scripts.junk.llm_recover import score
from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.recover import llm_trainer
from scripts.junk.sweep import DEV, llm_setup


def fisher(model, lins, seqs) -> list[torch.Tensor]:
    """Mean squared per-sequence gradient of the LM loss for each layer, mean 1 per layer."""
    acc = [torch.zeros_like(lin.weight, dtype=torch.float32) for lin in lins]
    model.requires_grad_(False)
    for lin in lins:
        lin.weight.requires_grad_(True)
    for s in seqs:
        x = s[None].to(DEV)
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            loss = model(x, labels=x).loss
        loss.backward()
        for a, lin in zip(acc, lins, strict=True):
            a += lin.weight.grad.float().square()
            lin.weight.grad = None
    model.requires_grad_(False)
    return [(a / a.mean().clamp_min(1e-30)).to(torch.bfloat16) for a in acc]


def consolidating(lins, teacher_lins, fis, pruner, arm):
    """The step callback: prune on schedule, then pull back (ewc) or slow down (meta)."""
    kind, _, k = arm.partition("-")
    k = float(k) if k else 0.0
    prev = [lin.weight.detach().clone() for lin in lins] if kind == "meta" else None

    @torch.no_grad()
    def on_step(step, opt):
        if kind == "ewc":
            for lin, t, f in zip(lins, teacher_lins, fis, strict=True):
                w = lin.weight
                w.sub_((k * f.float()).clamp_(max=1) * (w - t.weight))
        elif kind == "meta":
            for lin, p, f in zip(lins, prev, fis, strict=True):
                w = lin.weight
                w.copy_(p + (w - p) / (1 + k * f.float()))
        pruner(step, opt)
        for lin, m in zip(lins, pruner.masks, strict=True):
            lin.weight.mul_(m)  # cut weights stay cut: the pull acts on survivors only
        if prev is not None:
            for lin, p in zip(lins, prev, strict=True):
                p.copy_(lin.weight)

    return on_step


def main():
    """Run every arm on one model and write the results as JSON."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--arms", nargs="+", default=["g70", "ewc-1e-4", "ewc-1e-3", "ewc-1e-2"])
    p.add_argument("--fisher-seqs", type=int, default=128)
    p.add_argument("--target", type=float, default=0.7)
    p.add_argument("--start", type=float, default=0.5)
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
        if not re.fullmatch(r"g70|(ewc|meta)-[0-9.e+-]+", arm):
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
    teacher_lins = [lin for layer in model.get_decoder().layers for lin in linears(layer)]
    if any(a != "g70" for a in args.arms):
        sets = calibration_sets(evaluate.data["tok"], evaluate.data["calib"], 128, 2048)
        t0 = time.monotonic()
        fis = fisher(model, teacher_lins, sets["mixed"][: args.fisher_seqs])
        rec["fisher_seconds"] = time.monotonic() - t0
        top = torch.cat([f.flatten()[::97].float() for f in fis])
        rec["fisher_spread"] = {q: float(top.quantile(q)) for q in (0.5, 0.9, 0.99, 0.999)}
        print("fisher", rec["fisher_spread"], flush=True)
    else:
        fis = None
    teacher = model.eval().requires_grad_(False)
    train = llm_trainer(args, AutoTokenizer.from_pretrained(args.model))
    for arm in args.arms:
        torch.manual_seed(args.seed)
        student = copy.deepcopy(teacher).requires_grad_(True)
        lins = [lin for layer in student.get_decoder().layers for lin in linears(layer)]
        xs, kw = layer_inputs(student, evaluate.data["calib"], 4)
        with torch.no_grad():
            prune_model(student, xs, kw, args.start, "refit")
        del xs
        torch.cuda.empty_cache()
        student.gradient_checkpointing_enable()
        pruner = Pruner(lins, args, "gradual")
        t0 = time.monotonic()
        trace = train(teacher, student, on_step=consolidating(lins, teacher_lins, fis, pruner, arm))
        student.eval()
        pruner.remove()
        run = {"arm": arm, "recovered": score(student, evaluate.data, None, rec["base"])}
        run["train_seconds"] = time.monotonic() - t0
        total = sum(lin.weight.numel() for lin in lins)
        run["sparsity"] = sum(int((lin.weight == 0).sum()) for lin in lins) / total
        drift = [
            float((s.weight - t.weight)[s.weight != 0].norm() / t.weight[s.weight != 0].norm())
            for s, t in zip(lins, teacher_lins, strict=True)
        ]
        run["drift"] = sum(drift) / len(drift)  # relative distance of survivors from the teacher
        run["kd_trace"] = trace[::50]
        rec["runs"].append(run)
        print(arm, {k: v for k, v in run.items() if k != "kd_trace"}, flush=True)
        del student, pruner, lins  # each holds the student: free it before the next arm
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(rec, indent=1))
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
