"""The library version of what worked: gradual pruning, per-layer allocation, and both.

Every arm uses only substill's own modules for pruning (``prune_weights``,
``substill.compression.gradual``, ``substill.compression.allocation``) and the shared
distillation of ``scripts/junk/recover.py`` (3,000 steps of 4 x 1,024 C4 tokens, forward KL),
and ends with 70% of every decoder linear layer's weights removed overall.

* ``gradual``: ``prune_weights`` to 50% everywhere, then ``GradualPruner`` to 70%. Should
  reproduce ``experiments/topology``'s ``gradual`` (62.3-67.2% on Qwen2.5-0.5B, 57.4-58.9% on
  Llama-3.2-1B).
* ``gradual-alloc``: per-layer targets from ``layer_sparsities`` (spread 0.1) on the dense
  model's loss saliency; each layer starts 20 points below its target.
* ``gradual-alloc-0.25``: the same with spread 0.25 (no layer past 95%): more freedom between
  layers.
* ``oneshot-alloc``: pruned to the per-layer targets at once, then distilled with the mask fixed.

    python -m experiments.refine.run out.json Qwen/Qwen2.5-0.5B --arms gradual gradual-alloc
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.junk.llm_recover import score
from scripts.junk.llm_weights import layer_inputs, linears, per_layer_kwargs
from scripts.junk.recover import llm_trainer
from scripts.junk.sweep import DEV, llm_setup
from substill.compression.allocation import OutputSensitivity, layer_sparsities, loss_saliency
from substill.compression.gradual import GradualPruner
from substill.compression.mlp_width import GramRecorder
from substill.compression.weight_prune import prune_weights

ARMS = ("gradual", "gradual-alloc", "gradual-alloc-0.25", "oneshot-alloc")


def decoder_linears(model):
    """Every decoder linear layer, in order."""
    return [lin for layer in model.get_decoder().layers for lin in linears(layer)]


def allocation(model, calib, target, spread):
    """Per-layer sparsity (decoder order) from the dense model's loss saliency."""
    lins = decoder_linears(model)
    model.requires_grad_(False)
    emb = model.get_input_embeddings().register_forward_hook(lambda m, a, o: o.requires_grad_())
    with torch.enable_grad(), OutputSensitivity(lins) as rec:
        for ids in calib:
            ids = ids[None].to(DEV)
            model(ids, labels=ids).loss.backward()
    emb.remove()
    sal = [
        loss_saliency(lin.weight, rec.sensitivity(i), rec.input_energy(i))
        for i, lin in enumerate(lins)
    ]
    return layer_sparsities(sal, target, spread=spread)


@torch.no_grad()
def prune_layers(model, xs, kw, sparsity):
    """``prune_weights`` (refit) on every decoder linear layer, each to its own sparsity.

    ``sparsity`` is in decoder order; each layer is measured on the inputs of the layers already
    pruned, as ``scripts/junk/llm_weights.prune_model`` does.
    """
    it = iter(sparsity)
    layers = model.get_decoder().layers
    kws = per_layer_kwargs(kw, len(xs), len(layers))
    for li, layer in enumerate(layers):
        lins = linears(layer)
        with GramRecorder(lins) as rec:
            for b, x in enumerate(xs):
                layer(x, **kws[b][li])
        for lin, g in zip(lins, rec.gram, strict=True):
            lin.weight.copy_(prune_weights(lin.weight, g, next(it), how="refit"))
        del rec
        for i, x in enumerate(xs):
            out = layer(x, **kws[i][li])
            xs[i] = out[0] if isinstance(out, tuple) else out


def main():
    """Run every arm on one model and write the results as JSON."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--target", type=float, default=0.7)
    p.add_argument("--start-gap", type=float, default=0.2, help="start this far below target")
    p.add_argument("--sens-seqs", type=int, default=32)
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
    args.features = 0.0
    tic = time.monotonic()
    setup = argparse.Namespace(
        seq=2048, calib=128, ppl_windows=args.ppl_windows, mc=args.mc, batch=4
    )
    model, _, _, evaluate = llm_setup(args.model, setup)
    model.config.use_cache = False
    model.float()  # train in float32 under bf16 autocast, as the experiments do
    rec = {"model": args.model, "args": vars(args), "base": evaluate(), "runs": []}
    print("base", rec["base"], flush=True)
    n = len(decoder_linears(model))
    alloc = {}
    for arm in args.arms:
        if "alloc" in arm:
            spread = 0.25 if arm.endswith("0.25") else 0.1
            if spread not in alloc:
                alloc[spread] = allocation(
                    model, evaluate.data["calib"][: args.sens_seqs], args.target, spread
                )
    rec["allocation"] = {str(k): v for k, v in alloc.items()}
    teacher = model.eval().requires_grad_(False)
    train = llm_trainer(args, AutoTokenizer.from_pretrained(args.model))
    for arm in args.arms:
        targets = (
            alloc[0.25 if arm.endswith("0.25") else 0.1] if "alloc" in arm else [args.target] * n
        )
        starts = targets if arm.startswith("oneshot") else [t - args.start_gap for t in targets]
        torch.manual_seed(args.seed)
        student = copy.deepcopy(teacher)
        lins = decoder_linears(student)
        xs, kw = layer_inputs(student, evaluate.data["calib"], 4)
        prune_layers(student, xs, kw, starts)
        del xs
        torch.cuda.empty_cache()
        student.requires_grad_(True)
        run = {"arm": arm, "one_shot": score(student, evaluate.data, None, rec["base"])}
        print(arm, "one shot", run, flush=True)
        student.gradient_checkpointing_enable()
        pruner = GradualPruner(
            lins, targets, args.steps, ramp=args.ramp, every=args.every, start=starts
        )
        t0 = time.monotonic()
        trace = train(teacher, student, on_step=lambda step, opt, pr=pruner: pr.step(opt))
        student.eval()
        pruner.remove()
        run["recovered"] = score(student, evaluate.data, None, rec["base"])
        run["train_seconds"] = time.monotonic() - t0
        total = sum(lin.weight.numel() for lin in lins)
        run["sparsity"] = sum(int((lin.weight == 0).sum()) for lin in lins) / total
        run["events"], run["kd_trace"] = pruner.log, trace[::50]
        rec["runs"].append(run)
        print(arm, {k: v for k, v in run.items() if k not in ("kd_trace", "events")}, flush=True)
        del student, pruner, lins  # each holds the student: free it before the next arm
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(rec, indent=1))
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
