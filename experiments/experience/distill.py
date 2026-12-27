"""Phase 1: does a use-matched calibration still help once the pruned model is distilled?

Each arm is ``<calibration>:<recipe>``. The calibration set (``calibrate.calibration_sets``)
is what substill's prune and refit measure; the recipe is ``oneshot`` (prune to ``--target``,
then distil with the mask fixed) or ``gradual`` (prune to ``--start``, then cut by activity
during distillation), exactly as in ``experiments/topology/grow.py``, whose code this imports
unchanged. Distillation data, loss and steps are the same for every arm (C4, forward KL).

    python -m experiments.experience.distill out.json unsloth/Llama-3.2-1B
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from experiments.experience.calibrate import calibration_sets
from experiments.topology.grow import Pruner
from scripts.junk.llm_recover import score
from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.recover import llm_trainer
from scripts.junk.sweep import llm_setup


def main():
    """Run every arm and write the results to `out`."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument(
        "--arms", nargs="+", default=["c4:gradual", "mixed:gradual", "c4:oneshot", "mixed:oneshot"]
    )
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
    args.swap, args.develop_every, args.features = 0.0, 0, 0.0  # what Pruner and distill read
    tic = time.monotonic()
    setup = argparse.Namespace(
        seq=2048, calib=128, ppl_windows=args.ppl_windows, mc=args.mc, batch=4
    )
    model, _, _, evaluate = llm_setup(args.model, setup)
    model.config.use_cache = False
    model.float()  # train in float32 under bf16 autocast, as grow.py does
    sets = calibration_sets(evaluate.data["tok"], evaluate.data["calib"], 128, 2048)
    rec = {"model": args.model, "args": vars(args), "base": evaluate(), "runs": []}
    print("base", rec["base"], flush=True)
    teacher = model.eval().requires_grad_(False)
    train = llm_trainer(args, AutoTokenizer.from_pretrained(args.model))
    for arm in args.arms:
        calib, recipe = arm.split(":")
        torch.manual_seed(args.seed)
        student = copy.deepcopy(teacher).requires_grad_(True)
        lins = [lin for layer in student.get_decoder().layers for lin in linears(layer)]
        xs, kw = layer_inputs(student, sets[calib], 4)
        with torch.no_grad():
            prune_model(
                student, xs, kw, args.target if recipe == "oneshot" else args.start, "refit"
            )
        del xs
        torch.cuda.empty_cache()
        student.gradient_checkpointing_enable()
        pruner = Pruner(lins, args, recipe)
        run = {"arm": arm, "one_shot": score(student, evaluate.data, None, rec["base"])}
        print(arm, "one shot", run, flush=True)
        t0 = time.monotonic()
        trace = train(teacher, student, on_step=pruner)
        student.eval()
        pruner.remove()
        run["recovered"] = score(student, evaluate.data, None, rec["base"])
        run["train_seconds"] = time.monotonic() - t0
        total = sum(lin.weight.numel() for lin in lins)
        run["sparsity"] = sum(int((lin.weight == 0).sum()) for lin in lins) / total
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
