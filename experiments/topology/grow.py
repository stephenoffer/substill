"""Phase 2: prune while distilling, as brains do, against substill's prune-then-distill.

Every arm ends with the same share of every decoder linear layer's weights at zero, trains with
the same data, steps, loss and learning rate as scripts/junk/llm_recover.py, and is scored the
same way.

* ``oneshot``: substill prunes to ``--target`` (signal-ranked, refitted), then distillation
  trains with that mask fixed. The baseline: llm_recover.py's ``sparse`` arm.
* ``gradual``: substill prunes to ``--start``; then, every ``--every`` steps during the first
  ``--ramp`` of training, each row loses its least active connections until the cubic schedule
  reaches ``--target``. Activity is ``|W_ij| sqrt(E[x_j^2])``, with ``E[x_j^2]`` measured on
  the training batches since the last event (synaptic strength times presynaptic activity).
  Every row loses the same share: inputs compete within a neuron, and each neuron keeps its
  budget (heterosynaptic competition under homeostasis).
* ``rewire``: ``gradual``, and at each event a further share of every row's connections is
  swapped: the least active are cut and the same number regrow, at zero, where the loss
  gradient ``dL/dW_ij`` (error at the output times activity at the input) is largest. The
  share starts at ``--swap`` and decays to zero by the end of the ramp, as spine turnover
  falls when a critical period closes (RigL's rule, Evci et al. 2020).
* ``develop``: substill prunes to ``--start``; then every ``--develop-every`` steps during the
  ramp, substill's own prune and refit runs again on the student as it now is, to the cubic
  schedule's sparsity: a few large cuts that shrink over time, each one re-solving what the
  surviving connections carry (developmental pruning at a falling rate, Navlakha et al. 2015;
  total synaptic weight per dendrite conserved as small synapses go, Bourne and Harris 2011).
* ``oneshot-sq``, ``develop-sq``: the same, with SquareHead's layer-wise loss added to the
  distillation (Kurtic et al. 2023): every decoder layer's output is pulled to the teacher's.

    python -m experiments.topology.grow out.json unsloth/Llama-3.2-1B --target 0.7
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch import Tensor
from transformers import AutoTokenizer

from scripts.junk.llm_recover import score
from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.recover import llm_trainer
from scripts.junk.sweep import llm_setup

ARMS = ("oneshot", "gradual", "rewire", "develop", "oneshot-sq", "develop-sq")


def event_mask(mask: Tensor, activity: Tensor, grad: Tensor | None, keep: int, swap: int) -> Tensor:
    """The new mask of one layer: each row keeps ``keep`` connections, ``swap`` of them regrown.

    The ``keep - swap`` most active of a row's current connections survive; the ``swap``
    absent connections with the largest ``|grad|`` grow. ``activity`` must be comparable
    within a row only.
    """
    act = activity.masked_fill(~mask, -math.inf)
    survive = act.topk(keep - swap, dim=1).indices
    new = torch.zeros_like(mask).scatter_(1, survive, True)
    if swap:
        g = grad.abs().float().masked_fill(new, -math.inf)
        new.scatter_(1, g.topk(swap, dim=1).indices, True)
    return new


def cubic(step: int, ramp: int, start: float, target: float) -> float:
    """Zhu and Gupta's (2017) gradual pruning schedule: fast at first, slowing to the target."""
    return target + (start - target) * (1 - min(1.0, step / ramp)) ** 3


class Pruner:
    """Holds each layer's mask, measures input activity, and prunes or rewires on schedule.

    Call it after every optimizer step. With a ``oneshot`` arm it only holds the mask. With
    ``refit``, a callable that prunes the model in place to a given sparsity, events call it
    instead of cutting by activity.
    """

    def __init__(self, lins, args, arm: str, refit=None):
        self.lins, self.args, self.refit = lins, args, refit
        self.prune, self.rewire = not arm.startswith("oneshot"), arm == "rewire"
        self.every = args.develop_every if refit else args.every
        self.masks = [lin.weight != 0 for lin in lins]
        self.energy = [torch.zeros(lin.in_features, device=lin.weight.device) for lin in lins]
        self.grads: list[Tensor | None] = [None] * len(lins)
        self.ramp = max(1, round(args.ramp * args.steps))
        self.step = 0  # the step whose backward pass is running
        self.log = []
        self.handles = []
        for i, lin in enumerate(lins):
            self.handles.append(lin.register_forward_pre_hook(self._activity(i)))
            self.handles.append(lin.weight.register_hook(self._grad(i)))

    def _activity(self, i):
        def hook(module, a):
            if module.training:
                x = a[0].detach()
                self.energy[i] += x.float().square().reshape(-1, x.shape[-1]).sum(0)

        return hook

    def _grad(self, i):
        def hook(g):
            if self.rewire and self._is_event(self.step):  # regrowth reads the dense gradient
                self.grads[i] = g.detach().to(torch.bfloat16)
            return g.masked_fill(~self.masks[i], 0)

        return hook

    def _is_event(self, step: int) -> bool:
        return self.prune and (step + 1) % self.every == 0 and step + 1 <= self.ramp

    @torch.no_grad()
    def __call__(self, step: int, opt):
        self.step = step + 1
        if not self._is_event(step):
            return
        t = step + 1
        sparsity = cubic(t, self.ramp, self.args.start, self.args.target)
        share = self.args.swap * 0.5 * (1 + math.cos(math.pi * t / self.ramp)) if self.rewire else 0
        swapped = kept = 0
        if self.refit is not None:
            self.refit(sparsity)
        for i, lin in enumerate(self.lins):
            w, cols = lin.weight, lin.in_features
            if self.refit is not None:  # the refit chose the mask and moved the survivors
                new = alive = w != 0
            else:
                keep = max(1, round((1 - sparsity) * cols))
                swap = min(round(share * keep), keep - 1)
                act = w.abs() * self.energy[i].sqrt()
                new = event_mask(self.masks[i], act, self.grads[i], keep, swap)
                alive = new & self.masks[i]  # regrown connections start at zero
                w.mul_(alive)
            for buf in opt.state.get(w, {}).values():  # Adam's memory of a cut connection goes too
                if buf.shape == w.shape:
                    buf.mul_(alive)
            swapped += int((new & ~self.masks[i]).sum())
            kept += int(new.sum())
            self.masks[i] = new
            self.energy[i].zero_()
            self.grads[i] = None
        total = sum(m.numel() for m in self.masks)
        self.log.append({"step": t, "sparsity": 1 - kept / total, "regrown": swapped})
        print("event", self.log[-1], flush=True)

    def remove(self):
        for h in self.handles:
            h.remove()


def main():
    """Run every arm on one model and write the results as JSON."""
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--target", type=float, default=0.7, help="decoder linear sparsity at the end")
    p.add_argument("--start", type=float, default=0.5, help="gradual arms' one-shot sparsity")
    p.add_argument("--ramp", type=float, default=0.6, help="share of training spent pruning")
    p.add_argument("--every", type=int, default=100, help="steps between pruning events")
    p.add_argument("--swap", type=float, default=0.1, help="rewire's first swap share")
    p.add_argument("--develop-every", type=int, default=300, help="steps between refits")
    p.add_argument("--squarehead", type=float, default=1.0, help="weight of the -sq arms' loss")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--mc", type=int, default=1000)
    p.add_argument("--ppl-windows", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    tic = time.monotonic()
    setup = argparse.Namespace(
        seq=2048, calib=128, ppl_windows=args.ppl_windows, mc=args.mc, batch=4
    )
    model, _, _, evaluate = llm_setup(args.model, setup)
    model.config.use_cache = False
    model.float()  # train in float32 under bf16 autocast, as llm_recover.py does
    rec = {"model": args.model, "args": vars(args), "base": evaluate(), "runs": []}
    print("base", rec["base"], flush=True)
    teacher = model.eval().requires_grad_(False)
    train = llm_trainer(args, AutoTokenizer.from_pretrained(args.model))
    for arm in args.arms:
        torch.manual_seed(args.seed)
        student = copy.deepcopy(teacher).requires_grad_(True)
        lins = [lin for layer in student.get_decoder().layers for lin in linears(layer)]
        xs, kw = layer_inputs(student, evaluate.data["calib"], 4)
        with torch.no_grad():
            prune_model(
                student, xs, kw, args.target if arm.startswith("oneshot") else args.start, "refit"
            )
        del xs
        torch.cuda.empty_cache()
        student.gradient_checkpointing_enable()
        refit = None
        if arm.startswith("develop"):

            def refit(sparsity, model=student):
                was = model.training
                model.eval()
                xs, kw = layer_inputs(model, evaluate.data["calib"], 4)
                prune_model(model, xs, kw, sparsity, "refit")
                model.train(was)

        pruner = Pruner(lins, args, arm, refit)
        run = {"arm": arm, "one_shot": score(student, evaluate.data, None, rec["base"])}
        print(arm, "one shot", run, flush=True)
        t0 = time.monotonic()
        args.features = args.squarehead if arm.endswith("-sq") else 0.0
        trace = train(teacher, student, on_step=pruner)
        student.eval()
        pruner.remove()
        run["recovered"] = score(student, evaluate.data, None, rec["base"])
        run["train_seconds"] = time.monotonic() - t0
        total = sum(lin.weight.numel() for lin in lins)
        run["sparsity"] = sum(int((lin.weight == 0).sum()) for lin in lins) / total
        run["events"], run["kd_trace"] = pruner.log, trace[::50]
        rec["runs"].append(run)
        print(arm, {k: v for k, v in run.items() if k not in ("kd_trace", "events")}, flush=True)
        del student, pruner, lins, refit  # each holds the student: free it before the next arm
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(rec, indent=1))
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
