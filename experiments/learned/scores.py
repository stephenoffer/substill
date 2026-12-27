"""Phase 1: let gradient descent choose the topology under a weight budget.

Every weight of every decoder linear layer gets a learned score; the layer uses ``W * mask``,
where the mask keeps the weights with the highest scores *over the whole model*, as many as
the budget allows. The budget is the weight term of the objective made exact: minimizing
``loss + lambda * (weights kept)`` with ``lambda`` set to hit a size has the same optimum as
minimizing ``loss`` with that many weights kept. (Putting the price in the loss instead, with
hard-concrete gates (Louizos et al. 2018) and a price that tracks the size, was tried first:
the gates lag, overshoot and shut, and a shut gate gets no gradient to reopen. See README.)

Scores learn by the straight-through rule of movement pruning (Sanh et al. 2020): the forward
pass uses the binary mask, and a score's gradient is ``dL/dW_eff * W``, the loss change from
scaling that weight. Each step a score moves ``--score-lr`` against the sign of its gradient
(sign descent: no optimizer state, which a 1B model's memory needs, and scores that compare
across layers without rescaling), so it counts the steps in which its weight helped, whether
or not the weight is currently kept: cut weights keep their values and can come back.

A score starts at its weight's activity-weighted strength ``log(|W_ij| rms(x_j))`` (the
calibration text's input energy), centred in each row so that, with no learning, the final
budget would keep the same share of every row that substill does. Learning moves weights
only where the gradient keeps disagreeing with that start.

Substill prunes to ``--start`` first (its cut weights are zero and stay out). The budget falls
from ``1 - --start`` to ``1 - --target`` over the first ``--ramp`` of training, the mask
being recomputed every ``--every`` steps; then it is fixed for the remaining steps.

    python -m experiments.learned.scores out.json unsloth/Llama-3.2-1B --target 0.7
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils import parametrize
from transformers import AutoTokenizer

from experiments.topology.criteria import loss_saliency
from experiments.topology.run import sensitivities
from scripts.junk.llm_recover import score as evaluate_student
from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.sweep import DEV, llm_setup
from substill.losses.generative_kd import forward_kl


class Scored(nn.Module):
    """A parametrization: ``weight -> weight * mask``, the mask straight-through to ``score``."""

    def __init__(self, weight: torch.Tensor, start: torch.Tensor | None = None):
        super().__init__()
        start = torch.zeros_like(weight, dtype=torch.float32) if start is None else start
        self.score = nn.Parameter(torch.where(weight != 0, start.float(), -1e4))
        self.register_buffer("mask", weight != 0)

    def forward(self, w):
        s = self.score
        return w * (self.mask + s - s.detach()).to(w.dtype)  # value: w * mask; d/ds: w


@torch.no_grad()
def remask(parts, keep: float, exact: bool = False, sample: int = 1 << 24):
    """Keep the ``keep`` share of all weights with the highest scores; returns the threshold.

    During the ramp the threshold comes from a random sample of the scores; ``exact`` uses
    them all, for the final mask.
    """
    every = torch.cat([p.score.detach().flatten() for p in parts])
    k = round(keep * every.numel())
    if exact:
        threshold = every.cpu().kthvalue(every.numel() - k + 1).values.item()
        room = k - int((every > threshold).sum())  # ties at the threshold fill what is left
        for p in parts:
            tied = p.score == threshold
            take = min(room, int(tied.sum()))
            fill = torch.zeros_like(tied).flatten()
            fill[tied.flatten().nonzero()[:take, 0]] = True
            p.mask.copy_((p.score > threshold) | fill.view_as(tied))
            room -= take
        return threshold
    idx = torch.randint(every.numel(), (min(sample, every.numel()),), device=every.device)
    threshold = every[idx].float().quantile(1 - keep).item()
    for p in parts:
        p.mask.copy_(p.score >= threshold)
    return threshold


@torch.no_grad()
def start_scores(weight, energy, share):
    """``log(|W| rms(x))``, minus each row's value at its ``share`` quantile of kept weights.

    With these scores and nothing learned, keeping every score above zero keeps the ``1 -
    share`` strongest of each row's surviving weights: substill's equal shares.
    """
    s = (weight.abs().float() * energy.float().sqrt()[None]).clamp_min(1e-30).log()
    s = s.masked_fill(weight == 0, float("nan"))
    return s - s.nanquantile(share, dim=1, keepdim=True)


@torch.no_grad()
def global_scores(saliency):
    """``log sqrt(s_i E[x_j^2] W_ij^2 / 2)``: comparable across every row and layer.

    The estimated loss increase from zeroing each weight alone (``experiments/topology``'s
    loss saliency), on the scale of ``start_scores`` (log of a weight times an activity). The
    global top-k then starts from a cross-layer allocation and can move weights between
    layers, where ``start_scores``, centred within each row, starts from equal shares.
    """
    return saliency.clamp_min(1e-30).log() / 2


@torch.no_grad()
def input_energy(model, lins, calib, batch=4):
    """``E[x_j^2]`` of every linear layer's inputs on ``calib``."""
    acc = [torch.zeros(lin.in_features, device=lin.weight.device) for lin in lins]

    def record(i):
        def hook(module, a):  # returns None: a pre-hook's return value would replace the input
            acc[i].add_(a[0].float().square().reshape(-1, a[0].shape[-1]).sum(0))

        return hook

    hooks = [lin.register_forward_pre_hook(record(i)) for i, lin in enumerate(lins)]
    for i in range(0, len(calib), batch):
        model.get_decoder()(calib[i : i + batch].to(DEV))
    for h in hooks:
        h.remove()
    return acc


def train_rows(tok, args):
    """scripts/junk/recover.py's training data: C4 documents joined with EOS, shuffled rows."""
    from datasets import load_dataset  # here, so the module imports without the llm extra

    files = [f"en/c4-validation.0000{i}-of-00008.json.gz" for i in (1, 2)]
    docs = load_dataset("allenai/c4", data_files=files, split="train")["text"]
    need, ids, n = args.steps * args.batch * args.seq + 1, [], 0
    for d in docs:
        ids.append(torch.tensor(tok(d).input_ids + [tok.eos_token_id]))
        n += len(ids[-1])
        if n >= need:
            break
    rows = torch.cat(ids)[: need - 1].view(-1, args.seq)
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(args.seed))
    return rows[order]


def run(teacher, student, parts, rows, args):
    """recover.py's distillation (AdamW, warmup then cosine, bf16 autocast), learning scores."""
    weights = [p for n, p in student.named_parameters() if not n.endswith(".score")]
    opt = torch.optim.AdamW(weights, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    ramp = round(args.ramp * args.steps)
    warm, trace, log = max(1, args.steps // 50), [], []
    student.train()
    for step in range(args.steps):
        decay = 0.5 * (1 + math.cos(math.pi * step / args.steps)) * min(1.0, (step + 1) / warm)
        opt.param_groups[0]["lr"] = args.lr * decay
        x = rows[step * args.batch : (step + 1) * args.batch].to(DEV)
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for xp in x.chunk(args.accum):  # equal micro-batches, gradients summed: less memory
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    t = teacher(xp).logits
                s = student(xp).logits
            part = forward_kl(s.float(), t.float()) / args.accum
            part.backward()
            loss += part.item()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        opt.step()
        with torch.no_grad():
            for p in parts:
                if p.score.grad is not None:
                    p.score.sub_(p.score.grad.sign(), alpha=args.score_lr)
                    p.score.grad = None
        trace.append(loss)
        t = step + 1
        if t <= ramp and (t % args.every == 0 or t == ramp):
            keep = 1 - (args.start + (args.target - args.start) * t / ramp)
            changed = [p.mask.clone() for p in parts]
            remask(parts, keep, exact=t == ramp)
            moved = sum(int((c != p.mask).sum()) for c, p in zip(changed, parts, strict=True))
            log.append({"step": t, "keep": keep, "moved": moved})
            if t % (5 * args.every) == 0 or t == ramp:
                print("mask", log[-1], "kd", round(trace[-1], 4), flush=True)
            if t == ramp:
                for p in parts:
                    p.score.requires_grad_(False)
    student.eval()
    return trace, log


def main():
    """Run the learned-scores arm on one model and write the result as JSON."""
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--target", type=float, default=0.7)
    p.add_argument("--start", type=float, default=0.5)
    p.add_argument("--ramp", type=float, default=0.6)
    p.add_argument("--every", type=int, default=20, help="steps between new masks")
    p.add_argument("--score-lr", type=float, default=0.01)
    p.add_argument(
        "--init",
        choices=["row", "global"],
        default="row",
        help="scores centred within each row (equal shares) or comparable across layers",
    )
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--accum", type=int, default=1, help="micro-batches per step (memory only)")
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
    model.float()
    rec = {"model": args.model, "args": vars(args), "base": evaluate()}
    print("base", rec["base"], flush=True)
    sens = None
    if args.init == "global":  # the dense model's E[(dL/dy)^2] and E[x^2], by module name
        sens = sensitivities(model, evaluate.data["calib"][:32])
    teacher = model.eval().requires_grad_(False)
    rows = train_rows(AutoTokenizer.from_pretrained(args.model), args)
    torch.manual_seed(args.seed)
    student = copy.deepcopy(teacher).requires_grad_(True)
    lins = [lin for layer in student.get_decoder().layers for lin in linears(layer)]
    xs, kw = layer_inputs(student, evaluate.data["calib"], 4)
    with torch.no_grad():
        prune_model(student, xs, kw, args.start, "refit")
    del xs
    torch.cuda.empty_cache()
    energy = input_energy(student, lins, evaluate.data["calib"][:32])
    share = 1 - (1 - args.target) / (1 - args.start)  # of each row's survivors, the share cut
    parts = []
    names = {m: n for n, m in student.named_modules()}
    for lin, e in zip(lins, energy, strict=True):
        if sens is None:
            start = start_scores(lin.weight, e, share)
        else:
            start = global_scores(loss_saliency(lin.weight, *sens[names[lin]]))
        parts.append(Scored(lin.weight, start))
        parametrize.register_parametrization(lin, "weight", parts[-1])
    student.gradient_checkpointing_enable()
    out = {
        "arm": "learned",
        "one_shot": evaluate_student(student, evaluate.data, None, rec["base"]),
    }
    print("one shot", out, flush=True)
    t0 = time.monotonic()
    trace, log = run(teacher, student, parts, rows, args)
    out["recovered"] = evaluate_student(student, evaluate.data, None, rec["base"])
    out["train_seconds"] = time.monotonic() - t0
    kept = [
        p.mask & (lin.parametrizations.weight.original != 0)
        for p, lin in zip(parts, lins, strict=True)
    ]
    out["sparsity"] = 1 - sum(int(k.sum()) for k in kept) / sum(k.numel() for k in kept)
    out["layer_sparsity"] = {
        names[lin]: 1 - k.float().mean().item() for k, lin in zip(kept, lins, strict=True)
    }
    out["masks"], out["kd_trace"] = log, trace[::50]
    rec["runs"] = [out]
    print(
        {k: v for k, v in out.items() if k not in ("kd_trace", "masks", "layer_sparsity")},
        flush=True,
    )
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
