"""Phase 1: grow direct synapses between MLP units of different layers while distilling.

Both arms run experiments/topology/grow.py's ``gradual`` recipe (substill to 50%, then
activity-based pruning on a cubic schedule during distillation), imported read-only.

* ``gradual``: that recipe, to ``--target``.
* ``synapses``: the same, but each pruning event also grows direct synapses into every
  layer's MLP units (the input of its down projection) from the MLP units of the ``--reach``
  layers below, where the estimated gain ``g^2 / 2F`` is largest (phase 0's measure, from the
  event's batch: ``g = sum_t dL/dh_a x_b``, the error at the target times the activity at the
  source). New synapses start at zero and are trained like every other weight. Local pruning
  goes further to pay for them: at the end the two arms hold the same number of weights.

Synapses transmit the source's activity forward, but the source receives no gradient through
them: the synapses are trained, and the source units learn only from their own layer's paths.
Brains have no backward pass through a synapse either.

    python -m experiments.organic.synapses out.json unsloth/Llama-3.2-1B
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer

from experiments.topology.grow import Pruner
from scripts.junk.llm_recover import score
from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.recover import llm_trainer
from scripts.junk.sweep import llm_setup


class Transmit(torch.autograd.Function):
    """``h + scatter(tgt, x[..., src] * v)``, keeping nothing per synapse for the backward.

    Autograd would save the ``(tokens, synapses)`` product for every layer until the backward
    pass, which outgrows a 48 GB GPU as the synapses fill their slots. This saves only ``x``
    (alive anyway) and recomputes the value gradient in chunks. ``x`` gets no gradient.
    """

    @staticmethod
    def forward(ctx, h, x, v, src, tgt):
        ctx.save_for_backward(x, v, src, tgt)
        return h.index_add(-1, tgt, x[..., src] * v.to(h.dtype))

    @staticmethod
    def backward(ctx, g):
        x, v, src, tgt = ctx.saved_tensors
        g2, x2 = g.reshape(-1, g.shape[-1]), x.reshape(-1, x.shape[-1])
        gv = torch.cat(
            [
                (g2[:, t].float() * x2[:, s].float()).sum(0)
                for t, s in zip(tgt.split(CHUNK), src.split(CHUNK), strict=True)
            ]
        )
        return g, None, gv.to(v.dtype), None, None


CHUNK = 8192  # synapses per backward chunk


class Synapses(nn.Module):
    """Sparse synapses into each layer's MLP units from units up to ``reach`` layers back.

    Layer ``j`` has ``capacity`` slots; the first ``active[j]`` are in use. Slot ``s`` adds
    ``value[s] * h_i[src[s]]`` to unit ``tgt[s]`` of ``h_j``, where ``i = layer[s]``.
    """

    def __init__(self, model, capacity: int, reach: int, scale: float = 1.0):
        super().__init__()
        self.mlps = [layer.mlp.down_proj for layer in model.get_decoder().layers]
        dev, n = self.mlps[0].weight.device, len(self.mlps)
        self.reach, self.capacity, self.active = reach, capacity, [0] * n
        self.scale = (
            scale  # a synapse's value is scale x its parameter: Adam moves it scale x faster
        )
        self.value = nn.ParameterList(
            nn.Parameter(torch.zeros(capacity, device=dev)) for _ in range(n)
        )
        long = {"dtype": torch.long, "device": dev}
        self.layer = [torch.zeros(capacity, **long) for _ in range(n)]
        self.src = [torch.zeros(capacity, **long) for _ in range(n)]
        self.tgt = [torch.zeros(capacity, **long) for _ in range(n)]
        self.groups: list[dict] = [{} for _ in range(n)]  # source layer -> slots, for the forward
        self.held: dict[int, torch.Tensor] = {}
        self.listen = None  # set to a callable(j, h_j, grad) to see each layer's error
        self.handles = [m.register_forward_pre_hook(self._hook(j)) for j, m in enumerate(self.mlps)]

    def _hook(self, j):
        def hook(module, a):
            h = a[0]
            v = self.value[j] * self.scale
            for i, slots in self.groups[j].items():
                h = Transmit.apply(
                    h, self.held[i].detach(), v[slots], self.src[j][slots], self.tgt[j][slots]
                )
            self.held[j] = h
            if self.listen is not None and h.requires_grad:
                h.register_hook(lambda g, j=j: self.listen(j, g))
            return (h,)

        return hook

    def candidates(self, j: int, grad: torch.Tensor, k: int):
        """The ``k`` best new synapses into layer ``j`` by ``g^2 / 2F``: (gain, layer, src, tgt)."""
        d = grad.reshape(-1, grad.shape[-1]).float()
        best = []
        for i in range(max(0, j - self.reach), j):
            x = self.held[i].detach().reshape(-1, self.held[i].shape[-1]).float()
            gain = (d.T @ x).square() / (2 * (d.square().T @ x.square()).clamp_min(1e-30))
            used = self.layer[j][: self.active[j]] == i
            gain[self.tgt[j][: self.active[j]][used], self.src[j][: self.active[j]][used]] = 0
            vals, idx = gain.flatten().topk(k)
            best += [
                (v, i, int(f % gain.shape[1]), int(f // gain.shape[1]))
                for v, f in zip(vals.tolist(), idx.tolist(), strict=True)
            ]
        return sorted(best, reverse=True)[:k]

    @torch.no_grad()
    def grow(self, j: int, new):
        """Put ``new`` synapses (from ``candidates``) into layer ``j``'s free slots, at zero."""
        a = self.active[j]
        new = new[: self.capacity - a]
        for s, (_, i, src, tgt) in enumerate(new, start=a):
            self.layer[j][s], self.src[j][s], self.tgt[j][s] = i, src, tgt
        self.active[j] = a + len(new)
        slots = torch.arange(self.active[j], device=self.value[j].device)
        lay = self.layer[j][: self.active[j]]
        self.groups[j] = {int(i): slots[lay == i] for i in torch.unique(lay)}

    def remove(self):
        for h in self.handles:
            h.remove()


def growing(syn: Synapses, pruner: Pruner, per_event: int):
    """The step callback: listen to each layer's error on event steps, grow, then prune."""
    pending = {}

    def listen(j, g):
        pending[j] = syn.candidates(j, g, per_event)

    def on_step(step, opt):
        syn.listen = listen if pruner._is_event(step + 1) else None  # the next step's backward
        for j, new in pending.items():
            syn.grow(j, new)
        pending.clear()
        pruner(step, opt)

    return on_step


def main():
    """Run both arms on one model and write the results as JSON."""
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument(
        "--arms", nargs="+", default=["gradual", "synapses"], choices=["gradual", "synapses"]
    )
    p.add_argument("--target", type=float, default=0.7, help="weights removed at the end")
    p.add_argument("--synapses", type=float, default=0.002, help="synapse budget, share of weights")
    p.add_argument("--reach", type=int, default=8, help="layers back a synapse may come from")
    p.add_argument(
        "--synapse-scale",
        type=float,
        default=1.0,
        help="value = scale x parameter, so synapses learn scale x faster than other weights",
    )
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
    tic = time.monotonic()
    setup = argparse.Namespace(
        seq=2048, calib=128, ppl_windows=args.ppl_windows, mc=args.mc, batch=4
    )
    model, _, _, evaluate = llm_setup(args.model, setup)
    model.config.use_cache = False
    model.float()
    rec = {"model": args.model, "args": vars(args), "base": evaluate(), "runs": []}
    print("base", rec["base"], flush=True)
    teacher = model.eval().requires_grad_(False)
    train = llm_trainer(args, AutoTokenizer.from_pretrained(args.model))
    for arm in args.arms:
        torch.manual_seed(args.seed)
        student = copy.deepcopy(teacher).requires_grad_(True)
        lins = [lin for layer in student.get_decoder().layers for lin in linears(layer)]
        total = sum(lin.weight.numel() for lin in lins)
        n = len(student.get_decoder().layers)
        capacity = round(args.synapses * total / n) if arm == "synapses" else 0
        xs, kw = layer_inputs(student, evaluate.data["calib"], 4)
        with torch.no_grad():
            prune_model(student, xs, kw, args.start, "refit")
        del xs
        torch.cuda.empty_cache()
        student.gradient_checkpointing_enable()
        # local pruning pays for the synapses (layer 0 has no sources): equal weights at the end
        pargs = argparse.Namespace(
            **{**vars(args), "target": args.target + capacity * (n - 1) / total, "swap": 0}
        )
        pruner = Pruner(lins, pargs, "gradual")
        syn = Synapses(student, capacity, args.reach, args.synapse_scale) if capacity else None
        if syn is not None:
            student.organic_synapses = syn  # registered, so the optimizer trains the values
            on_step = growing(syn, pruner, -(-capacity // (pruner.ramp // args.every)))
        else:
            on_step = pruner
        run = {
            "arm": arm,
            "synapse_capacity": capacity * n,
            "one_shot": score(student, evaluate.data, None, rec["base"]),
        }
        print(arm, "one shot", run, flush=True)
        t0 = time.monotonic()
        trace = train(teacher, student, on_step=on_step)
        student.eval()
        pruner.remove()
        run["recovered"] = score(student, evaluate.data, None, rec["base"])
        run["train_seconds"] = time.monotonic() - t0
        zeros = sum(int((lin.weight == 0).sum()) for lin in lins)
        grown = sum(syn.active) if syn is not None else 0
        run.update(sparsity=zeros / total, synapses=grown, removed=(zeros - grown) / total)
        if syn is not None:
            run["synapses_by_layer"] = syn.active
            run["reach_hist"] = [  # synapses by how many layers back they come from: 1, 2, ...
                sum(int(((j - syn.layer[j][: syn.active[j]]) == d).sum()) for j in range(n))
                for d in range(1, args.reach + 1)
            ]
            syn.remove()
        run["events"], run["kd_trace"] = pruner.log, trace[::50]
        rec["runs"].append(run)
        print(arm, {k: v for k, v in run.items() if k not in ("kd_trace", "events")}, flush=True)
        del (
            student,
            pruner,
            lins,
            syn,
            on_step,
        )  # each holds the student: free it before the next arm
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(rec, indent=1))
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
