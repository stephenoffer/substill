"""How many of an LLM's individual weights are junk? Zero them by signal, refit, measure.

Every linear layer inside the decoder (attention q/k/v/o, MLP gate/up/down) loses a fraction of
its weights, chosen by substill.compression.weight_prune from calibration statistics. Layers
are pruned in order, each from the inputs the already-pruned layers before it produce, so the
Gram matrices describe the model as it will run. Embeddings, norms and the output head are left
alone, and every percentage is a share of all the model's parameters. Nothing is trained.

Runs: the energy-guided choice with refit at a sweep of sparsities, then controls at 50% (the
energy choice without refit, magnitude, random) and 2:4 semi-structured sparsity (refit and
magnitude). Data and evaluation are scripts/junk/sweep.py's.

    python -m scripts.junk.llm_weights out.json unsloth/Llama-3.2-1B
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from pathlib import Path

import torch
from torch import nn

from scripts.junk.llm_dead import quality
from scripts.junk.sweep import DEV, count, llm_setup
from substill.compression.mlp_width import GramRecorder
from substill.compression.weight_prune import prune_weights

SPARSITY = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)


class _Stop(Exception):
    pass


@torch.no_grad()
def layer_inputs(model, calib, batch):
    """The first decoder layer's inputs per batch, and the keyword arguments it is called with."""
    layers, xs, kw = model.get_decoder().layers, [], {}

    def grab(m, args, kwargs):
        xs.append(args[0] if args else kwargs["hidden_states"])
        kw.update({k: v for k, v in kwargs.items() if k != "hidden_states"})
        raise _Stop

    h = layers[0].register_forward_pre_hook(grab, with_kwargs=True)
    for i in range(0, len(calib), batch):
        with contextlib.suppress(_Stop):
            model.get_decoder()(calib[i : i + batch].to(DEV))
    h.remove()
    return xs, kw


def linears(layer):
    """Every weight matrix to prune; one-output gates (Qwen-MoE's shared_expert_gate) are not."""
    return [m for m in layer.modules() if isinstance(m, nn.Linear) and m.out_features > 1]


class LinearExperts(nn.Module):
    """A fused MoE experts module (OLMoE, Qwen-MoE, Mixtral store every expert in two 3-D
    tensors) rebuilt from per-expert ``nn.Linear`` layers with the same forward, so each expert
    is recorded, scored and pruned like any other linear layer. Its Gram matrices count only the
    tokens routed to it."""

    def __init__(self, fused):
        super().__init__()
        self.num_experts, self.act_fn = fused.num_experts, fused.act_fn

        def lin(w):
            out = nn.Linear(w.shape[1], w.shape[0], bias=False, device=w.device, dtype=w.dtype)
            out.weight.data.copy_(w)
            return out

        self.gate_up = nn.ModuleList(lin(w) for w in fused.gate_up_proj.data)
        self.down = nn.ModuleList(lin(w) for w in fused.down_proj.data)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for e in range(self.num_experts):
            tok, pos = torch.where(top_k_index == e)
            if not len(tok):
                continue
            gate, up = self.gate_up[e](hidden_states[tok]).chunk(2, dim=-1)
            y = self.down[e](self.act_fn(gate) * up) * top_k_weights[tok, pos, None]
            out.index_add_(0, tok, y.to(out.dtype))
        return out


@torch.no_grad()
def unfuse_experts(model):
    """Swap every fused experts module for a :class:`LinearExperts`; returns how many.

    One at a time, holding only names, so each fused copy is freed before the next is rebuilt.
    """
    names = [
        name
        for name, m in model.named_modules()
        if isinstance(getattr(m, "gate_up_proj", None), nn.Parameter) and m.gate_up_proj.dim() == 3
    ]
    for name in names:
        parent, attr = name.rsplit(".", 1)
        owner = model.get_submodule(parent)
        setattr(owner, attr, LinearExperts(getattr(owner, attr)))
        torch.cuda.empty_cache()
    return len(names)


@torch.no_grad()
def prune_model(model, xs, kw, sparsity, how, n=0, m=0):
    """Prune every decoder linear layer by layer; returns the number of weights zeroed.

    ``kw`` is the layer's keyword arguments: one dict shared by every batch in ``xs``, or a list
    with one dict per batch when the batches differ in length (OpenVLA's frames do).
    """
    kws = kw if isinstance(kw, list) else [kw] * len(xs)
    zeroed = 0
    for layer in model.get_decoder().layers:
        lins = linears(layer)
        grams = [None] * len(lins)
        if how in ("refit", "energy"):
            with GramRecorder(lins) as rec:
                for x, k in zip(xs, kws, strict=True):
                    layer(x, **k)
            grams = rec.gram
        for lin, g in zip(lins, grams, strict=True):
            # An expert no calibration token was routed to has no Gram; fall back to magnitude.
            how_l = "magnitude" if g is None and how in ("refit", "energy") else how
            new = prune_weights(lin.weight, g, sparsity, n=n, m=m, how=how_l)
            zeroed += int((new == 0).sum()) - int((lin.weight == 0).sum())
            lin.weight.copy_(new)
        del grams
        for i, (x, k) in enumerate(zip(xs, kws, strict=True)):  # the next layer sees it pruned
            out = layer(x, **k)
            xs[i] = out[0] if isinstance(out, tuple) else out
    return zeroed


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--calib", type=int, default=128)
    p.add_argument("--ppl-windows", type=int, default=64)
    p.add_argument("--mc", type=int, default=1000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--sparsity", type=float, nargs="+", default=list(SPARSITY))
    args = p.parse_args()
    torch.manual_seed(0)
    tic = time.monotonic()
    model, _, _, evaluate = llm_setup(args.model, args)
    model.config.use_cache = False
    experts = unfuse_experts(model)
    calib, total = evaluate.data["calib"], count(model)
    saved = {
        n: mod.weight.detach().cpu().clone()
        for n, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and ".layers." in n
    }
    rec = {"model": args.model, "args": vars(args), "parameters": total, "base": evaluate()}
    rec["experts_modules"] = experts
    rec["prunable"] = sum(w.numel() for w in saved.values())
    print(args.model, rec["base"], flush=True)
    plan = [("refit", s, 0, 0) for s in args.sparsity]
    plan += [(h, 0.5, 0, 0) for h in ("energy", "magnitude", "random")]
    plan += [("refit", 0.5, 2, 4), ("magnitude", 0.5, 2, 4)]
    rec["runs"] = []
    for how, sparsity, n, m in plan:
        t0 = time.monotonic()
        xs, kw = layer_inputs(model, calib, args.batch)
        zeroed = prune_model(model, xs, kw, sparsity, how, n, m)
        del xs
        torch.cuda.empty_cache()
        out = evaluate()
        run = {
            "how": how,
            "sparsity": sparsity,
            "pattern": f"{n}:{m}" if m else "unstructured",
            "zeroed": zeroed,
            "removed_fraction": zeroed / total,
            "quality": quality(rec["base"], out),
            **out,
            "seconds": time.monotonic() - t0,
        }
        rec["runs"].append(run)
        print(run, flush=True)
        named = dict(model.named_modules())
        with torch.no_grad():
            for name, w in saved.items():
                named[name].weight.copy_(w.to(DEV))
    rec["after_restore"] = evaluate()
    rec["seconds"] = time.monotonic() - tic
    rec["device"] = torch.cuda.get_device_name() if DEV.type == "cuda" else "cpu"
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
