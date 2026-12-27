"""Phase 0: does what a model sees in use change which of its weights it should keep?

Substill chooses and refits weights from activation statistics (each layer's input Gram)
measured on calibration text, C4 by default. Here the same pruning is calibrated on what the
model will be evaluated on, using splits disjoint from the evaluation:

* ``c4``: substill's default (128 windows of 2,048 tokens from C4 validation).
* ``wiki``: WikiText-2's train split (evaluation: its test split).
* ``tasks``: ARC-Easy and HellaSwag train items, each prompt with its correct answer
  (evaluation: ARC-Easy test, HellaSwag validation).
* ``mixed``: a third of each.

It also measures how much the activity itself moves: for every MLP unit, its contribution
``E[h_a^2] ||W_down[:, a]||^2`` on each calibration set, compared across sets by rank.

    python -m experiments.experience.calibrate out.json unsloth/Llama-3.2-1B
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from scripts.junk.llm_dead import quality
from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.sweep import DEV, hs_clean, llm_setup

SETS = ("c4", "wiki", "tasks", "mixed")


def windows(tok, texts, n, seq, seed=0):
    """``n`` windows of ``seq`` tokens from ``texts`` joined with EOS, in shuffled order."""
    g = torch.Generator().manual_seed(seed)
    texts = [texts[i] for i in torch.randperm(len(texts), generator=g).tolist()]
    ids, need = [], n * seq
    for t in texts:
        ids += tok(t).input_ids + [tok.eos_token_id]
        if len(ids) >= need:
            break
    if len(ids) < need:
        raise ValueError(f"only {len(ids)} tokens for {n} windows of {seq}")
    return torch.tensor(ids[:need]).view(n, seq)


def calibration_sets(tok, c4, n, seq):
    """The four calibration sets, each ``n`` windows of ``seq`` tokens."""
    from datasets import load_dataset  # here, so the module imports without the llm extra

    wiki = [
        t
        for t in load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]
        if t.strip()
    ]
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
    hs = load_dataset("Rowan/hellaswag", split="train")
    gold = lambda r: r["choices"]["text"][r["choices"]["label"].index(r["answerKey"])]  # noqa: E731
    tasks = [f"Question: {r['question']}\nAnswer: {gold(r)}" for r in arc] + [
        hs_clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize())
        + " "
        + hs_clean(r["endings"][int(r["label"])])
        for r in hs.select(range(20_000))
    ]
    sets = {"c4": c4[:n], "wiki": windows(tok, wiki, n, seq), "tasks": windows(tok, tasks, n, seq)}
    k = n // 3
    sets["mixed"] = torch.cat([sets["c4"][:k], sets["wiki"][: n - 2 * k], sets["tasks"][:k]])
    return sets


@torch.no_grad()
def unit_contribution(model, calib, batch=4):
    """Per layer, ``E[h_a^2] ||W_down[:, a]||^2`` for every MLP unit ``a`` on ``calib``."""
    layers = model.get_decoder().layers
    acc = [None] * len(layers)

    def hook(j):
        def f(m, a):
            h = a[0].float().reshape(-1, a[0].shape[-1]).square().sum(0)
            acc[j] = h if acc[j] is None else acc[j] + h

        return f

    hs = [la.mlp.down_proj.register_forward_pre_hook(hook(j)) for j, la in enumerate(layers)]
    for i in range(0, len(calib), batch):
        model.get_decoder()(calib[i : i + batch].to(DEV))
    for h in hs:
        h.remove()
    return [
        a * la.mlp.down_proj.weight.float().square().sum(0)
        for a, la in zip(acc, layers, strict=True)
    ]


def rank_agreement(a, b, low=0.2):
    """Spearman correlation of two contributions, and the overlap of their lowest ``low`` share."""
    ra, rb = a.argsort().argsort().float(), b.argsort().argsort().float()
    rho = torch.corrcoef(torch.stack([ra, rb]))[0, 1].item()
    k = int(low * len(a))
    overlap = len(set(a.argsort()[:k].tolist()) & set(b.argsort()[:k].tolist())) / k
    return rho, overlap


def main():
    """Prune one model with each calibration set at each sparsity; write the scores as JSON."""
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--sets", nargs="+", default=list(SETS), choices=SETS)
    p.add_argument("--sparsity", type=float, nargs="+", default=[0.6, 0.7])
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--calib", type=int, default=128)
    p.add_argument("--mc", type=int, default=1000)
    p.add_argument("--ppl-windows", type=int, default=64)
    args = p.parse_args()
    tic = time.monotonic()
    setup = argparse.Namespace(
        seq=args.seq, calib=args.calib, ppl_windows=args.ppl_windows, mc=args.mc, batch=4
    )
    model, _, _, evaluate = llm_setup(args.model, setup)
    # without this, layer_inputs captures a KV cache that every later layer call appends to,
    # and pruning reads attention over stale keys (the first exp0 runs did: void)
    model.config.use_cache = False
    tok = evaluate.data["tok"]
    sets = calibration_sets(tok, evaluate.data["calib"], args.calib, args.seq)
    if model.config.model_type.startswith("gemma"):  # as llm_setup does for its own windows
        for s in sets.values():
            s[:, 0] = tok.bos_token_id
    rec = {"model": args.model, "args": vars(args), "base": evaluate(), "runs": []}
    rec["base"]["quality"] = 1.0
    print("base", rec["base"], flush=True)

    # every fourth window: ``mixed`` starts with its c4 third
    contrib = {k: unit_contribution(model, v[::4]) for k, v in sets.items()}
    rec["activity"] = {
        f"{a}~{b}": [rank_agreement(x, y) for x, y in zip(contrib[a], contrib[b], strict=True)]
        for i, a in enumerate(SETS)
        for b in SETS[i + 1 :]
    }
    for pair, per_layer in rec["activity"].items():
        rho = sum(r for r, _ in per_layer) / len(per_layer)
        low = sum(o for _, o in per_layer) / len(per_layer)
        print(
            f"activity {pair}: rank correlation {rho:.3f}, lowest-20% overlap {low:.3f}", flush=True
        )

    lins = [lin for layer in model.get_decoder().layers for lin in linears(layer)]
    saved = [lin.weight.detach().cpu().clone() for lin in lins]
    for sparsity in args.sparsity:
        for name in args.sets:
            xs, kw = layer_inputs(model, sets[name], 4)
            with torch.no_grad():
                prune_model(model, xs, kw, sparsity, "refit")
            del xs
            torch.cuda.empty_cache()
            run = {"calibration": name, "sparsity": sparsity, **evaluate()}
            run["quality"] = quality(rec["base"], run)
            rec["runs"].append(run)
            print(run, flush=True)
            with torch.no_grad():
                for lin, w in zip(lins, saved, strict=True):
                    lin.weight.copy_(w)
            Path(args.out).write_text(json.dumps(rec, indent=1))
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
