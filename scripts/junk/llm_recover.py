"""Which cut recovers best? Remove the same share of an LLM in different places, distill each.

Every arm removes about ``--target`` of the model's parameters, then trains every weight to copy
the original with the same forward-KL distillation as scripts/junk/recover.py (same data, steps,
batch and learning rate), and is scored on the same held-out data as scripts/junk/sweep.py.

Arms (the cuts are scripts/junk/llm_dead.py's and sweep.py's, all ranked on calibration data):

* ``mlp``: MLP width alone (energy ranking + refit), recover.py's recipe.
* ``mlp_paired``: the same units, with each writer refitted block by block on the narrowed
  network's own activations (``substill.shrink_mlps(refit="paired")``, experiments/paired).
* ``layers``: whole decoder layers, lowest block influence first.
* ``heads_mlp``: half of every layer's query heads (+ o_proj refit), MLP width for the rest.
* ``vocab_mlp``: tokens never seen in 100k English C4 documents, MLP width for the rest.
* ``vocab_heads_mlp``: both of the above, MLP width for the rest.
* ``sparse``: individual weights of every decoder linear layer, chosen by signal and refitted
  (substill.compression.weight_prune, via scripts/junk/llm_weights.py); zeroed weights are held
  at zero through training by masking their gradients (AdamW without weight decay leaves them
  there).
* ``sparse24``: the same at 2:4, half of every decoder linear layer, whatever ``--target`` says.

A trimmed vocabulary is applied exactly: dropped tokens are never predicted (their logits are
masked for student and teacher alike, so distillation matches the teacher renormalized over the
kept tokens) and never read (a dropped input token is replaced by EOS before the embedding).

    python -m scripts.junk.llm_recover out.json unsloth/Llama-3.2-1B --arms mlp layers
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from scripts.junk.llm_dead import (
    LogitMask,
    attention_sites,
    block_influence,
    cut_heads,
    keep_layers,
    masked_perplexity,
    quality,
    token_counts,
)
from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.recover import llm_trainer
from scripts.junk.sweep import (
    DEV,
    ROUND,
    apply,
    choice_accuracy,
    count,
    grams,
    llm_setup,
    perplexity,
    transformer_sites,
    unit_scores,
)
from substill import shrink_mlps

ARMS = (
    "mlp",
    "mlp_paired",
    "layers",
    "heads_mlp",
    "vocab_mlp",
    "vocab_heads_mlp",
    "sparse",
    "sparse24",
)


def input_fallback(model, keep, fallback):
    """Read a dropped token as ``fallback``, as a model without its embedding row must."""
    table = torch.where(keep, torch.arange(len(keep)), torch.tensor(fallback)).to(DEV)
    return model.get_input_embeddings().register_forward_pre_hook(lambda m, a: (table[a[0]],))


def score(model, data, keep, base):
    """Held-out quality of ``model``; with ``keep``, only the kept tokens are ever predicted."""
    out = {}
    if keep is None:
        out["wikitext2_ppl"] = perplexity(model, data["windows"])
    else:  # positions whose target was dropped cannot be scored; masked_perplexity skips them
        out["wikitext2_ppl"] = masked_perplexity(model, data["windows"], keep)["trimmed"]
    mask = LogitMask(model, keep) if keep is not None else None
    for task, items in data["tasks"].items():
        out[task] = choice_accuracy(model, data["tok"], items)
    if mask:
        mask.remove()
    out["quality"] = quality(base, out)
    return out


def mlp_keep_for(model, sites, removed_so_far, target, total):
    """The uniform MLP keep fraction that brings the removed share to ``target``."""
    mlp = sum(p.numel() for s in sites for p in s.owner.parameters())
    width = sites[0].width
    need = max(0.0, target * total - removed_so_far)
    keep = 1 - need / mlp
    return round(keep * width / ROUND) * ROUND / width


def build(arm, teacher, state, args, total):
    """A fresh student for ``arm``; returns it, the removed parameter count and its hooks."""
    m = copy.deepcopy(teacher).requires_grad_(True)
    removed_vocab, hooks = 0, []
    if arm.startswith("sparse"):
        decoder = [lin for layer in m.get_decoder().layers for lin in linears(layer)]
        prunable = sum(lin.weight.numel() for lin in decoder)
        xs, kw = layer_inputs(m, state["calib"], 4)
        if arm == "sparse24":
            zeroed, info = prune_model(m, xs, kw, 0.5, "refit", 2, 4), {"pattern": "2:4"}
        else:
            sparsity = min(0.9, args.target * total / prunable)
            zeroed = prune_model(m, xs, kw, sparsity, "refit")
            info = {"pattern": "unstructured", "sparsity": sparsity}
        del xs
        torch.cuda.empty_cache()
        for lin in decoder:  # zeroed weights stay zero: their gradient is masked
            gone = lin.weight == 0  # bool: a float mask would cost a full copy of the weights
            hooks.append(lin.weight.register_hook(lambda g, z=gone: g.masked_fill(z, 0)))
        # a dense-shaped student needs more memory than the narrowed ones; recomputing
        # activations in the backward pass changes no number, only where memory goes
        m.gradient_checkpointing_enable()
        return m, zeroed, hooks, info
    if arm == "layers":
        per_layer = sum(p.numel() for p in m.get_decoder().layers[0].parameters())
        k = round(args.target * total / per_layer)
        gone = set(state["influence"].argsort()[:k].tolist())
        keep_layers(m, [i for i in range(len(state["influence"])) if i not in gone])
        return m, total - count(m), hooks, {"layers_dropped": sorted(gone)}
    if arm == "mlp_paired":  # the units of "mlp", the writers refitted block by block
        sites = transformer_sites(m)
        k = mlp_keep_for(m, sites, 0, args.target, total)
        calib = [{"input_ids": b} for b in state["calib"].split(4)]  # the Grams' batches

        def decoder(model, batch):  # the Grams come from the decoder alone, as sweep.py's
            return model.get_decoder()(**batch, use_cache=False)

        shrink_mlps(m, calib, k, select="energy", refit="paired", forward=decoder)
        return m, total - count(m), hooks, {"mlp_keep": k, "refit": "paired"}
    info = {}
    if "heads" in arm:
        sites = attention_sites(m)
        cut_heads(sites, state["head_grams"], state["head_scores"], 0.5)
        info["heads_keep"] = 0.5
    if "vocab" in arm:
        removed_vocab = state["vocab_removed"]
        hooks.append(input_fallback(m, state["keep"], state["eos"]))
        info["vocab_dropped"] = int((~state["keep"]).sum())
    sites = transformer_sites(m)
    k = mlp_keep_for(m, sites, total - count(m) + removed_vocab, args.target, total)
    apply(sites, state["mlp_grams"], state["mlp_scores"], k, "uniform", True, None)
    info["mlp_keep"] = k
    return m, total - count(m) + removed_vocab, hooks, info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--target", type=float, default=0.33)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq", type=int, default=1024)
    p.add_argument("--accum", type=int, default=1, help="micro-batches per step (memory only)")
    p.add_argument("--vocab-docs", type=int, default=100_000)
    p.add_argument("--mc", type=int, default=1000)
    p.add_argument("--ppl-windows", type=int, default=64)
    p.add_argument("--eval-seq", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0, help="training data order and init RNG")
    args = p.parse_args()
    if args.batch % args.accum:
        p.error("--batch must be a multiple of --accum")
    tic = time.monotonic()
    setup = argparse.Namespace(
        seq=args.eval_seq, calib=128, ppl_windows=args.ppl_windows, mc=args.mc, batch=4
    )
    model, sites, run_calibration, evaluate = llm_setup(args.model, setup)
    model.config.use_cache = False
    model.float()  # train in float32 under bf16 autocast, as recover.py does
    tok = AutoTokenizer.from_pretrained(args.model)
    total = count(model)
    rec = {"model": args.model, "args": vars(args), "parameters": total, "base": evaluate()}
    print("base", rec["base"], flush=True)

    state = {}
    state["mlp_grams"] = grams(sites, run_calibration)
    state["mlp_scores"] = [
        unit_scores(s, g) for s, g in zip(sites, state["mlp_grams"], strict=True)
    ]
    heads = attention_sites(model)
    state["head_grams"] = grams(heads, run_calibration)
    state["head_scores"] = [
        unit_scores(s, g) for s, g in zip(heads, state["head_grams"], strict=True)
    ]
    # The float64 Grams stay on the CPU through training: Qwen2.5-1.5B's MLP Grams alone are
    # 18 GB, which with a dense student and its optimizer does not fit a 48 GB GPU. The refit
    # reads a Gram wherever it is, so results do not change.
    for key in ("mlp_grams", "head_grams"):
        state[key] = [g.cpu() for g in state[key]]
    torch.cuda.empty_cache()
    state["calib"] = evaluate.data["calib"]
    state["influence"] = block_influence(model, evaluate.data["calib"][:32], 4)
    rows = model.get_input_embeddings().weight.shape[0]
    counts, _ = token_counts(tok, args.vocab_docs)
    keep = torch.zeros(rows, dtype=torch.bool)
    keep[: len(counts)] = counts[:rows] > 0
    # Gemma 3 lists special tokens (image tokens) past its embedding rows; they have none.
    keep[torch.tensor([i for i in tok.all_special_ids if i < len(keep)], dtype=torch.long)] = True
    state.update(keep=keep, eos=tok.eos_token_id)
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    state["vocab_removed"] = int((~keep).sum()) * model.config.hidden_size * (1 if tied else 2)

    teacher = model.eval().requires_grad_(False)
    train = llm_trainer(args, tok)
    drop = (~keep).to(DEV)
    rec["runs"] = []
    for arm in args.arms:
        torch.manual_seed(args.seed)
        student, removed, hooks, info = build(arm, teacher, state, args, total)
        vocab = "vocab" in arm

        run = {"arm": arm, **info, "removed_fraction": removed / total}
        run["one_shot"] = score(student, evaluate.data, keep if vocab else None, rec["base"])
        print(arm, "one shot", run, flush=True)
        t0 = time.monotonic()
        logits = (lambda o: o.logits.masked_fill(drop, -1e4)) if vocab else (lambda o: o.logits)
        trace = train(teacher, student, logits)
        student.eval()
        run["recovered"] = score(student, evaluate.data, keep if vocab else None, rec["base"])
        run["train_seconds"] = time.monotonic() - t0
        if arm.startswith("sparse"):  # the mask held: zeroed weights are still zero
            layers = student.get_decoder().layers
            run["zero_after"] = sum(
                int((lin.weight == 0).sum()) for la in layers for lin in linears(la)
            )
            run["zero_before"] = removed
        run["kd_trace"] = trace[::50]
        rec["runs"].append(run)
        print(arm, {k: v for k, v in run.items() if k != "kd_trace"}, flush=True)
        for h in hooks:
            h.remove()
        del student
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(rec, indent=1))
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
