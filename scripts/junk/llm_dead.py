"""Where is the dead weight in a language model? Three places the MLP survey did not look.

Nothing is trained. Every measurement uses the same models, calibration (C4) and held-out
evaluation (WikiText-2 perplexity, ARC-Easy, HellaSwag) as scripts/junk/sweep.py.

* ``vocab``: embedding rows (and untied output rows) of tokens that never occur in a large
  sample of English C4 documents that neither calibration nor evaluation uses. The trimmed model
  scores only the kept tokens, so its softmax renormalizes over them; held-out tokens outside the
  kept set are counted and reported.
* ``heads``: attention query heads ranked by the output energy they write through ``o_proj``,
  the weakest deleted in every layer (the same number from every KV group, so grouped-query
  attention stays valid), ``o_proj`` refitted by ridge least squares. With one query head per
  KV group (plain multi-head attention) whole heads go, keys and values included. Controls: the
  energy ranking without refit, and random heads without refit.
* ``layers``: whole decoder layers ranked by how little they change their input (1 - cosine
  similarity of the residual stream before and after, as ShortGPT's block influence), the
  lowest dropped. Control: the same number of random layers.
* ``stack``: the largest cut on each axis whose quality stays within 1% of the original,
  applied together.

    python -m scripts.junk.llm_dead out.json unsloth/Llama-3.2-1B
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from scripts.junk.sweep import DEV, count, grams, llm_setup, unit_scores
from substill.compression.mlp_width import refit_writer

HEAD_KEEP = (0.75, 0.5, 0.25)
LAYER_DROP = (0.0625, 0.125, 0.1875, 0.25, 0.375)


def quality(base, run):
    """Mean ARC-Easy and HellaSwag accuracy above chance, relative to the original's."""
    above = lambda x: (x["arc_easy"] + x["hellaswag"]) / 2 - 0.25  # noqa: E731
    return above(run) / above(base) if above(base) > 0 else float("nan")


# -- vocabulary ------------------------------------------------------------------------------
def token_counts(tok, docs):
    from datasets import load_dataset

    shards = min(7, math.ceil(docs / 40_000))  # about 45k documents a shard; shard 0 calibrates
    files = [f"en/c4-validation.0000{i}-of-00008.json.gz" for i in range(1, shards + 1)]
    c4 = load_dataset("allenai/c4", data_files=files, split="train").select(range(docs))
    counts = torch.zeros(len(tok), dtype=torch.long)
    n = 0
    for i in range(0, docs, 1000):
        ids = tok(c4[i : i + 1000]["text"], add_special_tokens=False).input_ids
        flat = torch.tensor([t for doc in ids for t in doc], dtype=torch.long)
        counts += torch.bincount(flat, minlength=len(counts))
        n += len(flat)
    return counts, n


class LogitMask:
    """Scores only the kept tokens: dropped logits become -inf, as if their rows were gone."""

    def __init__(self, model, keep):
        self.drop = ~keep.to(DEV)
        self.handle = model.get_output_embeddings().register_forward_hook(self.hook)

    def hook(self, module, args, out):
        return out.masked_fill(self.drop[: out.shape[-1]], float("-inf"))

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def masked_perplexity(model, windows, keep):
    """Perplexity over held-out positions whose target is kept: trimmed and original logits."""
    nll = {"trimmed": 0.0, "original": 0.0}
    n = 0
    for x in windows:
        x = x[None].to(DEV)
        logits = model(x).logits[0, :-1].float()
        tgt = x[0, 1:]
        ok = keep.to(DEV)[tgt]
        nll["original"] += F.cross_entropy(logits[ok], tgt[ok], reduction="sum").item()
        trimmed = logits.masked_fill(~keep.to(DEV), float("-inf"))
        nll["trimmed"] += F.cross_entropy(trimmed[ok], tgt[ok], reduction="sum").item()
        n += int(ok.sum())
    return {k: math.exp(v / n) for k, v in nll.items()}


def embedding_rows(model):
    tied = model.get_output_embeddings().weight is model.get_input_embeddings().weight
    return model.get_input_embeddings().weight.shape[1] * (1 if tied else 2), tied


def vocab_study(model, evaluate, base, args):
    tok, windows, tasks = (evaluate.data[k] for k in ("tok", "windows", "tasks"))
    counts, n_tokens = token_counts(tok, args.vocab_docs)
    rows = model.get_input_embeddings().weight.shape[0]
    counts = F.pad(counts, (0, max(0, rows - len(counts))))[:rows]
    keep = counts > 0
    # Gemma 3 lists special tokens (image tokens) past its embedding rows; they have none.
    keep[torch.tensor([i for i in tok.all_special_ids if i < len(keep)], dtype=torch.long)] = True
    per_row, tied = embedding_rows(model)

    held = [windows.reshape(-1)]
    for ctx, endings, _ in sum(tasks.values(), []):
        held.append(torch.tensor(tok(ctx).input_ids))
        held += [torch.tensor(tok(e, add_special_tokens=False).input_ids) for e in endings]
    held = torch.cat(held)
    mask = LogitMask(model, keep)
    out = evaluate()
    mask.remove()  # masked_perplexity masks the trimmed logits itself
    out["ppl_kept_targets"] = masked_perplexity(model, windows, keep)
    dropped = int((~keep).sum())
    return {
        "count_documents": args.vocab_docs,
        "count_tokens": n_tokens,
        "vocab_rows": rows,
        "tied": tied,
        "kept_tokens": int(keep.sum()),
        "seen_at_least_10": int((counts >= 10).sum()),
        "dropped_tokens": dropped,
        "removed_parameters": dropped * per_row,
        "removed_fraction": dropped * per_row / count(model),
        "held_out_tokens": len(held),
        "held_out_outside_kept": int((~keep[held.clamp(max=rows - 1)]).sum()),
        "quality": quality(base, out),
        **out,
    }, keep


# -- attention heads -------------------------------------------------------------------------
class HeadSite:
    """One attention layer: ``o_proj`` reads ``n_heads`` blocks of ``head_dim`` columns."""

    def __init__(self, name, attn, cfg):
        self.name, self.owner, self.writer = name, attn, attn.o_proj
        self.patch = attn.head_dim
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads

    def flat_weight(self):
        return self.writer.weight

    def rows(self, x):
        return x


def attention_sites(model):
    cfg = model.config
    return [
        HeadSite(n, m, cfg)
        for n, m in model.named_modules()
        if all(isinstance(getattr(m, p, None), nn.Linear) for p in ("q_proj", "o_proj"))
    ]


def sliced(lin, rows=None, weight=None):
    w = lin.weight[rows] if weight is None else weight
    new = nn.Linear(
        w.shape[1], w.shape[0], bias=lin.bias is not None, device=w.device, dtype=w.dtype
    )
    new.weight.copy_(w)
    if lin.bias is not None:
        new.bias.copy_(lin.bias[rows] if weight is None else lin.bias)
    return new


@torch.no_grad()
def cut_heads(sites, grams_, scores, keep, refit=True, seed=None):
    """Keep ``keep`` of each layer's query heads; returns the heads kept per layer."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    kept = []
    for s, gram, sc in zip(sites, grams_, scores, strict=True):
        a, d = s.owner, s.patch
        per = s.n_heads // s.n_kv  # query heads per KV group
        if per > 1:  # drop query heads, the same number from every group
            r = max(1, round(keep * per))
            groups = sc.reshape(s.n_kv, per) if g is None else torch.rand(s.n_kv, per, generator=g)
            top = groups.topk(r, dim=1).indices.sort(dim=1).values
            heads = (top + torch.arange(s.n_kv)[:, None] * per).reshape(-1)
            kv = torch.arange(s.n_kv)
        else:  # plain multi-head attention: drop whole heads, keys and values too
            r = max(1, round(keep * s.n_heads))
            heads = (
                (sc if g is None else torch.rand(s.n_heads, generator=g))
                .topk(r)
                .indices.sort()
                .values
            )
            kv = heads
        cols = (heads[:, None] * d + torch.arange(d)).reshape(-1).to(DEV)
        w = a.o_proj.weight
        new = refit_writer(gram.to(DEV), w, cols) if refit else w[:, cols]
        a.q_proj = sliced(a.q_proj, cols)
        a.o_proj = sliced(a.o_proj, weight=new)
        if per == 1:
            kv_cols = (kv[:, None] * d + torch.arange(d)).reshape(-1).to(DEV)
            a.k_proj, a.v_proj = sliced(a.k_proj, kv_cols), sliced(a.v_proj, kv_cols)
        a.num_key_value_groups = len(heads) // len(kv)
        kept.append(len(heads))
    return kept


def snapshot_heads(sites):
    names = ("q_proj", "k_proj", "v_proj", "o_proj")
    return [
        ({n: copy.deepcopy(getattr(s.owner, n)).cpu() for n in names}, s.owner.num_key_value_groups)
        for s in sites
    ]


def restore_heads(sites, saved):
    for s, (mods, groups) in zip(sites, saved, strict=True):
        for n, m in mods.items():
            setattr(s.owner, n, copy.deepcopy(m).to(DEV))
        s.owner.num_key_value_groups = groups


def head_study(model, evaluate, base, run_calibration):
    sites = attention_sites(model)
    if type(model).__name__.startswith(("Olmo2", "Olmoe")):  # q_norm spans all heads together
        return {"skipped": "OLMo normalizes queries across heads; slicing heads changes it"}, None
    if not sites:  # e.g. Phi-3/4, which fuse q, k and v into one qkv_proj
        return {"skipped": "no separate q_proj/o_proj to slice heads from"}, None
    grams_ = grams(sites, run_calibration)
    scores = [unit_scores(s, gr) for s, gr in zip(sites, grams_, strict=True)]
    saved, total, runs = snapshot_heads(sites), count(model), []
    plan = [(k, True, None) for k in HEAD_KEEP] + [(0.5, False, None), (0.5, False, 0)]
    for keep, refit, seed in plan:
        kept = cut_heads(sites, grams_, scores, keep, refit, seed)
        out = evaluate()
        runs.append(
            {
                "keep": keep,
                "refit": refit,
                "selection": "energy" if seed is None else "random",
                "heads_kept": kept,
                "removed_fraction": 1 - count(model) / total,
                "quality": quality(base, out),
                **out,
            }
        )
        print("heads", {k: v for k, v in runs[-1].items() if k != "heads_kept"}, flush=True)
        restore_heads(sites, saved)
    weak = [float(sc.sort().values[: len(sc) // 2].sum() / sc.sum()) for sc in scores]
    return {"weakest_half_energy": weak, "runs": runs}, (sites, grams_, scores)


# -- layers ----------------------------------------------------------------------------------
@torch.no_grad()
def block_influence(model, calib, batch):
    layers = model.get_decoder().layers
    sim = torch.zeros(len(layers))
    hooks = []
    for i, layer in enumerate(layers):

        def hook(m, args, kwargs, out, i=i):
            x = args[0] if args else kwargs["hidden_states"]
            y = out[0] if isinstance(out, tuple) else out
            sim[i] += F.cosine_similarity(x.float(), y.float(), dim=-1).mean().item()

        hooks.append(layer.register_forward_hook(hook, with_kwargs=True))
    body = model.get_decoder()
    for i in range(0, len(calib), batch):
        body(calib[i : i + batch].to(DEV))
    for h in hooks:
        h.remove()
    return 1 - sim / math.ceil(len(calib) / batch)


def keep_layers(model, kept):
    dec, cfg = model.get_decoder(), model.config
    full = (list(dec.layers), cfg.num_hidden_layers, getattr(cfg, "layer_types", None))
    dec.layers = nn.ModuleList(full[0][i] for i in kept)
    cfg.num_hidden_layers = len(kept)
    if full[2] is not None:
        cfg.layer_types = [full[2][i] for i in kept]
    return full


def restore_layers(model, full):
    dec, cfg = model.get_decoder(), model.config
    dec.layers, cfg.num_hidden_layers = nn.ModuleList(full[0]), full[1]
    if full[2] is not None:
        cfg.layer_types = full[2]


def layer_study(model, evaluate, base, args):
    calib = evaluate.data["calib"][: args.layer_calib]
    bi = block_influence(model, calib, args.batch)
    n, total, runs = len(bi), count(model), []
    g = torch.Generator().manual_seed(0)
    done = set()
    for frac in LAYER_DROP:
        k = max(1, round(frac * n))
        if k in done:  # small models: two fractions can round to the same count
            continue
        done.add(k)
        for sel in ("influence", "random"):
            if sel == "random" and frac not in (0.125, 0.25):
                continue
            order = bi.argsort() if sel == "influence" else torch.randperm(n, generator=g)
            gone = set(order[:k].tolist())
            full = keep_layers(model, [i for i in range(n) if i not in gone])
            out = evaluate()
            runs.append(
                {
                    "dropped": sorted(gone),
                    "selection": sel,
                    "drop_fraction": k / n,
                    "removed_fraction": 1 - count(model) / total,
                    "quality": quality(base, out),
                    **out,
                }
            )
            print("layers", runs[-1], flush=True)
            restore_layers(model, full)
    return {"block_influence": bi.tolist(), "runs": runs}


# -- driver ----------------------------------------------------------------------------------
def free(runs, key="removed_fraction"):
    ok = [
        r
        for r in runs
        if r.get("selection", "energy") in ("energy", "influence")
        and r.get("refit", True)
        and r["quality"] >= 0.99
    ]
    return max(ok, key=lambda r: r[key], default=None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--calib", type=int, default=128)
    p.add_argument("--layer-calib", type=int, default=32)
    p.add_argument("--ppl-windows", type=int, default=64)
    p.add_argument("--mc", type=int, default=1000)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--vocab-docs", type=int, default=100_000)
    args = p.parse_args()
    torch.manual_seed(0)
    tic = time.monotonic()
    model, _, run_calibration, evaluate = llm_setup(args.model, args)
    model.config.use_cache = False
    total = count(model)
    base = evaluate()
    print(args.model, f"{total / 1e6:.0f}M", base, flush=True)
    rec = {"model": args.model, "args": vars(args), "parameters": total, "base": base}

    rec["vocab"], keep = vocab_study(model, evaluate, base, args)
    print("vocab", rec["vocab"], flush=True)
    rec["heads"], head_state = head_study(model, evaluate, base, run_calibration)
    rec["layers"] = layer_study(model, evaluate, base, args)

    # stack the largest within-1% cut of each axis
    h = free(rec["heads"].get("runs", []))
    lay = free(rec["layers"]["runs"])
    use_vocab = rec["vocab"]["quality"] >= 0.99
    rec["stack"] = {"vocab": use_vocab, "heads_keep": h and h["keep"]}
    rec["stack"]["layers_dropped"] = lay and lay["dropped"]
    if h:
        cut_heads(*head_state, h["keep"])
    if lay:
        keep_layers(
            model,
            [i for i in range(len(rec["layers"]["block_influence"])) if i not in lay["dropped"]],
        )
    removed = total - count(model) + (rec["vocab"]["removed_parameters"] if use_vocab else 0)
    mask = LogitMask(model, keep) if use_vocab else None
    out = evaluate()
    if mask:
        mask.remove()
        out["ppl_kept_targets"] = masked_perplexity(model, evaluate.data["windows"], keep)[
            "trimmed"
        ]
    rec["stack"].update(removed_fraction=removed / total, quality=quality(base, out), **out)
    print("stack", rec["stack"], flush=True)

    rec["seconds"] = time.monotonic() - tic
    rec["device"] = torch.cuda.get_device_name() if DEV.type == "cuda" else "cpu"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
