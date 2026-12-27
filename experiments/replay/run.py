"""Replay: distil on what the teacher itself says, and revisit what the student gets wrong.

During sleep the hippocampus replays recent experience, compressed in time and weighted toward
what matters (Wilson and McNaughton 1994; reward-weighted replay, Ambrose et al. 2016);
prioritized experience replay is the RL analogue (Schaul et al. 2016). Every arm runs
``experiments/topology/grow.py``'s ``gradual`` recipe (imported unchanged) to 70% removed with
the same loss, steps and batch; only the training text differs:

* ``c4``: C4 rows, as every other experiment (the reference).
* ``replay``: text the dense teacher generates (temperature 1) from 32-token C4 prompts.
* ``mix``: half of each batch from each.
* ``prio``: C4, but half of each batch is redrawn from a buffer of ``--buffer`` C4 rows with
  probability proportional to each row's current student-teacher KL, rescored every
  ``--rescore`` steps.

    python -m experiments.replay.run out.json Qwen/Qwen2.5-0.5B --arms replay mix
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from experiments.topology.grow import Pruner
from scripts.junk.llm_recover import score
from scripts.junk.llm_weights import layer_inputs, linears, prune_model
from scripts.junk.recover import distill
from scripts.junk.sweep import DEV, llm_setup

ARMS = ("c4", "replay", "mix", "prio")


def c4_rows(tok, n, seq, skip=0):
    """``n`` rows of ``seq`` tokens of C4 validation documents joined with EOS (as llm_trainer)."""
    from datasets import load_dataset  # here, so the module imports without the llm extra

    files = [f"en/c4-validation.0000{i}-of-00008.json.gz" for i in (1, 2)]
    docs = load_dataset("allenai/c4", data_files=files, split="train")["text"]
    need, ids, got = (n + skip) * seq, [], 0
    for d in docs:
        ids.append(torch.tensor(tok(d).input_ids + [tok.eos_token_id]))
        got += len(ids[-1])
        if got >= need:
            break
    return torch.cat(ids)[skip * seq : need].view(n, seq)


@torch.no_grad()
def generate(model, prompts, seq, batch):
    """The teacher's own continuations of ``prompts`` to ``seq`` tokens, temperature 1."""
    out = []
    for i in range(0, len(prompts), batch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            g = model.generate(
                prompts[i : i + batch].to(DEV),
                # new-token counts, not max_length: a model's generation config (Qwen2.5 sets
                # max_new_tokens=2048) overrides max_length, and early stops get padded
                max_new_tokens=seq - prompts.shape[1],
                min_new_tokens=seq - prompts.shape[1],
                do_sample=True,
                temperature=1.0,
                top_k=0,
                top_p=1.0,
                use_cache=True,
            )
        if g.shape[1] != seq:
            raise RuntimeError(f"generated {g.shape[1]} tokens per row, wanted {seq}")
        out.append(g.cpu())
        if i % (batch * 20) == 0:
            print("generated", i + batch, "of", len(prompts), flush=True)
    return torch.cat(out)


@torch.no_grad()
def row_kl(teacher, student, rows, batch):
    """Each row's mean per-token forward KL from teacher to student."""
    kl = []
    for i in range(0, len(rows), batch):
        x = rows[i : i + batch].to(DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t, s = teacher(x).logits.float(), student(x).logits.float()
        lt = F.log_softmax(t, -1)
        kl.append((lt.exp() * (lt - F.log_softmax(s, -1))).sum(-1).mean(-1).cpu())
    return torch.cat(kl)


def batches(arm, args, c4, gen, buffer, teacher, student):
    """The training batches of one arm."""
    g = torch.Generator().manual_seed(args.seed)
    order_c4 = torch.randperm(len(c4), generator=g)
    order_gen = torch.randperm(len(gen), generator=g) if gen is not None else None
    half, weights = args.batch // 2, None
    for step in range(args.steps):
        i = step * args.batch
        if arm == "c4":
            yield c4[order_c4[i : i + args.batch]]
        elif arm == "replay":
            yield gen[order_gen[i : i + args.batch]]
        elif arm == "mix":
            j = step * half
            yield torch.cat([c4[order_c4[j : j + half]], gen[order_gen[j : j + half]]])
        else:  # prio
            if step % args.rescore == 0:
                weights = row_kl(teacher, student, buffer, 8).clamp_min(1e-8)
                print("buffer kl", step, round(float(weights.mean()), 4), flush=True)
            pick = torch.multinomial(weights, half, replacement=True, generator=g)
            j = step * (args.batch - half)
            yield torch.cat([c4[order_c4[j : j + args.batch - half]], buffer[pick]])


def main():
    """Run every arm on one model and write the results as JSON."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--buffer", type=int, default=500)
    p.add_argument("--rescore", type=int, default=300)
    p.add_argument("--prompt", type=int, default=32)
    p.add_argument("--gen-batch", type=int, default=64)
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
    model.float()  # train in float32 under bf16 autocast, as grow.py does
    rec = {"model": args.model, "args": vars(args), "base": evaluate(), "runs": []}
    print("base", rec["base"], flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    rows = args.steps * args.batch
    c4 = c4_rows(tok, rows, args.seq)
    gen = buffer = None
    if {"replay", "mix"} & set(args.arms):
        t0 = time.monotonic()
        n = rows if "replay" in args.arms else rows // 2
        prompts = c4_rows(tok, n, args.prompt, skip=rows * args.seq // args.prompt)
        gen = generate(model.eval(), prompts, args.seq, args.gen_batch)
        rec["generate_seconds"] = time.monotonic() - t0
        rec["generated_sample"] = tok.decode(gen[0][: args.prompt + 64])
        print("sample", repr(rec["generated_sample"]), flush=True)
    if "prio" in args.arms:  # rows after the training rows: never seen otherwise
        buffer = c4_rows(tok, args.buffer, args.seq, skip=rows)
    model.config.use_cache = False
    teacher = model.eval().requires_grad_(False)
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
        data = batches(arm, args, c4, gen, buffer, teacher, student)
        trace = distill(teacher, student, data, lambda o: o.logits, args, pruner)
        pruner.remove()
        run = {"arm": arm, "recovered": score(student, evaluate.data, None, rec["base"])}
        run["train_seconds"] = time.monotonic() - t0
        total = sum(lin.weight.numel() for lin in lins)
        run["sparsity"] = sum(int((lin.weight == 0).sum()) for lin in lins) / total
        run["kd_trace"] = trace[::50]
        rec["runs"].append(run)
        print(arm, {k: v for k, v in run.items() if k != "kd_trace"}, flush=True)
        del student, pruner, data, lins  # each holds the student: free it before the next arm
        torch.cuda.empty_cache()
        Path(args.out).write_text(json.dumps(rec, indent=1))
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
