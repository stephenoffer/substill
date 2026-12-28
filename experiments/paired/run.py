"""Does fitting each MLP writer on the narrowed network's own inputs beat the energy refit?

Every arm keeps the same units, the energy ranking on the original model's Gram, in blocks of
32; only the writer's fit changes. Nothing is trained. Data, models and scoring are the junk
survey's (``scripts/junk/sweep.py``): 128 C4 windows of 2,048 tokens to calibrate, WikiText-2
perplexity on 64 windows of 2,048 tokens, ARC-Easy and HellaSwag (1,000 items each). Each arm
also reports perplexity on 16 more C4 windows from documents calibration did not use, to choose
each method's ridge without looking at WikiText-2.

Arms (``target:ridge``):

* ``energy:r``  the current path: ``refit_writer`` on the original model's Gram, every layer
  independently.
* ``local:r``   block by block on the narrowed prefix, toward the original MLP's write on that
  prefix (beta 0, alpha 0): sequential recalibration.
* ``partial:r`` the same, toward 0.75 of that write plus 0.25 of the original's write on the
  original prefix, plus 0.125 of the residual stream's drift (beta 0.25, alpha 0.125).

    python -m experiments.paired.run out.json Qwen/Qwen2.5-0.5B
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.exchange.run import quality
from experiments.paired.paired import narrow_decoder
from scripts.junk.sweep import DEV, ROUND, count, grams, llm_setup, perplexity, restore, snapshot
from substill import energy_units, narrow_mlp, refit_writer

KEEP = (0.75, 0.5)
ARMS = tuple(f"{t}:{r}" for t in ("energy", "local", "partial") for r in (0.01, 0.1))
TARGETS = {"local": (0.0, 0.0), "partial": (0.25, 0.125)}  # (beta, alpha)


def main():
    """Run every arm at every keep fraction and write the results."""
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("model")
    p.add_argument("--keep", type=float, nargs="+", default=list(KEEP))
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--calib", type=int, default=128)
    p.add_argument("--val", type=int, default=16, help="held-out C4 windows")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--ppl-windows", type=int, default=64)
    p.add_argument("--mc", type=int, default=1000)
    args = p.parse_args()
    torch.manual_seed(0)
    tic = time.monotonic()
    # llm_setup takes windows from C4 documents in a fixed random order, so asking for
    # calib + val windows gives the usual calibration windows first, then unseen documents.
    setup = argparse.Namespace(
        seq=args.seq, calib=args.calib + args.val, ppl_windows=args.ppl_windows, mc=args.mc,
        batch=args.batch, data=None,
    )  # fmt: skip
    model, sites, _, survey = llm_setup(args.model, setup)
    decoder = model.get_decoder()
    if [s.owner for s in sites] != [b.mlp for b in decoder.layers]:
        raise ValueError("expected one MLP per decoder block, in order")
    calib, val = survey.data["calib"].split([args.calib, args.val])
    batches = [b.to(DEV) for b in calib.split(args.batch)]

    def calibrate():
        with torch.no_grad():
            for b in batches:
                decoder(b, use_cache=False)

    def evaluate():
        return {"c4_val_ppl": perplexity(model, val), **survey()}

    gram_list = grams(sites, calibrate)
    with torch.no_grad():
        dense = decoder(batches[0], use_cache=False).last_hidden_state
    record = {
        "model": args.model,
        "args": vars(args),
        "parameters": count(model),
        "device": torch.cuda.get_device_name() if DEV.type == "cuda" else "cpu",
        "base": evaluate(),
        "runs": [],
    }
    print("base", record["base"], flush=True)
    saved = snapshot(sites)
    for keep in args.keep:
        widths = [min(s.width, max(ROUND, round(keep * s.width / ROUND) * ROUND)) for s in sites]
        units = [
            energy_units(g.to(DEV, torch.float64), s.writer.weight, k).to(DEV)
            for s, g, k in zip(sites, gram_list, widths, strict=True)
        ]
        for arm in args.arms:
            target, ridge = arm.split(":")
            ridge = float(ridge)
            t0 = time.monotonic()
            replay = {}
            if target == "energy":
                for s, g, u in zip(sites, gram_list, units, strict=True):
                    w = refit_writer(g.to(DEV, torch.float64), s.writer.weight, u, ridge)
                    narrow_mlp(s.owner, u, writer_weight=w)
            else:
                beta, alpha = TARGETS[target]
                teacher, student = narrow_decoder(
                    model, batches, units, ridge=ridge, beta=beta, alpha=alpha
                )
                # Both replays must match ordinary forwards (a replay bug once corrupted a run).
                with torch.no_grad():
                    narrowed = decoder(batches[0], use_cache=False).last_hidden_state
                replay = {
                    "teacher_replay_max_diff": (teacher - dense).abs().max().item(),
                    "student_replay_max_diff": (student - narrowed).abs().max().item(),
                }
                if not (torch.equal(teacher, dense) and torch.equal(student, narrowed)):
                    print("replay differs from the forward pass:", replay, flush=True)
                    if max(replay.values()) > 0.05 * dense.abs().max().item():
                        raise RuntimeError(f"replay differs from the forward pass: {replay}")
            seconds = time.monotonic() - t0
            run = {
                "arm": arm,
                "keep": keep,
                "widths": widths,
                "parameters": count(model),
                "fit_seconds": seconds,
                **replay,
                **evaluate(),
            }
            run["quality"] = quality(run, record["base"])
            record["runs"].append(run)
            print({k: v for k, v in run.items() if k != "widths"}, flush=True)
            restore(sites, saved)
            Path(args.out).write_text(json.dumps(record, indent=1))
    record["after_restore"] = evaluate()  # equals base when the restore is exact
    record["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(record, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
