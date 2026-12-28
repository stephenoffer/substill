"""Does choosing MLP units by the error left after the refit beat ranking them by energy?

Each MLP keeps the same number of units in every arm; only which units, and how the writer is
refitted, change. Nothing is trained. Data, models and scoring are the junk survey's
(``scripts/junk/sweep.py``): calibration on C4 or ImageNetV2, evaluation on WikiText-2,
ARC-Easy and HellaSwag, or on held-out ImageNetV2.

Arms (``selection:ridge``, keep fractions in ``KEEP``):

* ``energy:r`` the current library path: ``energy_units`` then ``refit_writer`` at ridge r.
* ``obs:r``    ``exchange_units(initial="obs", damping="shrinkage", rounds=0)``: rank each unit
  by the cost of deleting it with the rest free to compensate, then refit jointly.
* ``swaps:r``  the same start, then up to three rounds of exact drop/add exchanges.
* ``alloc+...`` (LLMs only) the same, with per-layer widths from ``allocate_neurons`` on
  ``E[a_j^2] * sum_o s_o W_oj^2``, ``s`` the next-token loss gradient's mean square at each
  MLP output (``OutputSensitivity``, 8 calibration windows), each layer within 10% of the
  mean width in blocks of 32.

    python -m experiments.exchange.run out.json llm Qwen/Qwen2.5-0.5B
    python -m experiments.exchange.run out.json vision vit_base_patch16_224.augreg2_in21k_ft_in1k
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.exchange.allocate import allocate_neurons
from scripts.junk.sweep import DEV, ROUND, count, grams, llm_setup, restore, snapshot, vision_setup
from substill import energy_units, exchange_units, narrow_mlp, refit_writer
from substill.compression.allocation import OutputSensitivity

KEEP = (0.75, 0.5)
ARMS = ("energy:0.01", "energy:0.1", "energy:1", "obs:0.2", "swaps:0.2")
ALLOC_ARMS = ("alloc+energy:0.01", "alloc+obs:0.2")
# Added after the first results (see README): the study's ridge of 0.2 came from 8,192
# calibration rows; with the survey's 262,144 the energy refit does best at 0.01.
EXPLORE_ARMS = ("obs:0.01", "swaps:0.01")


def fit(gram, writer, k, arm):
    """Kept units and refitted writer for one MLP."""
    how, ridge = arm.split("+")[-1].split(":")
    gram, w = gram.to(DEV, torch.float64), writer.weight
    if how == "energy":
        units = energy_units(gram, w, k)
        return units, refit_writer(gram, w, units, float(ridge))
    rounds = {"obs": 0, "swaps": 3}[how]
    r = exchange_units(
        gram, w, k, initial="obs", damping="shrinkage", ridge=float(ridge), rounds=rounds
    )
    return r.units, r.writer


@torch.enable_grad()
def sensitivities(model, sites, calib, n=8):
    """Mean squared next-token loss gradient at each MLP's output, one vector per site."""
    model.requires_grad_(False)
    with OutputSensitivity([s.writer for s in sites]) as rec:
        for ids in calib[:n].split(1):
            ids = ids.to(DEV)
            emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            model(inputs_embeds=emb, labels=ids, use_cache=False).loss.backward()
    return [rec.sensitivity(i).double().cpu() for i in range(len(sites))]  # beside the Grams


def quality(r, base):
    """Mean of ARC-Easy and HellaSwag above chance, as a share of the original's (as refine)."""
    above = lambda x: 0.5 * (x["arc_easy"] + x["hellaswag"]) - 0.25  # noqa: E731
    return 100 * above(r) / above(base)


def main():
    """Run every arm at every keep fraction and write the results."""
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("family", choices=("llm", "vision"))
    p.add_argument("model")
    p.add_argument("--keep", type=float, nargs="+", default=list(KEEP))
    p.add_argument("--arms", nargs="+")
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--calib", type=int, help="calibration rows (llm 128 windows, vision 2000)")
    p.add_argument("--ppl-windows", type=int, default=64)
    p.add_argument("--mc", type=int, default=1000)
    args = p.parse_args()
    llm = args.family == "llm"
    torch.manual_seed(0)
    tic = time.monotonic()
    setup = argparse.Namespace(
        seq=args.seq,
        calib=args.calib or (128 if llm else 2000),
        ppl_windows=args.ppl_windows,
        mc=args.mc,
        batch=4 if llm else 100,
        data=None,
    )
    model, sites, run_calibration, evaluate = (llm_setup if llm else vision_setup)(
        args.model, setup
    )
    arms = args.arms or (ARMS + ALLOC_ARMS + EXPLORE_ARMS if llm else ARMS + EXPLORE_ARMS)
    gram_list = grams(sites, run_calibration)
    sites = [s for s, g in zip(sites, gram_list, strict=True) if g is not None]
    gram_list = [g for g in gram_list if g is not None]
    if any(a.startswith("alloc+") for a in arms):
        assert len({s.width for s in sites}) == 1, "allocate_neurons needs equal widths"
    record = {
        "model": args.model,
        "args": vars(args),
        "parameters": count(model),
        "device": torch.cuda.get_device_name() if DEV.type == "cuda" else "cpu",
        # The check exchange_units had before this experiment, on GPU-recorded Grams.
        "old_symmetry_check_fails": sum(
            not torch.allclose(g, g.T, rtol=1e-5, atol=0) for g in gram_list
        ),
        "base": evaluate(),
        "runs": [],
    }
    print("base", record["base"], "old check fails", record["old_symmetry_check_fails"], flush=True)
    sens = None
    if any(a.startswith("alloc+") for a in arms):
        sens = sensitivities(model, sites, evaluate.data["calib"])
        torch.cuda.empty_cache()
    saved = snapshot(sites)
    for keep in args.keep:
        # Uniform widths in blocks of 32, as the survey's.
        uniform = [min(s.width, max(ROUND, round(keep * s.width / ROUND) * ROUND)) for s in sites]
        for arm in arms:
            widths = uniform
            if arm.startswith("alloc+"):
                scores = [
                    g.diagonal().double()
                    * (s @ site.writer.weight.detach().double().cpu().square())
                    for g, s, site in zip(gram_list, sens, sites, strict=True)
                ]
                widths = allocate_neurons(
                    torch.stack(scores), uniform[0], spread=0.1, alignment=ROUND
                )
            t0 = time.monotonic()
            for site, g, k in zip(sites, gram_list, widths, strict=True):
                units, writer = fit(g, site.writer, k, arm)
                narrow_mlp(site.owner, units.to(site.writer.weight.device), writer_weight=writer)
            seconds = time.monotonic() - t0
            run = {
                "arm": arm,
                "keep": keep,
                "widths": widths,
                "parameters": count(model),
                "fit_seconds": seconds,
                **evaluate(),
            }
            if llm:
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
