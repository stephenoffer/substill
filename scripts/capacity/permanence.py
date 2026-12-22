"""Plan item 4: does the prefix route's gain survive a stronger student?

A. JackFram/llama-160m teacher, 52.9M-parameter students at 3.07x, three seeds, three recovery
   budgets (256, 2048, 8192 updates of 2 x 128 tokens), two recipes on identical rows:
     energy  the lab's energy-selected student and forward-KL recovery (lr 2e-4, 16 warmup,
             cosine), i.e. the study's student when the budget is 256
     lrd     this repository's learned-restriction distillation at width ratio 0.5, with its
             own defaults apart from steps, seed and the data order
   After each run the route is fitted on the lab's calibration rows (full: teacher, hard:
   labels, protected: teacher with mass fixed) and scored on the study's WikiText-2 and
   Shakespeare rows. Training rows exclude the lab's 660-row stream.
B. Qwen2.5-7B teacher and Qwen2.5-1.5B student (pretrained, grouped-query attention): the same
   route fits on 64 WikiText-2 training rows, scored on 256 test rows, 128 Shakespeare rows and
   32 test rows of 512 tokens. No recovery: this measures the route on a strong small model.

Run on one GPU from the lab work directory (lab.sh gpuenv permanence).
Writes next/permanence.json after every run, so partial results survive a failure.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from analyze import paired
from language_run import stats
from study import load_pack
from text_kd import CACHE, ROOT, inputs, rate, read, reserved, save
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import substill
from substill.compression.llama_absorb import gamma_fold_llama
from substill.compression.prefix import (
    fit_prefix,
    prefix_design,
    preserve_prefix_mass,
    sparse_gain,
)
from substill.losses.generative_kd import forward_kl
from substill.util.zero_rows import freeze_zero_embedding_rows

NEXT = Path("next")
OUT = NEXT / "permanence.json"
SEEDS = [0, 1, 2]
BUDGETS = [256, 2048, 8192]
DEV = torch.device("cuda")


def training_rows(seed, count, drop_bos=False):
    """Pack rows outside the lab's stream, in a seeded order shared by both recipes.

    llama-160m's BOS embedding row is exactly zero, and so is every restricted student's.
    A zero input sits where RMSNorm's Jacobian is 1/sqrt(eps), and over 12 layers the
    gradient at that position reaches ~1e34. drop_bos removes the one row holding BOS
    (the start of the stream) and keeps every other row in the same order.
    """
    train = load_pack(CACHE)["train"]
    groups = json.loads((ROOT / "stream.json").read_text())["groups"]
    used = {4 * g + i for g in groups for i in range(4)}
    free = torch.tensor([i for i in range(len(train)) if i not in used])
    order = free[torch.randperm(len(free), generator=torch.Generator().manual_seed(1000 + seed))]
    if drop_bos:
        order = order[~(train[order] == 1).any(1)]
    assert len(order) >= count
    return train[order[:count]].clone()


class Diverged(RuntimeError):
    """Training produced a non-finite loss or gradient; carries where and how."""

    def __init__(self, info):
        super().__init__(json.dumps(info))
        self.info = info


def finite_or_none(x):
    x = float(x)
    return x if math.isfinite(x) else None


def grad_norms(model):
    """Float64 gradient norms per parameter (largest five) and in total."""
    norms = {
        n: float(p.grad.double().norm()) for n, p in model.named_parameters() if p.grad is not None
    }
    top = sorted(norms.items(), key=lambda kv: -kv[1])[:5]
    return {"total": math.sqrt(sum(v * v for v in norms.values())), "largest": top}


def diagnose(m, x, t):
    """Size and location of the gradient that overflowed, on this device and replayed on CPU.

    Called before clipping, so the gradients are the ones the failing step produced.
    """
    out = {"device": grad_norms(m)}
    cpu = copy.deepcopy(m).cpu()
    cpu.zero_grad(set_to_none=True)
    inputs = []

    def keep(_module, _args, y):  # returns None, so the output is unchanged
        y.retain_grad()
        inputs.append(y)

    handle = cpu.model.embed_tokens.register_forward_hook(keep)
    loss = forward_kl(cpu(x.cpu(), use_cache=False).logits[:, :-1], t[:, :-1].cpu())
    handle.remove()
    loss.backward()
    out["cpu_loss"] = finite_or_none(loss)
    out["cpu"] = grad_norms(cpu)
    # Which vocabulary rows carry the gradient, and what reaches the embedding output.
    emb = cpu.model.embed_tokens.weight
    rows = emb.grad.double().norm(dim=1)
    top = rows.topk(3).indices
    ids = x.cpu()
    out["embedding_rows"] = [
        {
            "token": int(v),
            "grad_norm": float(rows[v]),
            "weight_norm": float(emb[v].double().norm()),
            "count_in_batch": int((ids == v).sum()),
        }
        for v in top
    ]
    per_position = inputs[0].grad.double().norm(dim=-1)
    worst = per_position.flatten().topk(3).indices
    out["input_gradient_positions"] = [
        {
            "position": int(i),
            "token": int(ids.flatten()[i]),
            "grad_norm": float(per_position.flatten()[i]),
        }
        for i in worst
    ]
    out["cpu_float32_norm"] = finite_or_none(
        torch.nn.utils.get_total_norm([p.grad for p in cpu.parameters() if p.grad is not None])
    )
    return out


def recover_energy(rows, steps, teacher, head, attention=None, guard=False):
    m = read(CACHE / "inherit").to(DEV).train().requires_grad_(True)
    if guard:
        freeze_zero_embedding_rows(m)
    if attention:
        m.set_attn_implementation(attention)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.01, fused=True)
    loss = None
    trace, recent = [], []
    for i in range(steps):
        x = rows[2 * i : 2 * i + 2].to(DEV)
        with torch.no_grad():
            t = F.linear(teacher.model(x, use_cache=False).last_hidden_state, head)
        opt.param_groups[0]["lr"] = rate(i, steps)
        opt.zero_grad(set_to_none=True)
        logits = m(x, use_cache=False).logits[:, :-1]
        loss = forward_kl(logits, t[:, :-1])
        loss.backward()
        # clip_grad_norm_(..., 1.0) split in two, so a failing step is examined before clipping.
        params = [q for q in m.parameters() if q.grad is not None]
        norm = torch.nn.utils.get_total_norm([q.grad for q in params])
        point = [i, finite_or_none(loss), finite_or_none(norm), finite_or_none(logits.abs().max())]
        recent = [*recent[-15:], point]
        if not (torch.isfinite(loss) and torch.isfinite(norm)):
            raise Diverged(
                {
                    "step": i,
                    "lr": rate(i, steps),
                    "loss_finite": bool(torch.isfinite(loss)),
                    "teacher_logit_max": float(t.abs().max()),
                    "last_steps": recent,
                    "trace": trace,
                    "diagnosis": diagnose(m, x, t),
                }
            )
        torch.nn.utils.clip_grads_with_norm_(params, 1.0, norm)
        opt.step()
        if i % 64 == 0:
            trace.append(recent[-1])
    return m.eval().requires_grad_(False), float(loss), trace


def recover_lrd(rows, steps, seed, hf_teacher, lr=None):
    extra = {} if lr is None else {"lr": lr}
    cfg = substill.LRDConfig.for_ratio(
        hf_teacher,
        width_ratio=0.5,
        steps=steps,
        seed=seed,
        device=DEV.type,
        shuffle=False,
        **extra,
    )
    loader = [{"input_ids": rows[2 * i : 2 * i + 2]} for i in range(steps)]
    result = substill.learned_restriction_distill(hf_teacher, loader, config=cfg)
    trace = [[h.get("step"), h.get("kd")] for h in result.history]
    return result.student.to(DEV).eval().requires_grad_(False), result.final_kd, trace


def summarize(nll, kl):
    return {
        "rows": nll.mean(1).tolist(),
        "kl_rows": kl.mean(1).tolist(),
    }


def fit_routes(a):
    hit = a["label"].float()
    return {
        "full": fit_prefix(a["X"], a["q"], a["p"]),
        "hard": fit_prefix(a["X"], a["q"], hit),
        "protected": fit_prefix(a["X"], a["q"], a["p"], preserve_mass=True),
    }


@torch.no_grad()
def score(batches, theta):
    """Base and corrected per-row NLL and teacher KL from per-batch stats dicts."""
    rec = {k: {"rows": [], "kl_rows": []} for k in ["base", *theta]}
    for a in batches:
        q = a["q"].double()
        hit = a["label"].double()
        nll, kl = a["nll"].double(), a["kl"].double()
        rec["base"]["rows"] += nll.mean(1).tolist()
        rec["base"]["kl_rows"] += kl.mean(1).tolist()
        for k, v in theta.items():
            b = a["X"].double() @ v
            if k == "protected":
                b = preserve_prefix_mass(q.log(), q > 0, b)
            r = rec[k]
            r["rows"] += (nll - sparse_gain(q, hit, b)).mean(1).tolist()
            r["kl_rows"] += (kl - sparse_gain(q, a["p"].double(), b)).mean(1).tolist()
    for r in rec.values():
        r["ppl"] = math.exp(float(np.mean(r["rows"])))
        r["kl"] = float(np.mean(r["kl_rows"]))
    return rec


def comparisons(rec, width=8):
    return {
        f"{k}_over_base": {
            "ppl": paired(rec["base"]["rows"], rec[k]["rows"], "log", width),
            "kl": paired(rec["base"]["kl_rows"], rec[k]["kl_rows"], "mean", width),
        }
        for k in rec
        if k != "base"
    }


def llama_route(m, x, y, W, evals):
    calib = stats(m, x[592:656].to(DEV), y[592:656].to(DEV), W)
    theta = fit_routes(calib)
    del calib
    out = {}
    for name, (ex, ey) in evals.items():
        batches = [
            stats(m, a.to(DEV), b.to(DEV), W)
            for a, b in zip(ex.split(16), ey.split(16), strict=True)
        ]
        rec = score(batches, theta)
        out[name] = {"arms": rec, "comparisons": comparisons(rec)}
    return out


def headline(result):
    return {s: {k: round(v["ppl"], 3) for k, v in result[s]["arms"].items()} for s in result}


def part_a(
    record,
    seeds,
    budgets=BUDGETS,
    recipes=("energy", "lrd"),
    attention=None,
    drop_bos=False,
    guard=False,
    lrd_lr=None,
):
    x, y, W = inputs()
    W = W.to(DEV)
    evals = {
        "wiki": reserved(CACHE, Path("data"), 2304, 256),
        "drama": torch.load(ROOT / "drama.pt", weights_only=True),
    }
    folded = gamma_fold_llama(read(Path("data/llama"))).to(DEV)
    hf_teacher = read(Path("data/llama")).to(DEV)
    for seed in seeds:
        rows = training_rows(seed, 2 * max(BUDGETS), drop_bos)
        for steps in budgets:
            for recipe in recipes:
                key = f"{recipe}/seed{seed}/steps{steps}" + (f"/{attention}" if attention else "")
                key += "/no-bos-row" if drop_bos else ""
                key += "/guard" if guard and recipe == "energy" else ""
                key += f"/lr{lrd_lr:g}" if lrd_lr is not None and recipe == "lrd" else ""
                if key in record["runs"]:
                    continue
                torch.manual_seed(seed)
                tic = time.monotonic()
                try:
                    if recipe == "energy":
                        m, last, trace = recover_energy(rows, steps, folded, W, attention, guard)
                    else:
                        m, last, trace = recover_lrd(rows, steps, seed, hf_teacher, lrd_lr)
                except Diverged as err:  # a recorded outcome of this recipe, not a crash
                    record["runs"][key] = {"diverged": err.info}
                    print(key, "diverged", json.dumps(err.info)[:400], flush=True)
                    save(OUT, record)
                    continue
                seconds = time.monotonic() - tic
                result = llama_route(m, x, y, W, evals)
                record["runs"][key] = {
                    "parameters": sum(p.numel() for p in m.parameters()),
                    "train_seconds": seconds,
                    "final_kd": last,
                    "trace": trace,
                    "tokens": 2 * 128 * steps,
                    "slices": result,
                }
                print(key, round(seconds, 1), headline(result), flush=True)
                save(OUT, record)
                del m
                torch.cuda.empty_cache()


def wiki_rows(tok, split, width):
    lines = pq.read_table(Path("data/wiki") / f"{split}.parquet")["text"].to_pylist()
    ids = tok("\n".join(t for t in lines if t.strip()), return_tensors="pt").input_ids[0]
    return ids[: ids.numel() // width * width].view(-1, width)


@torch.no_grad()
def live_stats(student, teacher, x):
    """language_run.stats for a student and teacher sharing a tokenizer, with live logits."""
    ids, truth = x[:, :-1].to(DEV), x[:, 1:].to(DEV)
    hidden = student.model(ids, use_cache=False).last_hidden_state
    logits = student.lm_head(hidden).float()
    design = prefix_design(ids, hidden.float(), logits)
    # Qwen2.5-7B pads its head to 152,064 rows and 1.5B to 151,936; no token uses the extra rows.
    log_t = teacher(ids, use_cache=False).logits[..., : logits.size(-1)].float().log_softmax(-1)
    log_s = logits.log_softmax(-1)
    del logits
    return {
        "X": design.features,
        "q": design.log_base.exp() * design.mask,
        "p": log_t.gather(-1, design.ids).exp() * design.mask,
        "label": design.ids.eq(truth[..., None]) & design.mask,
        "nll": -log_s.gather(-1, truth[..., None]).squeeze(-1),
        "kl": (log_t.exp() * (log_t - log_s)).sum(-1),
        "teacher_nll": -log_t.gather(-1, truth[..., None]).squeeze(-1),
    }


def live_route(student, teacher, calib, evals):
    """Fit the route on calib rows and score each slice, with live teacher logits."""

    def batches(x, size):
        return [live_stats(student, teacher, b) for b in x.split(size)]

    parts = batches(calib, 4)
    theta = fit_routes({k: torch.cat([b[k] for b in parts]) for k in parts[0]})
    del parts
    out = {}
    for name, (x, size, width) in evals.items():
        found = batches(x, size)
        rec = score(found, theta)
        teacher_nll = torch.cat([b["teacher_nll"] for b in found]).double().mean()
        out[name] = {
            "arms": rec,
            "comparisons": comparisons(rec, width),
            "teacher_ppl": math.exp(float(teacher_nll)),
        }
    return out, theta


def part_b(record):
    if "qwen" in record:
        return
    names = {"student": "Qwen/Qwen2.5-1.5B", "teacher": "Qwen/Qwen2.5-7B"}
    tok = AutoTokenizer.from_pretrained(names["student"])
    models = {
        k: AutoModelForCausalLM.from_pretrained(v, dtype=torch.bfloat16).to(DEV).eval()
        for k, v in names.items()
    }
    student, teacher = models["student"], models["teacher"]
    train = wiki_rows(tok, "train", 128)
    pick = torch.randperm(len(train), generator=torch.Generator().manual_seed(0))
    test = wiki_rows(tok, "test", 128)
    long = wiki_rows(tok, "test", 512)
    drama = shakespeare_rows(tok)

    evals = {
        "wiki": (test[1024:1280], 4, 8),
        "drama": (drama, 4, 8),
        "wiki_ctx512": (long[:32], 1, 2),
    }
    out, theta = live_route(student, teacher, train[pick[:64]], evals)
    print("qwen", headline(out), flush=True)
    record["qwen"] = {
        "models": names,
        "revisions": {k: getattr(m.config, "_commit_hash", None) for k, m in models.items()},
        "parameters": {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()},
        "slices": out,
        "fits": {k: v.tolist() for k, v in theta.items()},
    }
    save(OUT, record)


@torch.no_grad()
def test_ppl(m, x):
    """Perplexity on unpadded 128-token rows, every next-token prediction counted."""
    nll = []
    for b in x.split(16):
        b = b.to(DEV)
        logp = m(b, use_cache=False).logits[:, :-1].float().log_softmax(-1)
        nll.append(-logp.gather(-1, b[:, 1:, None]).squeeze(-1).double().mean(1).cpu())
    rows = torch.cat(nll)
    return math.exp(float(rows.mean())), rows.tolist()


def part_d(record, seeds, lrs, steps=2000, batch=4):
    """LRD against its frozen-basis control across learning rates, in the benchmark protocol.

    Batch 4 x 128 tokens and 2,000 updates, as `scripts/analysis/lrd_validate.py`. The control
    is LRD's own code path with the basis rotation set to ~0 (the docs' `pca_reparam`), so the
    two arms differ only in whether V trains.
    """
    hf_teacher = read(Path("data/llama")).to(DEV)
    x_test, _ = reserved(CACHE, Path("data"), 2304, 256)
    runs = record.setdefault("lr_sweep", {})
    for seed in seeds:
        rows = training_rows(seed, batch * steps)
        loader = [{"input_ids": rows[batch * i : batch * (i + 1)]} for i in range(steps)]
        for lr in lrs:
            for arm, extra in (("lrd", {}), ("frozen_basis", {"v_lr": 1e-12})):
                key = f"{arm}/seed{seed}/lr{lr:g}"
                if key in runs:
                    continue
                cfg = substill.LRDConfig.for_ratio(
                    hf_teacher,
                    width_ratio=0.5,
                    steps=steps,
                    seed=seed,
                    device=DEV.type,
                    shuffle=False,
                    lr=lr,
                    **extra,
                )
                tic = time.monotonic()
                result = substill.learned_restriction_distill(hf_teacher, loader, config=cfg)
                ppl, per_row = test_ppl(result.student.to(DEV).eval(), x_test)
                runs[key] = {
                    "ppl": ppl,
                    "rows": per_row,
                    "final_kd": result.final_kd,
                    "max_principal_angle": result.max_principal_angle,
                    "seconds": time.monotonic() - tic,
                }
                print("lr_sweep", key, round(ppl, 3), round(time.monotonic() - tic), flush=True)
                save(OUT, record)
                del result
                torch.cuda.empty_cache()


DANUBE = ("h2oai/h2o-danube3-4b-base", "6bdf2f1e317143c998b88d9e9d72facc621a863f")


def shakespeare_rows(tok):
    text = Path("data/shakespeare.txt").read_text()
    return tok(text, return_tensors="pt").input_ids[0][: 128 * 128].view(128, 128)


def part_c(record, budgets, seed):
    """A 1B+ grouped-query student compressed with LRD from h2o-danube3-4b (Apache-2.0)."""
    name, revision = DANUBE
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    # LRD's documented path for large teachers: bf16 storage, each weight slice upcast to fp32
    # inside the restriction. An fp32 4B teacher does not fit beside training on a 44 GB card.
    teacher = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=torch.bfloat16)
    # LRD folds its own copy onto the GPU; keeping this one on the CPU until scoring avoids
    # holding the 4B teacher twice.
    teacher = teacher.eval().requires_grad_(False)
    train = wiki_rows(tok, "train", 128)
    order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(1000 + seed))]
    calib, rows = order[:64], order[64:]
    evals = {
        "wiki": (wiki_rows(tok, "test", 128)[1024:1280], 4, 8),
        "drama": (shakespeare_rows(tok), 4, 8),
    }
    runs = record.setdefault("danube", {"teacher": name, "revision": revision, "runs": {}})["runs"]
    for steps in budgets:
        key = f"lrd/seed{seed}/steps{steps}"
        if key in runs:
            continue
        tic = time.monotonic()
        student, last, trace = recover_lrd(rows, steps, seed, teacher)
        seconds = time.monotonic() - tic
        peak = torch.cuda.max_memory_allocated() / 2**30 if DEV.type == "cuda" else None
        torch.cuda.empty_cache()
        slices, _ = live_route(student, teacher.to(DEV), calib, evals)
        teacher.cpu()
        runs[key] = {
            "parameters": sum(p.numel() for p in student.parameters()),
            "teacher_parameters": sum(p.numel() for p in teacher.parameters()),
            "teacher_dtype": "bfloat16",
            "peak_training_gib": peak,
            "kv_heads": student.config.num_key_value_heads,
            "train_seconds": seconds,
            "final_kd": last,
            "trace": trace,
            "tokens": 2 * 128 * steps,
            "slices": slices,
        }
        print("danube", key, round(seconds, 1), headline(slices), flush=True)
        save(OUT, record)
        del student
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--parts", nargs="+", choices=["a", "b", "c", "d"], default=["a", "b"])
    parser.add_argument("--sweep-lrs", type=float, nargs="+", default=[1e-3, 3e-4, 1e-4])
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    parser.add_argument(
        "--recipes", nargs="+", choices=["energy", "lrd"], default=["energy", "lrd"]
    )
    parser.add_argument("--attn", help="attention kernel for the energy student, e.g. eager")
    parser.add_argument("--drop-bos-row", action="store_true")
    parser.add_argument("--guard-zero-rows", action="store_true")
    parser.add_argument("--lrd-lr", type=float)
    args = parser.parse_args()
    NEXT.mkdir(exist_ok=True)
    record = json.loads(OUT.read_text()) if OUT.exists() else {"runs": {}}
    record.update(seeds=args.seeds, budgets=BUDGETS, batch=2, width=128)
    if "a" in args.parts:
        part_a(
            record,
            args.seeds,
            args.budgets,
            args.recipes,
            args.attn,
            args.drop_bos_row,
            args.guard_zero_rows,
            args.lrd_lr,
        )
    if "b" in args.parts:
        part_b(record)
    if "c" in args.parts:
        part_c(record, args.budgets, args.seeds[0])
    if "d" in args.parts:
        part_d(record, args.seeds, args.sweep_lrs)


if __name__ == "__main__":
    main()
