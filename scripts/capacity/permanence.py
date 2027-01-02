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
# The trust-region V step these experiments scale: the pre-0.5.0 default, 0.002 rad per update.
V_LR_STEP = 0.002
OUT = NEXT / "permanence.json"
SEEDS = [0, 1, 2]
BUDGETS = [256, 2048, 8192]
DEV = torch.device("cuda")


def training_rows(seed, count, drop_bos=False, repeat=False):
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
    if repeat:  # later epochs replay the same order
        order = order.repeat(-(-count // len(order)))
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


def recover_energy(rows, steps, teacher, head, attention=None, guard=False, batch=2):
    m = read(CACHE / "inherit").to(DEV).train().requires_grad_(True)
    if guard:
        freeze_zero_embedding_rows(m)
    if attention:
        m.set_attn_implementation(attention)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-4, weight_decay=0.01, fused=True)
    loss = None
    trace, recent = [], []
    for i in range(steps):
        x = rows[batch * i : batch * (i + 1)].to(DEV)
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
        v_every=1,  # the published runs predate the v_every=4 default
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
                    v_every=1,  # the published runs predate the v_every=4 default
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


def part_e(record, seeds, steps=2000, batch=4):
    """LRD's cached restriction (``v_every``): does updating V less often keep its quality?

    The part-d protocol (batch 4 x 128 tokens, 2,000 updates, lr 3e-4). Each arm sets
    ``v_every`` and scales ``v_lr`` by a multiplier, so V turns about as far in total when the
    multiplier equals ``v_every``. Arms are picked on a validation slice (held-out rows
    2048-2303) and reported on the test slice (2304-2559). The energy arm is the lab's
    prune-then-distill recipe at the same batch, for step time and quality. Seconds are
    wall time on an otherwise idle GPU, including LRD's setup.
    """
    hf_teacher = read(Path("data/llama")).to(DEV)
    x_val, _ = reserved(CACHE, Path("data"), 2048, 256)
    x_test, _ = reserved(CACHE, Path("data"), 2304, 256)
    _, _, W = inputs()
    W = W.to(DEV)
    folded = gamma_fold_llama(read(Path("data/llama"))).to(DEV)
    runs = record.setdefault("v_every", {})
    arms = [(1, 1), (2, 1), (2, 2), (4, 1), (4, 2), (4, 4), ("energy", None)]
    for seed in seeds:
        rows = training_rows(seed, batch * steps)
        loader = [{"input_ids": rows[batch * i : batch * (i + 1)]} for i in range(steps)]
        for every, mult in arms:
            key = f"energy/seed{seed}" if every == "energy" else f"v{every}x{mult}/seed{seed}"
            if key in runs:
                continue
            torch.manual_seed(seed)
            torch.cuda.synchronize()
            tic = time.monotonic()
            if every == "energy":
                try:
                    m, last, _ = recover_energy(rows, steps, folded, W, batch=batch)
                except Diverged as err:
                    runs[key] = {"diverged": err.info}
                    print("v_every", key, "diverged", flush=True)
                    save(OUT, record)
                    continue
                extra = {}
            else:
                cfg = substill.LRDConfig.for_ratio(
                    hf_teacher,
                    width_ratio=0.5,
                    steps=steps,
                    seed=seed,
                    device=DEV.type,
                    shuffle=False,
                    v_every=every,
                )
                cfg.v_lr = mult * V_LR_STEP
                result = substill.learned_restriction_distill(hf_teacher, loader, config=cfg)
                m, last = result.student.to(DEV).eval(), result.final_kd
                extra = {"v_lr": cfg.v_lr, "max_principal_angle": result.max_principal_angle}
                del result
            torch.cuda.synchronize()
            seconds = time.monotonic() - tic
            val, val_rows = test_ppl(m, x_val)
            ppl, per_row = test_ppl(m, x_test)
            runs[key] = {
                "val_ppl": val,
                "val_rows": val_rows,
                "ppl": ppl,
                "rows": per_row,
                "final_kd": last,
                "seconds": seconds,
                "seconds_per_step": seconds / steps,
                "parameters": sum(p.numel() for p in m.parameters()),
                **extra,
            }
            print("v_every", key, round(val, 3), round(ppl, 3), round(seconds), flush=True)
            save(OUT, record)
            del m
            torch.cuda.empty_cache()


def _equal_time_run(arm, steps, seed, rows, batch, ctx):
    """One complete run of `arm` with `steps` updates; returns (model, final loss)."""
    if arm == "energy":
        m, last, _ = recover_energy(rows, steps, ctx["folded"], ctx["W"], guard=True, batch=batch)
        return m, last
    every, mult = (int(v) for v in arm[1:].split("x"))
    loader = [{"input_ids": rows[batch * i : batch * (i + 1)]} for i in range(steps)]
    cfg = substill.LRDConfig.for_ratio(
        ctx["teacher"],
        width_ratio=0.5,
        steps=steps,
        seed=seed,
        device=DEV.type,
        shuffle=False,
        v_every=every,
    )
    cfg.v_lr = mult * V_LR_STEP
    result = substill.learned_restriction_distill(ctx["teacher"], loader, config=cfg)
    return result.student.to(DEV).eval(), result.final_kd


def part_f(record, seeds, budgets=(126, 252, 504), batch=4, arms=("energy", "v1x1", "v4x2")):
    """Equal wall time: each recipe gets the updates that fit a budget of seconds on one L4.

    Each recipe's cost is measured first, on this node, as setup + per-step seconds from two
    pilot runs (100 and 300 updates), so each budgeted run is one complete schedule of its own
    length; the measured seconds are recorded so the match can be checked. The energy recipe
    uses the audit's zero-row guard (without it, it diverged at 4,000 updates on 2 of 3 seeds)
    and starts from the lab's precomputed pruned student, so its selection time is not counted.
    Rows repeat in the same order once the free pool runs out, identically for every recipe.
    """
    ctx = {"teacher": read(Path("data/llama")).to(DEV)}
    x_val, _ = reserved(CACHE, Path("data"), 2048, 256)
    x_test, _ = reserved(CACHE, Path("data"), 2304, 256)
    ctx["W"] = inputs()[2].to(DEV)
    ctx["folded"] = gamma_fold_llama(read(Path("data/llama"))).to(DEV)
    out = record.setdefault("equal_time_v2", {"rates": {}, "runs": {}})
    runs = out["runs"]
    for seed in seeds:
        pilot = training_rows(seed, batch * 300)
        for arm in arms:
            key = f"{arm}/seed{seed}"
            if key in out["rates"]:
                continue
            seconds = []
            for n in (100, 300):
                torch.cuda.synchronize()
                tic = time.monotonic()
                m, _ = _equal_time_run(arm, n, seed, pilot, batch, ctx)
                torch.cuda.synchronize()
                seconds.append(time.monotonic() - tic)
                del m
            per_step = (seconds[1] - seconds[0]) / 200
            out["rates"][key] = {"setup": seconds[0] - 100 * per_step, "per_step": per_step}
            print("equal_time_rate", key, out["rates"][key], flush=True)
            save(OUT, record)
        need = max(
            round(
                (b - out["rates"][f"{a}/seed{seed}"]["setup"])
                / out["rates"][f"{a}/seed{seed}"]["per_step"]
            )
            for b in budgets
            for a in arms
        )
        rows = training_rows(seed, batch * need, repeat=True)
        for budget in budgets:
            for arm in arms:
                rate_ = out["rates"][f"{arm}/seed{seed}"]
                steps = round((budget - rate_["setup"]) / rate_["per_step"])
                key = f"{arm}/seed{seed}/budget{budget}"
                if key in runs:
                    continue
                torch.manual_seed(seed)
                torch.cuda.synchronize()
                tic = time.monotonic()
                try:
                    m, last = _equal_time_run(arm, steps, seed, rows, batch, ctx)
                except Diverged as err:
                    runs[key] = {"diverged": err.info, "steps": steps}
                    print("equal_time", key, steps, "diverged", flush=True)
                    save(OUT, record)
                    continue
                torch.cuda.synchronize()
                seconds = time.monotonic() - tic
                val, val_rows = test_ppl(m, x_val)
                ppl, per_row = test_ppl(m, x_test)
                runs[key] = {
                    "steps": steps,
                    "seconds": seconds,
                    "val_ppl": val,
                    "val_rows": val_rows,
                    "ppl": ppl,
                    "rows": per_row,
                    "final_kd": last,
                }
                print(
                    "equal_time",
                    key,
                    steps,
                    round(seconds),
                    round(val, 3),
                    round(ppl, 3),
                    flush=True,
                )
                save(OUT, record)
                del m
                torch.cuda.empty_cache()


def part_g(record, steps=60, batch=4):
    """Where LRD's GPU time goes: torch.profiler over a short run of each recipe.

    Records wall seconds per step, GPU kernel seconds per step (if the GPU is busy most of the
    wall time the recipe is compute-bound, otherwise launch- or sync-bound) and the top ops.
    The first third of the steps is warm-up and is not profiled.
    """
    from torch.optim.optimizer import register_optimizer_step_post_hook
    from torch.profiler import ProfilerActivity, profile, schedule

    hf_teacher = read(Path("data/llama")).to(DEV)
    _, _, W = inputs()
    W = W.to(DEV)
    folded = gamma_fold_llama(read(Path("data/llama"))).to(DEV)
    rows = training_rows(0, batch * steps)
    warm = steps // 3
    out = record.setdefault("profile", {})
    for arm in ("energy", "v1x1", "v4x2"):
        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=0, warmup=warm, active=steps - warm, repeat=1),
        )
        tick = {"t": []}

        def stepper(opt, _args, _kwargs, prof=prof, tick=tick):
            if type(opt) is torch.optim.AdamW:  # one per training step in both recipes
                torch.cuda.synchronize()
                tick["t"].append(time.monotonic())
                prof.step()

        torch.manual_seed(0)
        with prof:
            if arm == "energy":
                handle = register_optimizer_step_post_hook(stepper)
                recover_energy(rows, steps, folded, W, batch=batch)
            else:
                every, mult = (int(v) for v in arm[1:].split("x"))
                cfg = substill.LRDConfig.for_ratio(
                    hf_teacher,
                    width_ratio=0.5,
                    steps=steps,
                    seed=0,
                    device=DEV.type,
                    shuffle=False,
                    v_every=every,
                )
                cfg.v_lr = mult * V_LR_STEP
                loader = [{"input_ids": rows[batch * i : batch * (i + 1)]} for i in range(steps)]
                handle = register_optimizer_step_post_hook(stepper)
                substill.learned_restriction_distill(hf_teacher, loader, config=cfg)
            handle.remove()
        t = tick["t"][warm:]
        wall = (t[-1] - t[0]) / max(1, len(t) - 1)
        events = prof.key_averages()
        kernel = sum(e.self_device_time_total for e in events) / 1e6 / max(1, steps - warm)
        top = sorted(events, key=lambda e: -e.self_device_time_total)[:25]
        top_cpu = sorted(events, key=lambda e: -e.self_cpu_time_total)[:25]
        per = max(1, steps - warm)
        out[arm] = {
            "wall_s_per_step": wall,
            "gpu_kernel_s_per_step": kernel,
            "top_gpu": [[e.key, e.count // per, e.self_device_time_total / 1e3 / per] for e in top],
            "top_cpu": [
                [e.key, e.count // per, e.self_cpu_time_total / 1e3 / per] for e in top_cpu
            ],
        }
        print(
            "profile",
            arm,
            round(wall * 1e3, 1),
            "ms/step wall,",
            round(kernel * 1e3, 1),
            "ms/step on GPU",
            flush=True,
        )
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30), flush=True)
        save(OUT, record)


MODELS = {
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
    "tinyllama-1.1b": "TinyLlama/TinyLlama_v1.1",
    "sheared-1.3b": "princeton-nlp/Sheared-LLaMA-1.3B",
}


def part_h(record, seeds, model, steps=2000, batch=4):
    """Should ``v_every=4, v_lr=0.004`` be LRD's default? The same test on other teachers.

    For one teacher at width ratio 0.5 on WikiText-2 (4 x 128 tokens per step): the current
    default (v1x1) and the candidate (v4x2) at equal updates, then the candidate at the wall
    time the current default took (its setup and per-step cost measured on this node from two
    pilot runs). Validation is test rows 0-255, the reported test slice rows 256-511.
    """
    name = MODELS[model]
    tok = AutoTokenizer.from_pretrained(name)
    teacher = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(DEV).eval()
    train = wiki_rows(tok, "train", 128)
    test = wiki_rows(tok, "test", 128)
    x_val, x_test = test[:256], test[256:512]
    out = record.setdefault("defaults", {}).setdefault(model, {"teacher": name, "runs": {}})
    out["revision"] = getattr(teacher.config, "_commit_hash", None)
    runs = out["runs"]

    def run(arm, n, seed, rows):
        every, mult = {"v1x1": (1, 1), "v4x2": (4, 2)}[arm]
        cfg = substill.LRDConfig.for_ratio(
            teacher,
            width_ratio=0.5,
            steps=n,
            seed=seed,
            device=DEV.type,
            shuffle=False,
            v_every=every,
        )
        cfg.v_lr = mult * V_LR_STEP
        loader = [{"input_ids": rows[batch * i : batch * (i + 1)]} for i in range(n)]
        torch.cuda.synchronize()
        tic = time.monotonic()
        result = substill.learned_restriction_distill(teacher, loader, config=cfg)
        torch.cuda.synchronize()
        return result, time.monotonic() - tic

    def record_run(key, result, seconds, n):
        m = result.student.to(DEV).eval()
        val, val_rows = test_ppl(m, x_val)
        ppl, rows_ = test_ppl(m, x_test)
        runs[key] = {
            "steps": n,
            "seconds": seconds,
            "val_ppl": val,
            "val_rows": val_rows,
            "ppl": ppl,
            "rows": rows_,
            "final_kd": result.final_kd,
            "max_principal_angle": result.max_principal_angle,
            "parameters": sum(q.numel() for q in m.parameters()),
        }
        print("defaults", model, key, n, round(seconds), round(val, 3), round(ppl, 3), flush=True)
        save(OUT, record)
        del m
        torch.cuda.empty_cache()

    for seed in seeds:
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(1000 + seed))
        need = 2 * batch * steps  # room for the candidate's extra equal-time updates
        rows = train[order.repeat(-(-need // len(order)))[:need]].clone()
        for arm in ("v1x1", "v4x2"):
            key = f"{arm}/seed{seed}/steps{steps}"
            if key not in runs:
                result, seconds = run(arm, steps, seed, rows)
                record_run(key, result, seconds, steps)
                del result
        rates = out.setdefault("rates", {})
        if f"seed{seed}" not in rates:
            t = {}
            for arm in ("v1x1", "v4x2"):
                secs = [run(arm, n, seed, rows)[1] for n in (100, 300)]
                per = (secs[1] - secs[0]) / 200
                t[arm] = {"setup": secs[0] - 100 * per, "per_step": per}
            rates[f"seed{seed}"] = t
            print("defaults", model, "rates", t, flush=True)
            save(OUT, record)
        budget = runs[f"v1x1/seed{seed}/steps{steps}"]["seconds"]
        r = rates[f"seed{seed}"]["v4x2"]
        n = min(2 * steps, round((budget - r["setup"]) / r["per_step"]))
        key = f"v4x2/seed{seed}/equal_time"
        if key not in runs:
            result, seconds = run("v4x2", n, seed, rows)
            record_run(key, result, seconds, n)
            del result


def part_i(record, seeds, lrs, steps=2000, batch=4):
    """Training V against a frozen V, both through LRD's code path at today's defaults.

    The part-d protocol (llama-160m to a 52.9M student, width ratio 0.5, 4 x 128 tokens per
    update, 2,000 updates, three seeds), with ``v_every`` and ``v_lr`` at their defaults. The
    control is the same configuration with ``v_lr=1e-12``, so the arms differ only in whether
    V trains: both have the consistency loss, the optimizer and the schedule.

    Decision rule, fixed before the runs: each arm takes the learning rate in ``lrs`` with the
    lowest validation perplexity (held-out rows 2048-2303) averaged over the seeds. The result
    is the test perplexity (rows 2304-2559) of LRD at its rate against the control at its
    rate, as a paired row bootstrap averaged over seeds, reported whatever its sign.
    """
    hf_teacher = read(Path("data/llama")).to(DEV)
    x_val, _ = reserved(CACHE, Path("data"), 2048, 256)
    x_test, _ = reserved(CACHE, Path("data"), 2304, 256)
    runs = record.setdefault("v_vs_frozen", {})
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
                seconds = time.monotonic() - tic
                m = result.student.to(DEV).eval()
                val, val_rows = test_ppl(m, x_val)
                ppl, per_row = test_ppl(m, x_test)
                runs[key] = {
                    "val_ppl": val,
                    "val_rows": val_rows,
                    "ppl": ppl,
                    "rows": per_row,
                    "v_every": cfg.v_every,
                    "v_lr": cfg.resolved_v_lr(hf_teacher),
                    "final_kd": result.final_kd,
                    "max_principal_angle": result.max_principal_angle,
                    "seconds": seconds,
                }
                print("v_vs_frozen", key, round(val, 3), round(ppl, 3), round(seconds), flush=True)
                save(OUT, record)
                del result, m
                torch.cuda.empty_cache()


PART_J_ARMS = ("fp32", "bf16_masters", "bf16_in_place")


def part_j(record, seeds, arms=PART_J_ARMS, steps=2000, batch=4):
    """distill with a bfloat16 student: float32 master copies against AdamW in place.

    llama-160m (float32) teaches the student `substill.build_student` makes from a profile of
    the first 16 training batches, at distill's defaults (AdamW at 5e-5, warm-up then cosine)
    except the feature loss, which is the Gram distance throughout. It was chosen on the
    belief that the default schedule's Procrustes stage made 2,000-step runs too slow; part k
    then showed that the projectors' Householder parametrization costs nearly all of a
    step's 3.8 s on an L4, and the Procrustes stage about 0.5 s. The arms differ only in how
    the student's weights are stepped, so the comparison holds. 4 x 128 tokens per update,
    2,000 updates. The arms share the start, data order and schedule: fp32, the student in
    float32; bf16_masters, cast to bfloat16 and trained through distill's float32 master
    copies; bf16_in_place, cast to bfloat16 with an AdamW over its own weights passed in,
    which steps them in place, as distill did before the copies; and fp32_cayley (part l),
    the fp32 arm with the feature loss's projectors on the Cayley map instead of the
    Householder product, about 12 times faster a step (part k). Reported: test perplexity
    (rows 2304-2559), validation perplexity (2048-2303) and the share of the student's
    weights that changed.
    """
    import functools
    import logging

    from torch.nn.utils.parametrizations import orthogonal

    from substill.losses import subspace
    from substill.training.distill import _warmup_cosine

    logging.basicConfig(level=logging.WARNING, format="[%(asctime)s] %(message)s")
    logging.getLogger("substill").setLevel(logging.INFO)  # distill's progress every 250 steps
    teacher = read(Path("data/llama")).to(DEV).eval()
    x_val, _ = reserved(CACHE, Path("data"), 2048, 256)
    x_test, _ = reserved(CACHE, Path("data"), 2304, 256)
    runs = record.setdefault("bf16_student", {})
    for seed in seeds:
        rows = training_rows(seed, batch * steps)
        loader = [{"input_ids": rows[batch * i : batch * (i + 1)]} for i in range(steps)]
        tic = time.monotonic()
        profile = substill.profile(teacher, loader[:16])
        print("bf16_student profile seconds", round(time.monotonic() - tic), flush=True)
        start = substill.build_student(teacher, profile).cpu()
        for arm in arms:
            key = f"{arm}/seed{seed}"
            if key in runs:
                continue
            dtype = torch.bfloat16 if arm.startswith("bf16") else torch.float32
            student = copy.deepcopy(start).to(DEV, dtype)
            kwargs = {}
            if arm == "bf16_in_place":
                opt = torch.optim.AdamW(student.parameters(), lr=5e-5)
                kwargs = {"optimizer": opt, "scheduler": _warmup_cosine(opt, steps)}
            init = [p.detach().clone() for p in student.parameters()]
            torch.manual_seed(seed)
            if arm == "fp32_cayley":
                subspace.orthogonal = functools.partial(orthogonal, orthogonal_map="cayley")
            tic = time.monotonic()
            try:
                result = substill.distill(
                    teacher,
                    student,
                    loader,
                    profile=profile,
                    total_steps=steps,
                    loss_objective="gram",
                    log_every=250,
                    **kwargs,
                )
            finally:
                subspace.orthogonal = orthogonal
            seconds = time.monotonic() - tic
            pairs = zip(student.parameters(), init, strict=True)
            changed = sum(int((p.detach() != q).sum()) for p, q in pairs)
            student.eval()
            val, val_rows = test_ppl(student, x_val)
            ppl, per_row = test_ppl(student, x_test)
            runs[key] = {
                "val_ppl": val,
                "val_rows": val_rows,
                "ppl": ppl,
                "rows": per_row,
                "parameters": sum(q.numel() for q in init),
                "changed": changed / sum(q.numel() for q in init),
                "losses": [h["total_loss"] for h in result.history if "total_loss" in h][::50],
                "seconds": seconds,
            }
            print("bf16_student", key, round(val, 3), round(ppl, 3), round(seconds), flush=True)
            save(OUT, record)
            del result, student, init
            torch.cuda.empty_cache()


def part_k(record, seed=0, batch=4, warm=5, timed=30):
    """Seconds per distill step on llama-160m, by projector parametrization and feature loss.

    The part-j student and data. F_ASDLoss's projectors are `orthogonal()` layers, which for
    non-square weights default to a Householder product whose backward issues tens of
    thousands of small operations per projector; each variant swaps the map the loss module
    uses. Timed after ``warm`` steps, over ``timed`` steps, synchronized.
    """
    import functools

    from torch.nn.utils.parametrizations import orthogonal

    from substill.losses import subspace
    from substill.training import distill as distill_module

    teacher = read(Path("data/llama")).to(DEV).eval()
    rows = training_rows(seed, batch * (warm + timed))
    loader = [{"input_ids": rows[batch * i : batch * (i + 1)]} for i in range(warm + timed)]
    profile = substill.profile(teacher, loader[:16])
    start = substill.build_student(teacher, profile).cpu()
    maps = {
        "householder": orthogonal,
        "cayley": functools.partial(orthogonal, orthogonal_map="cayley"),
        "matrix_exp": functools.partial(orthogonal, orthogonal_map="matrix_exp"),
        "unconstrained": lambda layer: layer,
    }
    out = record.setdefault("distill_step_seconds", {})
    real = distill_module._step_losses
    for name, objective in [(m, "gram") for m in maps] + [("householder", "procrustes")]:
        key = f"{name}/{objective}"
        times = []

        def timed_step(*args, _times=times, **kwargs):  # after each step's forward
            losses = real(*args, **kwargs)
            torch.cuda.synchronize()
            _times.append(time.monotonic())
            return losses

        n = warm + (timed if objective == "gram" else 10)
        sched = subspace.Schedule(stages=[subspace.ScheduleStage(0.0, 1.0, {objective: 1.0})])
        student = copy.deepcopy(start).to(DEV)
        subspace.orthogonal, distill_module._step_losses = maps[name], timed_step
        try:
            substill.distill(
                teacher, student, loader[:n], profile=profile, total_steps=n, schedule=sched
            )
        finally:
            subspace.orthogonal, distill_module._step_losses = orthogonal, real
        out[key] = (times[-1] - times[warm - 1]) / (len(times) - warm)
        print("distill_step_seconds", key, round(out[key], 3), flush=True)
        save(OUT, record)
        del student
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
    parser.add_argument("--parts", nargs="+", choices=list("abcdefghijkl"), default=["a", "b"])
    parser.add_argument("--sweep-lrs", type=float, nargs="+", default=[1e-3, 3e-4, 1e-4])
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    parser.add_argument(
        "--recipes", nargs="+", choices=["energy", "lrd"], default=["energy", "lrd"]
    )
    parser.add_argument("--attn", help="attention kernel for the energy student, e.g. eager")
    parser.add_argument("--drop-bos-row", action="store_true")
    parser.add_argument("--guard-zero-rows", action="store_true")
    parser.add_argument("--lrd-lr", type=float)
    parser.add_argument("--model", choices=list(MODELS), default="smollm2-360m")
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
    if "e" in args.parts:
        part_e(record, args.seeds)
    if "f" in args.parts:
        part_f(record, args.seeds)
    if "g" in args.parts:
        part_g(record)
    if "h" in args.parts:
        part_h(record, args.seeds, args.model)
    if "i" in args.parts:
        part_i(record, args.seeds, args.sweep_lrs)
    if "j" in args.parts:
        part_j(record, args.seeds)
    if "k" in args.parts:
        part_k(record)
    if "l" in args.parts:
        part_j(record, args.seeds, arms=("fp32_cayley",))


if __name__ == "__main__":
    main()
