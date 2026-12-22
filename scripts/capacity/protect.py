"""Plan items 1 and 2 for the SmolVLA action expert, on the capacity lab's cached observations.

Every arm keeps 15 softmax routes with a shared rank-69 query, refits the writer, and
recovers all cross-attention Q, K, V and O for 64 updates, in recovery orders 0 and 1:

  adjoint      final-action metric from uniform Rademacher probes: the study's best arm
  front        probes scaled by sqrt(w_t), w_t proportional to 2^(-t/10) over the 50 actions
  front_demo1  front, plus 0.1 x flow-matching loss on the recorded demonstrations
  front_demo2  front, plus 1.0 x the same demonstration loss
  multi        adjoint metric; recovery on 4 teacher draws per state (two antithetic pairs)
  front_multi  front metric with the 4 teacher draws

Selection rule, fixed before any test score is computed: among adjoint, front, front_demo1
and front_demo2, choose the lowest development error over the first 10 actions against the
demonstration, averaged over both orders and 16 development frames (episodes 20-27, at the
original and the later 85% frame). Test episodes are 8-19 and 32-49, as in the study.

Run from the lab work directory with the robot PYTHONPATH (lab.sh protect). Writes
next/protect_<arm>_<seed>.json per run and next/protect.json with paired comparisons.
"""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from action_fit import (
    CACHE,
    GATE,
    PILOT,
    ROOT,
    TEST,
    TRAIN,
    adapter,
    apply_rope,
    capture,
    count,
    cross,
    getbatch,
    model,
    simulate,
)
from action_kd import OFFSETS, metrics, read
from analyze import paired
from expert import make_student
from policy import trajectory
from substill.compression.recovery import profile_writer
from text_kd import save

from substill.compression.capacity import euler_adjoint_metric, route_spectrum

NEXT = Path("next")
DEV_LATE = Path("dev_late")
LATE = 197173  # noise offset of the study's later-frame check
DRAWS = [401000 + 1000 * j for j in range(4)]  # extra test noise for the distribution check
RANK = 69
ARMS = {
    "adjoint": {"metric": "uniform", "beta": 0.0, "multi": False},
    "front": {"metric": "front", "beta": 0.0, "multi": False},
    "front_demo1": {"metric": "front", "beta": 0.1, "multi": False},
    "front_demo2": {"metric": "front", "beta": 1.0, "multi": False},
    "multi": {"metric": "uniform", "beta": 0.0, "multi": True},
    "front_multi": {"metric": "front", "beta": 0.0, "multi": True},
}
CANDIDATES = ["adjoint", "front", "front_demo1", "front_demo2"]
SEEDS = [0, 1]


def action_weights(kind):
    w = torch.ones(50) if kind == "uniform" else 2.0 ** (-torch.arange(50.0) / 10)
    return w / w.mean()


def query_metric(m, kind):
    """Sum of g g^T at every cross-attention query output, as in the lab's sensitivity.py."""
    scale = action_weights(kind).sqrt()[:, None]
    gen = torch.Generator().manual_seed(95132)
    total = None
    for i in range(0, 8, 2):
        pad, kv, noise = getbatch(CACHE, TRAIN[i : i + 2], 0)
        with torch.no_grad():
            ref = trajectory(m, (pad, kv, noise))
        probe = torch.zeros_like(ref["out"])
        signs = torch.randint(2, probe[..., :6].shape, generator=gen).float() * 2 - 1
        probe[..., :6] = signs * scale

        def step(k, x, pad=pad, kv=kv):
            return m.denoise_step(pad, kv, x, torch.full((len(pad),), 1.0 - k * 0.1))

        sums, _ = euler_adjoint_metric(
            step, list(ref["x"]), probe, [a.q_proj for a in cross(m)], dt=-0.1
        )
        total = sums if total is None else [a + b for a, b in zip(total, sums, strict=True)]
    return total


@torch.no_grad()
def build(m, stats, tag):
    """Factor each query in its weighted metric at rank 69 and refit the writer."""
    b = getbatch(CACHE, TRAIN[:8], 0)
    pad = b[0]
    bank, _ = capture(m, b)
    attend = adapter(m)
    pack = []
    for a, layer, g in zip(cross(m), bank, stats, strict=True):
        x = layer["hidden"]
        batch, seq, _ = x.shape
        X = x.flatten(0, 1)
        G = g / len(X)
        G.diagonal().add_(0.1 * G.diagonal().mean())
        q = route_spectrum(a.q_proj.weight, X.T @ X / len(X), output_metric=G).factor(RANK)
        keys, values = (layer[k].unflatten(-1, (5, 64)) for k in ("key", "value"))
        mask = pad.repeat(10, 1)[:, None, :].expand(-1, seq, -1)
        pos = torch.arange(seq)[None, :].expand(batch, -1)
        query = apply_rope(q(x).unflatten(-1, (15, 64)), pos)
        z = attend(mask, batch, 64, query, keys, values).flatten(0, 1)
        ridge = 0.1 * float(z.square().sum(0).mean())
        w = profile_writer(z, layer["target"].flatten(0, 1), a.o_proj.weight.T, ridge)
        pack.append(
            {"first": q.weight.detach(), "second": q.expand.detach(), "writer": w.T.contiguous()}
        )
        layer.clear()
    torch.save(pack, ROOT / f"route_{tag}.pt")
    return pack


@torch.no_grad()
def multi_targets(m):
    """Teacher states and velocities for 4 draws per training state: e, -e, e', -e'."""
    xs, vs, outs = [], [], []
    for e in TRAIN:
        pad, kv, _ = getbatch(CACHE, [e] * 4, 0)
        first = getbatch(CACHE, [e], OFFSETS["train"])[2]
        second = torch.randn(1, 50, 32, generator=torch.Generator().manual_seed(523701 + e))
        r = trajectory(m, (pad, kv, torch.cat([first, -first, second, -second])))
        xs.append(r["x"])
        vs.append(r["v"])
        outs.append(r["out"])
    targets = {"x": torch.cat(xs, 1), "v": torch.cat(vs, 1), "out": torch.cat(outs)}
    # Draw 0 reuses the training noise, so it should replay the study's single targets.
    replay = float((targets["x"][:, ::4] - read("tv_train")["x"]).abs().max())
    assert replay < 1e-3, replay
    return targets, replay


def recorded(rows):
    """The 50 recorded actions after each (row, episode), standardized with episodes 0-7.

    Same proxy as the lab's behavior.py: the policy's own normalizer is not available.
    """
    root = Path("real")
    df = pq.read_table(
        root / "data/chunk-000/file-000.parquet", columns=["action", "episode_index"]
    )
    meta = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    actions = torch.tensor(df["action"].to_pylist())
    episode = df["episode_index"].to_pylist()
    cut = meta[7]["dataset_to_index"]
    mu = actions[:cut].mean(0)
    std = actions[:cut].std(0, correction=0).clamp_min(1e-6)
    out = []
    for row, ep in rows:
        assert episode[row] == episode[row + 49] == ep
        out.append((actions[row : row + 50] - mu) / std)
    return torch.stack(out)


def frames(path):
    return {r["episode"]: r["row"] for r in json.loads(Path(path).read_text())["examples"]}


@torch.no_grad()
def rollouts(m):
    def roll(cache, ids, offset):
        return torch.cat(
            [simulate(m, getbatch(cache, ids[i : i + 6], offset)) for i in range(0, len(ids), 6)]
        )

    return {
        "dev": torch.cat(
            [
                roll(CACHE, PILOT, OFFSETS["pilot"]),
                roll(CACHE, GATE, OFFSETS["gate"]),
                roll(DEV_LATE, PILOT + GATE, LATE),
            ]
        ),
        "test": roll(CACHE, TEST, OFFSETS["test"]),
        "late": roll(Path("late_cache"), TEST, LATE),
        "draws": torch.stack([roll(CACHE, TEST, o) for o in DRAWS]),
    }


def errors(pred, target):
    out = metrics(pred, target)
    d = (pred[..., :6] - target[..., :6]).double()
    out["prefix10"] = d[:, :10].square().mean((1, 2)).tolist()
    return out


def energy(s, t):
    """Per-episode unbiased energy distance between two sets of draws, [draws, episodes, ...]."""
    s, t = (z[..., :6].flatten(2).double().transpose(0, 1) for z in (s, t))
    n = s.shape[1]
    off = 1 - torch.eye(n, dtype=torch.double)
    cross_term = torch.cdist(s, t).mean((1, 2))
    within = [(torch.cdist(z, z) * off).sum((1, 2)) / (n * (n - 1)) for z in (s, t)]
    return (2 * cross_term - within[0] - within[1]).tolist()


def score(pred, ref):
    out = {}
    for split in ("dev", "test", "late"):
        out[split] = {"teacher": errors(pred[split], ref["teacher"][split])}
        if split in ref["demo"]:
            out[split]["demo"] = errors(pred[split], ref["demo"][split])
    draws = ref["teacher"]["draws"]
    out["draws"] = {
        "mse": (pred["draws"] - draws)[..., :6].double().square().mean((0, 2, 3)).tolist(),
        "energy": energy(pred["draws"], draws),
    }
    return out


def prepare():
    NEXT.mkdir(exist_ok=True)
    tic = time.monotonic()
    if not (NEXT / "dev_late.json").exists():
        code = (
            "import late_observation, robot_data, action_fit; "
            "late_observation.TEST = action_fit.PILOT + action_fit.GATE; "
            "robot_data.data_loader = late_observation.data_loader; robot_data.main()"
        )
        argv = ["--cache", str(DEV_LATE), "--out", str(NEXT / "dev_late.json"), "--threads", "8"]
        subprocess.run([sys.executable, "-c", code, *argv], check=True)
    torch.manual_seed(8)
    m = model()
    log = {}
    for kind in ("uniform", "front"):
        build(m, query_metric(m, kind), "p_" + kind)
        print("built", kind, round(time.monotonic() - tic, 1), flush=True)
    # The rebuilt uniform arm should be the study's adjoint arm.
    old, new = read("route_adjoint"), read("route_p_uniform")
    log["uniform_vs_study_adjoint"] = max(
        float((a["second"] @ a["first"] - b["second"] @ b["first"]).abs().max())
        for a, b in zip(old, new, strict=True)
    )
    targets, log["multi_replay_max"] = multi_targets(m)
    torch.save(targets, ROOT / "next_multi.pt")
    print("multi targets", round(time.monotonic() - tic, 1), flush=True)
    orig, late, dev_late = (
        frames("trials/observations.json"),
        frames("measurements/late_observations.json"),
        frames(NEXT / "dev_late.json"),
    )
    demo = {
        "train": recorded([(orig[e], e) for e in TRAIN]),
        "dev": recorded(
            [(orig[e], e) for e in PILOT + GATE] + [(dev_late[e], e) for e in PILOT + GATE]
        ),
        "test": recorded([(orig[e], e) for e in TEST]),
        "late": recorded([(late[e], e) for e in TEST]),
    }
    teacher = rollouts(m)
    log["teacher_test_replay_max"] = float((teacher["test"] - read("tv_test")["out"]).abs().max())
    assert log["teacher_test_replay_max"] < 1e-3
    torch.save({"teacher": teacher, "demo": demo}, ROOT / "next_reference.pt")
    log["teacher"] = {
        split: errors(teacher[split], demo[split]) for split in ("dev", "test", "late")
    }
    log["weights"] = {k: action_weights(k).tolist() for k in ("uniform", "front")}
    log["seconds"] = time.monotonic() - tic
    save(NEXT / "protect_prepare.json", log)


def train(m, opt, targets, seed, beta, demo, steps=64, peak=4.0e-6):
    """The lab's recovery loop, extended to multi-draw targets and a demonstration term."""
    n = targets["x"].shape[1]
    per = n // len(TRAIN)
    g = torch.Generator().manual_seed(90210 + seed)
    order = torch.cat([torch.randperm(10 * n, generator=g) for _ in range(3)]).view(-1, 2)
    dg = torch.Generator().manual_seed(77000 + seed)
    params = opt.param_groups[0]["params"]
    trace = []
    for i in range(steps):
        k, j = order[i] // n, order[i] % n
        pad, kv, _ = getbatch(CACHE, [TRAIN[int(e)] for e in j // per], OFFSETS["train"])
        lr = peak * (
            (i + 1) / 4 if i < 4 else 0.5 + 0.5 * math.cos(math.pi * (i - 4) / (steps - 4))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        t = (1 - k.double() * 0.1).float()
        err = (m.denoise_step(pad, kv, targets["x"][k, j], t) - targets["v"][k, j]).square()
        loss = err[..., :6].mean() + 0.1 * err[..., 6:].mean()
        demo_loss = 0.0
        if beta:
            e = torch.randint(len(TRAIN), (2,), generator=dg)
            dpad, dkv, _ = getbatch(CACHE, [TRAIN[int(a)] for a in e], OFFSETS["train"])
            # SmolVLA's flow-matching time: Beta(1.5, 1) by inverse CDF, then scaled.
            tau = torch.rand(2, generator=dg) ** (2 / 3) * 0.999 + 0.001
            noise = torch.randn(2, 50, 32, generator=dg)
            act = torch.zeros(2, 50, 32)
            act[..., :6] = demo[e]
            xt = tau[:, None, None] * noise + (1 - tau[:, None, None]) * act
            vhat = m.denoise_step(dpad, dkv, xt, tau)
            demo_loss = (vhat - (noise - act))[..., :6].square().mean()
            loss = loss + beta * demo_loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        trace.append([i + 1, lr, float(loss.detach()), float(demo_loss), float(norm)])
    opt.zero_grad(set_to_none=True)
    return trace


def run(arm, seed):
    cfg = ARMS[arm]
    torch.manual_seed(8)
    m = make_student("p_" + cfg["metric"])
    for a in cross(m):
        a.requires_grad_(True)
    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=4.0e-6, weight_decay=0.01, fused=True)
    targets = read("next_multi") if cfg["multi"] else read("tv_train")
    ref = read("next_reference")
    tic = time.monotonic()
    trace = train(m, opt, targets, seed, cfg["beta"], ref["demo"]["train"])
    seconds = time.monotonic() - tic
    m.requires_grad_(False).eval()
    out = {
        "arm": arm,
        "seed": seed,
        **cfg,
        "parameters": count(m),
        "learned": sum(p.numel() for p in params),
        "train_seconds": seconds,
        "trace": trace,
        "scores": score(rollouts(m), ref),
    }
    save(NEXT / f"protect_{arm}_{seed}.json", out)
    print("done", arm, seed, round(time.monotonic() - tic, 1), flush=True)


def mean(x):
    return sum(x) / len(x)


def difference(a, b, draws=20000):
    """Mean of b - a over paired units with a percentile bootstrap interval."""
    d = torch.tensor(b, dtype=torch.double) - torch.tensor(a, dtype=torch.double)
    ids = torch.randint(len(d), (draws, len(d)), generator=torch.Generator().manual_seed(14319))
    boot = d[ids].mean(1)
    return {
        "difference": float(d.mean()),
        "ci": torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=torch.double)).tolist(),
        "wins": int((d < 0).sum()),
        "units": len(d),
    }


def report():
    runs = {
        (a, s): json.loads((NEXT / f"protect_{a}_{s}.json").read_text())["scores"]
        for a in ARMS
        for s in SEEDS
    }

    def dev_score(arm):
        return mean([mean(runs[arm, s]["dev"]["demo"]["prefix10"]) for s in SEEDS])

    chosen = min(CANDIDATES, key=dev_score)

    def pick(r, path):
        for key in path:
            r = r[key]
        return r

    endpoints = {
        "test_teacher_mse": ("test", "teacher", "mse"),
        "test_teacher_first": ("test", "teacher", "first"),
        "test_teacher_prefix10": ("test", "teacher", "prefix10"),
        "test_demo_mse": ("test", "demo", "mse"),
        "test_demo_first": ("test", "demo", "first"),
        "test_demo_prefix10": ("test", "demo", "prefix10"),
        "late_teacher_mse": ("late", "teacher", "mse"),
        "late_demo_mse": ("late", "demo", "mse"),
        "late_demo_first": ("late", "demo", "first"),
        "late_demo_prefix10": ("late", "demo", "prefix10"),
        "draws_mse": ("draws", "mse"),
        "draws_energy": ("draws", "energy"),
        "dev_demo_prefix10": ("dev", "demo", "prefix10"),
        "dev_teacher_mse": ("dev", "teacher", "mse"),
    }
    pairs = [(a, "adjoint") for a in ARMS if a != "adjoint"] + [("front_multi", "front")]
    # Energy distance can be negative, so it is compared by paired difference, not by ratio.
    compare = {name: difference if name == "draws_energy" else paired for name in endpoints}
    comparisons = {}
    for cand, ctrl in pairs:
        for name, path in endpoints.items():
            for s in SEEDS:
                key = f"{cand}_over_{ctrl}/{name}/order{s}"
                comparisons[key] = compare[name](
                    pick(runs[ctrl, s], path), pick(runs[cand, s], path)
                )
            both = [
                [mean(v) for v in zip(*(pick(runs[arm, s], path) for s in SEEDS), strict=True)]
                for arm in (ctrl, cand)
            ]
            comparisons[f"{cand}_over_{ctrl}/{name}/orders_mean"] = compare[name](*both)
    summary = {
        arm: {
            name: mean([mean(pick(runs[arm, s], path)) for s in SEEDS])
            for name, path in endpoints.items()
        }
        for arm in ARMS
    }
    save(
        NEXT / "protect.json",
        {
            "rule": "lowest dev first-10-action MSE to demonstration among "
            + ", ".join(CANDIDATES),
            "dev_scores": {a: dev_score(a) for a in CANDIDATES},
            "chosen": chosen,
            "summary": summary,
            "comparisons": comparisons,
        },
    )
    print("chosen", chosen, json.dumps(summary, indent=1), flush=True)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage == "run":
        run(sys.argv[2], int(sys.argv[3]))
        return
    if stage in ("all", "prepare"):
        prepare()
    if stage in ("all", "runs"):
        env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        jobs = [(a, s) for s in SEEDS for a in ARMS]
        live = []
        while jobs or live:
            while jobs and len(live) < 6:
                a, s = jobs.pop(0)
                cmd = [sys.executable, __file__, "run", a, str(s)]
                live.append(subprocess.Popen(cmd, env=env))
            time.sleep(5)
            for p in [p for p in live if p.poll() is not None]:
                live.remove(p)
                if p.returncode:
                    raise RuntimeError(f"{p.args} failed with {p.returncode}")
    if stage in ("all", "report"):
        report()


if __name__ == "__main__":
    main()
