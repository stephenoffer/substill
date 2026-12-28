"""Plan item 5: a SmolVLA at least 25% smaller, validated against the full policy offline.

Steps, all on one GPU from the lab work directory (lab.sh vlaenv vla):

1. Dead weight. The policy reads only the vision-language model's key/value cache, so the
   language-model head and the last text layer's MLP never affect an action. Remove them and
   check that sampled actions are unchanged.
2. Width. Halve the MLP of every remaining text layer, every action-expert layer and every
   vision-encoder layer. Units are kept by output energy E[a_j^2] * ||W_down[:, j]||^2 on
   calibration frames, and the down-projection is refitted by ridge least squares toward the
   kept columns (substill's absorbed initialization, applied per MLP).
3. Recovery, in two stages on 768 frames from the 12 training episodes (`STAGES`): first the
   vision-language model alone, trained to match the teacher's prefix keys and values; then
   the action expert alone, trained to the teacher's velocity at the teacher's own denoising
   states, with four antithetic noise draws per frame (plan item 2).

Arms: dead weight only; halved with energy selection, before and after recovery; halved with
random selection, no refit, and recovery (the initialization control); recovery on one draw
per frame instead of four. Every arm is scored against the full teacher on the same 30
held-out episodes (original and later frames) with the same noise, and against the recorded
demonstrations. Writes next/vla.json.
"""

import json
import math
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from action_fit import GATE, PILOT, TEST, TRAIN
from lerobot.policies.common.vla_utils import make_att_2d_masks, resize_with_pad
from policy import trajectory
from robot_data import frame
from smolvla_probe import load
from text_kd import save
from torch import nn

from substill.compression.exchange import exchange_units
from substill.compression.mlp_width import (
    GramRecorder,
    energy_units,
    narrow_mlp,
    refit_writer,
)

NEXT = Path("next")
DEV = torch.device("cuda")
ROOT = Path("real")
FRAMES_PER_EPISODE = 16
DRAWS = 4
STEPS = 800
BATCH = 4
PEAK = 2e-5
KV_WEIGHT = 1.0
OFFSETS = {"pilot": 12000, "gate": 13000, "test": 15601, "late": 197173}


class Unused(nn.Module):
    """Stands in for a module the policy never calls, and fails loudly if it ever is."""

    def forward(self, *args, **kwargs):
        raise RuntimeError("this module was removed as unused by the action policy")


class Observations:
    """Camera frames, normalized state and recorded actions for any dataset row.

    Same preprocessing and statistics (training episodes 0-7) as the lab's robot_data.py.
    """

    def __init__(self):
        tab = pq.read_table(ROOT / "data/chunk-000/file-000.parquet")
        self.meta = pq.read_table(ROOT / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
        self.prompt = (
            pq.read_table(ROOT / "meta/tasks.parquet")["__index_level_0__"][0].as_py() + "\n"
        )
        self.states = torch.tensor(tab["observation.state"].to_pylist())
        self.actions = torch.tensor(tab["action"].to_pylist())
        self.time = tab["timestamp"].to_pylist()
        self.episode = tab["episode_index"].to_pylist()
        cut = self.meta[7]["dataset_to_index"]
        stat = lambda x: (x[:cut].mean(0), x[:cut].std(0, correction=0).clamp_min(1e-6))  # noqa: E731
        self.state_stat, self.action_stat = stat(self.states), stat(self.actions)

    def rows(self, episode, count):
        """``count`` rows spread evenly over an episode, each with 50 recorded actions after it."""
        m = self.meta[episode]
        span = m["length"] - 50
        return [m["dataset_from_index"] + int(span * (i + 0.5) / count) for i in range(count)]

    def get(self, episode, row):
        assert self.episode[row] == self.episode[row + 49] == episode
        m = self.meta[episode]
        pics = []
        for cam in ("top", "wrist"):
            key = "videos/observation.images." + cam
            f = round((m[key + "/from_timestamp"] + self.time[row]) * 30)
            pic = frame(ROOT / key / "chunk-000/file-000.mp4", f)[None].float() / 255
            pics.append((resize_with_pad(pic, 512, 512, pad_value=0) * 2 - 1)[0].half())
        state = torch.zeros(32)
        state[:6] = (self.states[row] - self.state_stat[0]) / self.state_stat[1]
        demo = (self.actions[row : row + 50] - self.action_stat[0]) / self.action_stat[1]
        return {"images": pics, "state": state, "demo": demo, "episode": episode, "row": row}


def load_policy():
    return load(Path("data")).to(DEV).requires_grad_(False).eval()


def inputs(m, obs):
    b = len(obs)
    words = m.vlm_with_expert.processor.tokenizer(
        obs[0]["prompt"],
        return_tensors="pt",
        padding="max_length",
        max_length=48,
        truncation=True,
    )
    images = [torch.stack([o["images"][c] for o in obs]).float().to(DEV) for c in (0, 1)]
    masks = [torch.ones(b, dtype=torch.bool, device=DEV) for _ in images]
    ids = words.input_ids.expand(b, -1).to(DEV)
    att = words.attention_mask.bool().expand(b, -1).to(DEV)
    state = torch.stack([o["state"] for o in obs]).to(DEV)
    return images, masks, ids, att, state


def prefix(m, inp):
    out, pad, support = m.embed_prefix(*inp)
    _, kv = m.vlm_with_expert.forward(
        attention_mask=make_att_2d_masks(pad, support),
        position_ids=pad.cumsum(1) - 1,
        past_key_values=None,
        inputs_embeds=[out, None],
        use_cache=True,
    )
    return pad, kv


def noise_for(obs, offset):
    return torch.cat(
        [
            torch.randn(
                1, 50, 32, generator=torch.Generator().manual_seed(701 + o["episode"] + offset)
            )
            for o in obs
        ]
    ).to(DEV)


@torch.no_grad()
def actions(m, obs, offset, batch=8):
    out = []
    for i in range(0, len(obs), batch):
        part = obs[i : i + batch]
        pad, kv = prefix(m, inputs(m, part))
        out.append(trajectory(m, (pad, kv, noise_for(part, offset)))["out"].cpu())
    return torch.cat(out)


# -- compression ---------------------------------------------------------------------------
def text_layers(m):
    return m.vlm_with_expert.get_vlm_model().text_model.layers


def mlps(m):
    """(name, module, writer attribute) for every MLP that is halved."""
    out = [(f"text.{i}", layer.mlp, "down_proj") for i, layer in enumerate(text_layers(m)[:-1])]
    out += [
        (f"expert.{i}", layer.mlp, "down_proj")
        for i, layer in enumerate(m.vlm_with_expert.lm_expert.layers)
    ]
    vision = m.vlm_with_expert.get_vlm_model().vision_model.encoder.layers
    out += [(f"vision.{i}", layer.mlp, "fc2") for i, layer in enumerate(vision)]
    return out


def remove_dead(m):
    """Drop the LM head and the last text layer's MLP: no action depends on either."""
    m.vlm_with_expert.vlm.lm_head = Unused()
    mlp = text_layers(m)[-1].mlp
    d, w = mlp.down_proj.out_features, mlp.gate_proj.in_features
    mlp.gate_proj = nn.Linear(w, 0, bias=False).to(DEV)
    mlp.up_proj = nn.Linear(w, 0, bias=False).to(DEV)
    mlp.down_proj = nn.Linear(0, d, bias=False).to(DEV)
    return m


@torch.no_grad()
def calibrate(m, obs, keep_fraction=0.5, ridge=0.01):
    """Energy-ranked units and refitted writers for every MLP, from one calibration pass."""
    return choose(*record_grams(m, obs), keep_fraction, ridge)


@torch.no_grad()
def record_grams(m, obs):
    """Each MLP's (name, writer) and its input Gram matrix, from one pass of teacher activations.

    Text-layer statistics count only real (unpadded) prefix positions.
    """
    sites = mlps(m)
    writers = [getattr(mod, attr) for _, mod, attr in sites]
    text = {id(w) for (n, _, _), w in zip(sites, writers, strict=True) if n.startswith("text.")}
    mask = {"pad": None}

    def select(module, a):
        return a[mask["pad"]] if id(module) in text and mask["pad"] is not None else a

    with GramRecorder(writers, select) as rec:
        for i in range(0, len(obs), 8):
            part = obs[i : i + 8]
            out, pad, support = m.embed_prefix(*inputs(m, part))
            mask["pad"] = pad
            _, kv = m.vlm_with_expert.forward(
                attention_mask=make_att_2d_masks(pad, support),
                position_ids=pad.cumsum(1) - 1,
                past_key_values=None,
                inputs_embeds=[out, None],
                use_cache=True,
            )
            mask["pad"] = None
            trajectory(m, (pad, kv, noise_for(part, 7)))
    return [(n, w) for (n, _, _), w in zip(sites, writers, strict=True)], rec.gram


@torch.no_grad()
def choose(writers, grams, keep_fraction, ridge, select="energy"):
    """Kept units and refitted writers for every MLP.

    ``select``: ``energy`` ranks units by output energy and refits with ``refit_writer``;
    ``obs`` ranks them by the cost of deleting each with the rest free to compensate
    (``exchange_units`` on the shrunk Gram) and refits jointly; ``swaps`` adds three rounds
    of exchanges after ``obs``. ``greedy`` drops units a block at a time, updating the costs
    after each block, and ``gswaps`` adds the three rounds of exchanges after it.
    """
    keep, fits = {}, {}
    for (name, w), g in zip(writers, grams, strict=True):
        k = round(keep_fraction * w.in_features)
        if select == "energy":
            units = energy_units(g, w.weight, k)
            keep[name], fits[name] = units, refit_writer(g, w.weight, units, ridge)
            continue
        rounds = {"obs": 0, "swaps": 3, "greedy": 0, "gswaps": 3}[select]
        initial = "greedy" if select in ("greedy", "gswaps") else "obs"
        r = exchange_units(
            g, w.weight, k, initial=initial, damping="shrinkage", ridge=ridge, rounds=rounds
        )
        keep[name], fits[name] = r.units, r.writer
    return keep, fits


def narrow(m, keep, fits=None):
    """Keep the given units of every MLP; refitted writers if given, else the kept columns."""
    for name, mod, _ in mlps(m):
        narrow_mlp(mod, keep[name], None if fits is None else fits[name])
    return m


def count(m):
    return sum(p.numel() for p in m.parameters())


# -- recovery ------------------------------------------------------------------------------
@torch.no_grad()
def teacher_targets(teacher, obs):
    """Teacher states and velocities on DRAWS noise draws per frame: e, -e, e', -e'."""
    xs, vs = [], []
    for i in range(0, len(obs), 8):
        part = obs[i : i + 8]
        pad, kv = prefix(teacher, inputs(teacher, part))
        a, b = noise_for(part, 11000), noise_for(part, 523000)
        draws = [trajectory(teacher, (pad, kv, z)) for z in (a, -a, b, -b)][:DRAWS]
        xs.append(torch.stack([d["x"] for d in draws], 2).cpu())
        vs.append(torch.stack([d["v"] for d in draws], 2).cpu())
    return torch.cat(xs, 1), torch.cat(vs, 1)  # [10 steps, frames, draws, 50, 32]


def kv_loss(student_kv, teacher_kv, pad):
    total = 0.0
    for s, t in zip(student_kv.layers, teacher_kv.layers, strict=True):
        for a, b in ((s.keys, t.keys), (s.values, t.values)):
            valid = pad[:, None, :, None]
            err = ((a - b) * valid).square().sum() / (b * valid).square().sum().clamp_min(1e-12)
            total = total + err
    return total / (2 * len(student_kv.layers))


def recover(
    student,
    teacher,
    obs,
    targets,
    draws,
    seed,
    dev_obs,
    dev_ref,
    steps=STEPS,
    peak=PEAK,
    kv_weight=KV_WEIGHT,
    scope="all",
    every=200,
    velocity_weight=1.0,
):
    """Velocity matching at the teacher's denoising states plus a prefix key/value match."""
    student.requires_grad_(False)
    vlm = student.vlm_with_expert.vlm
    if scope == "all":
        student.requires_grad_(True)
    elif scope == "vlm":  # vision, connector and text: trained through the key/value cache
        vlm.requires_grad_(True)
    elif scope == "expert":  # everything the cache feeds
        student.requires_grad_(True)
        vlm.requires_grad_(False)
    else:  # only the narrowed MLPs
        for _, mod, _ in mlps(student):
            mod.requires_grad_(True)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=peak, weight_decay=0.0, fused=True)
    x_all, v_all = targets
    gen = torch.Generator().manual_seed(4000 + seed)
    trace, dev_curve = [], []
    torch.backends.cuda.matmul.allow_tf32 = True

    def dev_mse():
        return mean(errors(actions(student, dev_obs, OFFSETS["pilot"]), dev_ref)["mse"])

    if every:
        dev_curve.append([0, dev_mse()])
    for i in range(steps):
        lr = peak * min(1.0, (i + 1) / 40) * 0.5 * (1 + math.cos(math.pi * i / steps))
        opt.param_groups[0]["lr"] = lr
        j = torch.randint(len(obs), (BATCH,), generator=gen)
        d = torch.randint(draws, (BATCH,), generator=gen)
        k = torch.randint(10, (BATCH,), generator=gen)
        part = [obs[int(n)] for n in j]
        inp = inputs(student, part)
        with torch.no_grad():
            _, kv_t = prefix(teacher, inp)
        pad, kv_s = prefix(student, inp)
        feature = kv_loss(kv_s, kv_t, pad)
        velocity = torch.zeros((), device=DEV)
        if velocity_weight:
            x, v = x_all[k, j, d].to(DEV), v_all[k, j, d].to(DEV)
            t = (1 - k.double() * 0.1).float().to(DEV)
            err = (student.denoise_step(pad, kv_s, x, t) - v).square()
            velocity = err[..., :6].mean() + 0.1 * err[..., 6:].mean()
        loss = velocity_weight * velocity + kv_weight * feature
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        trace.append([i, lr, float(velocity), float(feature), float(norm)])
        if every and (i + 1) % every == 0:
            dev_curve.append([i + 1, dev_mse()])
            print(
                "step",
                i + 1,
                "velocity",
                round(float(velocity), 5),
                "feature",
                round(float(feature), 5),
                "dev mse",
                dev_curve[-1][1],
                flush=True,
            )
    torch.backends.cuda.matmul.allow_tf32 = False
    student.requires_grad_(False)
    opt.zero_grad(set_to_none=True)
    return trace, dev_curve


def mean(x):
    return sum(x) / len(x)


# -- evaluation ----------------------------------------------------------------------------
def errors(pred, target):
    d = (pred[..., :6] - target[..., :6]).double()
    return {
        "mse": d.square().mean((1, 2)).tolist(),
        "first": d[:, 0].square().mean(-1).tolist(),
        "prefix10": d[:, :10].square().mean((1, 2)).tolist(),
        "max": d.abs().amax((1, 2)).tolist(),
    }


def latency(m, obs, device, runs):
    m = m.to(device)
    inp = [
        t.to(device) if torch.is_tensor(t) else [u.to(device) for u in t]
        for t in inputs(m, obs[:1])
    ]
    noise = noise_for(obs[:1], 1).to(device)

    def once():
        with torch.no_grad():
            pad, kv = prefix(m, inp)
            trajectory(m, (pad, kv, noise))
        if device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(2):
        once()
    times = []
    for _ in range(runs):
        tic = time.perf_counter()
        once()
        times.append(time.perf_counter() - tic)
    times.sort()
    return {"median": times[len(times) // 2], "all": times}


STAGES = (("vlm", 600, 5e-6, 1.0, 0.0), ("expert", 1000, 5e-6, 0.0, 1.0))


def frame_sets(data):
    observations = json.loads(Path("trials/observations.json").read_text())["examples"]
    late = {
        r["episode"]: r["row"]
        for r in json.loads(Path("measurements/late_observations.json").read_text())["examples"]
    }

    def take(pairs):
        out = [data.get(e, r) for e, r in pairs]
        for o in out:
            o["prompt"] = data.prompt
        return out

    return {
        "train": take([(e, r) for e in TRAIN for r in data.rows(e, 4 * FRAMES_PER_EPISODE)]),
        "dev": take([(e, r) for e in PILOT + GATE for r in data.rows(e, 4)]),
        "test": take([(e, observations[e]["row"]) for e in TEST]),
        "late": take([(e, late[e]) for e in TEST]),
    }


def main(arms):
    """arms: any of base (dead weight, halved before training, latency), multi, single, random."""
    NEXT.mkdir(exist_ok=True)
    tic = time.monotonic()
    frames = frame_sets(Observations())
    train, dev = frames["train"], frames["dev"]
    print(
        "frames", {k: len(v) for k, v in frames.items()}, round(time.monotonic() - tic), flush=True
    )
    teacher = load_policy()
    sets = {"test": OFFSETS["test"], "late": OFFSETS["late"]}
    ref = {s: actions(teacher, frames[s], off) for s, off in sets.items()}
    ref["dev"] = actions(teacher, dev, OFFSETS["pilot"])
    demo = {s: torch.stack([o["demo"] for o in frames[s]]) for s in sets}
    record = {
        "teacher_parameters": count(teacher),
        "stages": STAGES,
        "arms": {},
        "frames": {k: [[o["episode"], o["row"]] for o in v] for k, v in frames.items()},
        "teacher_vs_demo": {s: errors(ref[s], demo[s]) for s in sets},
    }

    def score(name, m, extra=None):
        out = {"parameters": count(m), **(extra or {})}
        for s, off in sets.items():
            pred = actions(m, frames[s], off)
            out[s] = {"teacher": errors(pred, ref[s]), "demo": errors(pred, demo[s])}
        record["arms"][name] = out
        print(
            name,
            out["parameters"],
            "test mse",
            mean(out["test"]["teacher"]["mse"]),
            "late mse",
            mean(out["late"]["teacher"]["mse"]),
            flush=True,
        )
        save(NEXT / "vla.json", record)

    writers, grams = record_grams(remove_dead(load_policy()), train[::2])
    keep, fits = choose(writers, grams, 0.5, 0.01)
    # experiments/exchange: units chosen by exchanges on the shrunk Gram, ridge 0.01
    swap_keep, swap_fits = (
        choose(writers, grams, 0.5, 0.01, "swaps") if "multi-swaps" in arms else (None, None)
    )
    del writers, grams

    def student(kind):
        m = remove_dead(load_policy())
        if kind == "random":
            g = torch.Generator().manual_seed(5)
            rand = {
                n: torch.randperm(2 * len(u), generator=g)[: len(u)].sort().values
                for n, u in keep.items()
            }
            return narrow(m, rand)
        if kind == "swaps":
            return narrow(m, swap_keep, swap_fits)
        return narrow(m, keep, fits if kind == "refit" else None)

    if "base" in arms:
        dead = remove_dead(load_policy())
        diff = max(
            float((actions(dead, frames[s], off) - ref[s]).abs().max()) for s, off in sets.items()
        )
        record["dead_weight_max_action_change"] = diff
        score("dead_weight_removed", dead, {"removed": count(teacher) - count(dead)})
        assert diff < 1e-5, diff
        del dead
        score("halved_energy_no_refit", student("plain"))
        halved = student("refit")
        score("halved_energy_refit", halved)
        # Latency depends on the architecture, not the weights: the refitted model stands in
        # for every halved arm.
        record["latency"] = {}
        for label, m in (("teacher", teacher), ("halved", halved)):
            record["latency"][label] = {"gpu": latency(m, frames["test"], DEV, 20)}
        save(NEXT / "vla.json", record)

    recovery = {
        "multi": ("refit", DRAWS),
        "single": ("refit", 1),
        "random": ("random", DRAWS),
        "multi-swaps": ("swaps", DRAWS),
    }
    chosen = [a for a in arms if a in recovery]
    if chosen:
        targets = teacher_targets(teacher, train)
        torch.cuda.empty_cache()
    for arm in chosen:
        kind, draws = recovery[arm]
        m = student(kind)
        t0 = time.monotonic()
        curves = []
        for scope, steps, peak, kv_w, vel_w in STAGES:
            _, curve = recover(
                m,
                teacher,
                train,
                targets,
                draws,
                0,
                dev,
                ref["dev"],
                steps=steps,
                peak=peak,
                kv_weight=kv_w,
                scope=scope,
                every=200,
                velocity_weight=vel_w,
            )
            curves.append(curve)
        score(f"recovered_{arm}", m, {"train_seconds": time.monotonic() - t0, "dev_curves": curves})
        del m
        torch.cuda.empty_cache()

    if "base" in arms:  # CPU latency last: it moves both models off the GPU
        torch.set_num_threads(8)
        for label, m in (("teacher", teacher), ("halved", halved)):
            record["latency"][label]["cpu"] = latency(m, frames["test"], torch.device("cpu"), 5)
    record["seconds"] = time.monotonic() - tic
    save(NEXT / "vla.json", record)


def diagnose():
    """Short recoveries from one refitted start, varying one thing at a time."""
    NEXT.mkdir(exist_ok=True)
    data = Observations()

    def take(pairs):
        out = [data.get(e, r) for e, r in pairs]
        for o in out:
            o["prompt"] = data.prompt
        return out

    train = take([(e, r) for e in TRAIN for r in data.rows(e, 4 * FRAMES_PER_EPISODE)])
    dev = take([(e, r) for e in PILOT + GATE for r in data.rows(e, 4)])
    teacher = load_policy()
    dev_ref = actions(teacher, dev, OFFSETS["pilot"])
    print("diagnose frames", len(train), len(dev), flush=True)
    keep, fits = calibrate(remove_dead(load_policy()), train[::2])
    targets = teacher_targets(teacher, train)
    out = {}
    plans = {
        # stage list: (scope, steps, peak lr, kv weight, velocity weight)
        "staged_kv_then_velocity": [("vlm", 400, 5e-6, 1.0, 0.0), ("expert", 400, 5e-6, 0.0, 1.0)],
        "joint_lr5e-6": [("all", 800, 5e-6, 1.0, 1.0)],
        "vlm_kv_only": [("vlm", 400, 5e-6, 1.0, 0.0)],
        "expert_velocity_only": [("expert", 400, 5e-6, 0.0, 1.0)],
    }
    for name, stages in plans.items():
        m = narrow(remove_dead(load_policy()), keep, fits)
        tic = time.monotonic()
        curves, traces = [], []
        for scope, steps, peak, kv_w, vel_w in stages:
            trace, curve = recover(
                m,
                teacher,
                train,
                targets,
                DRAWS,
                0,
                dev,
                dev_ref,
                steps=steps,
                peak=peak,
                kv_weight=kv_w,
                scope=scope,
                every=100,
                velocity_weight=vel_w,
            )
            curves.append(curve)
            traces.append(trace[::10])
        out[name] = {
            "stages": stages,
            "dev_curves": curves,
            "trace": traces,
            "seconds": time.monotonic() - tic,
        }
        print(name, curves, round(out[name]["seconds"]), flush=True)
        save(NEXT / "vla_diagnose.json", out)
        del m
        torch.cuda.empty_cache()


SWEEP_KEEP = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)


def sweep():
    """No training: narrow every MLP at each keep fraction, with and without the refit, and
    score against the full policy on the test and later frames. Writes next/vla_sweep.json."""
    NEXT.mkdir(exist_ok=True)
    frames = frame_sets(Observations())
    teacher = load_policy()
    sets = {"test": OFFSETS["test"], "late": OFFSETS["late"]}
    ref = {s: actions(teacher, frames[s], off) for s, off in sets.items()}
    demo = {s: torch.stack([o["demo"] for o in frames[s]]) for s in sets}
    record = {
        "teacher_parameters": count(teacher),
        "teacher_vs_demo": {s: mean(errors(ref[s], demo[s])["mse"]) for s in sets},
        "runs": [],
    }
    for keep in SWEEP_KEEP:
        units, fits = calibrate(remove_dead(load_policy()), frames["train"][::2], keep)
        for refit in (True, False):
            m = narrow(remove_dead(load_policy()), units, fits if refit else None)
            run = {"keep": keep, "refit": refit, "parameters": count(m)}
            for s, off in sets.items():
                run[s] = mean(errors(actions(m, frames[s], off), ref[s])["mse"])
            record["runs"].append(run)
            print(run, flush=True)
            save(NEXT / "vla_sweep.json", record)
            del m
            torch.cuda.empty_cache()


SELECT_ARMS = (("energy", 0.01), ("energy", 0.1), ("obs", 0.2), ("swaps", 0.2))
SELECT_EXTRA = (("obs", 0.01), ("swaps", 0.01))  # added after the first results
GREEDY_ARMS = (("energy", 0.01), ("swaps", 0.01), ("greedy", 0.01), ("gswaps", 0.01))


def selection(arms=SELECT_ARMS, out="vla_select.json", calibration=slice(0, None, 2)):
    """No training: halve every MLP with each unit selection in ``arms`` and score against
    the full policy, per episode. Calibrates on ``train[calibration]``. Writes ``next/<out>``."""
    NEXT.mkdir(exist_ok=True)
    frames = frame_sets(Observations())
    teacher = load_policy()
    sets = {"test": OFFSETS["test"], "late": OFFSETS["late"]}
    ref = {s: actions(teacher, frames[s], off) for s, off in sets.items()}
    record = {"teacher_parameters": count(teacher), "keep": 0.5, "runs": []}
    writers, grams = record_grams(remove_dead(load_policy()), frames["train"][calibration])
    for select, ridge in arms:
        tic = time.monotonic()
        keep, fits = choose(writers, grams, 0.5, ridge, select)
        run = {"select": select, "ridge": ridge, "fit_seconds": time.monotonic() - tic}
        m = narrow(remove_dead(load_policy()), keep, fits)
        run["parameters"] = count(m)
        for s, off in sets.items():
            run[s] = errors(actions(m, frames[s], off), ref[s])
        record["runs"].append(run)
        print(select, ridge, {s: mean(run[s]["mse"]) for s in sets}, flush=True)
        save(NEXT / out, record)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    import sys

    stages = (
        ["diagnose"],
        ["sweep"],
        ["select"],
        ["select-extra"],
        ["select-confirm"],
        ["select-greedy"],
    )
    if sys.argv[1:] in stages:
        {
            "diagnose": diagnose,
            "sweep": sweep,
            "select": selection,
            "select-extra": lambda: selection(SELECT_EXTRA, "vla_select_extra.json"),
            # The other half of the training frames, for the confirmation rule.
            "select-confirm": lambda: selection(
                (("energy", 0.01), ("swaps", 0.01), ("obs", 0.01)),
                "vla_select_confirm.json",
                slice(1, None, 2),
            ),
            # Round 5 (experiments/exchange/README.md): elimination, on both halves.
            "select-greedy": lambda: [
                selection(GREEDY_ARMS, f"vla_select_greedy_{half}.json", calibration)
                for half, calibration in (("a", slice(0, None, 2)), ("b", slice(1, None, 2)))
            ],
        }[sys.argv[1]]()
    else:
        main(sys.argv[1:] or ["base", "multi"])
