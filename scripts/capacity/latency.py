"""Plan item 5, measurement part: batch-one CPU latency of the SmolVLA action-expert variants.

Times the ten-step action sampler from a cached vision-language prefix for the full
15-head teacher, the ten-head inherited student and the 15-route rank-69 student, at one
and four threads, interleaving variants to share drift. Also times the prefix itself
(images, instruction and state through the vision-language model), which every variant
pays unchanged, to show what share of a control step the expert is. No GPU and no robot.

Run from the lab work directory with the robot PYTHONPATH (lab.sh latency).
Writes next/latency.json.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from action_fit import TEST, cross, getbatch, install, model, simulate, slim
from action_kd import OFFSETS, read
from lerobot.policies.common.vla_utils import make_att_2d_masks, resize_with_pad
from robot_data import frame
from smolvla_probe import load
from text_kd import save

from substill.compression.capacity import SharedQuery

NEXT = Path("next")
RUNS = 20


def variants():
    inherit = model()
    pack = read("action")
    slim(inherit, pack)
    install(inherit, pack, "inherit")
    route = model()
    with torch.no_grad():
        for a, d in zip(cross(route), read("route_p_uniform"), strict=True):
            a.q_proj = SharedQuery(d["first"], d["second"])
            a.o_proj.weight.copy_(d["writer"])
    return {"teacher_15_heads": model(), "inherited_10_heads": inherit, "routes_rank69": route}


def prefix_inputs(m, episode):
    """The cached observation for one episode, rebuilt from video as robot_data.py does."""
    example = json.loads(Path("trials/observations.json").read_text())["examples"][episode]
    assert example["episode"] == episode
    root = Path("real/videos")
    pics = [
        frame(root / f"observation.images.{cam}/chunk-000/file-000.mp4", f)
        for cam, f in zip(["top", "wrist"], example["frames"], strict=True)
    ]
    images = [resize_with_pad(p[None].float() / 255, 512, 512, pad_value=0) * 2 - 1 for p in pics]
    words = m.vlm_with_expert.processor.tokenizer(
        example["prompt"], return_tensors="pt", padding="max_length", max_length=48, truncation=True
    )
    state = torch.zeros(1, 32)
    state[0, :6] = torch.tensor(example["state"])
    mask = [torch.ones(1, dtype=torch.bool) for _ in images]
    return [images, mask, words.input_ids, words.attention_mask.bool(), state]


@torch.no_grad()
def prefix_seconds(inputs_of, threads):
    m = load(Path("data")).requires_grad_(False).eval()
    inputs = inputs_of(m)

    def once():
        out, pad, support = m.embed_prefix(*inputs)
        m.vlm_with_expert.forward(
            attention_mask=make_att_2d_masks(pad, support),
            position_ids=pad.cumsum(1) - 1,
            past_key_values=None,
            inputs_embeds=[out, None],
            use_cache=True,
        )

    torch.set_num_threads(threads)
    for _ in range(2):
        once()
    times = []
    for _ in range(RUNS // 2):
        tic = time.perf_counter()
        once()
        times.append(time.perf_counter() - tic)
    return times


@torch.no_grad()
def main():
    NEXT.mkdir(exist_ok=True)
    models = variants()
    batch = getbatch(Path("robot_cache"), [TEST[0]], OFFSETS["test"])
    out = {"episode": TEST[0], "runs": RUNS, "sampler": {}, "prefix": {}}
    out["parameters"] = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
    out["expert_attention_parameters"] = {
        k: sum(p.numel() for a in cross(m) for p in a.parameters()) for k, m in models.items()
    }
    for threads in (1, 4):
        torch.set_num_threads(threads)
        for m in models.values():
            simulate(m, batch)
        times = {k: [] for k in models}
        for _ in range(RUNS):
            for k, m in models.items():
                tic = time.perf_counter()
                simulate(m, batch)
                times[k].append(time.perf_counter() - tic)
        out["sampler"][threads] = {
            k: {"median": statistics.median(v), "p90": sorted(v)[int(0.9 * len(v))], "all": v}
            for k, v in times.items()
        }
        prefix = prefix_seconds(lambda m: prefix_inputs(m, TEST[0]), threads)
        out["prefix"][threads] = {"median": statistics.median(prefix), "all": prefix}
        print(
            threads,
            {k: round(v["median"], 4) for k, v in out["sampler"][threads].items()},
            "prefix",
            round(out["prefix"][threads]["median"], 4),
            flush=True,
        )
    save(NEXT / "latency.json", out)


if __name__ == "__main__":
    main()
