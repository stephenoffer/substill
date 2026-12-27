"""The no-retraining deletion sweep of sweep.py, on OpenVLA-7B with Bridge robot data.

OpenVLA is a Llama-2-7B language model reading DINOv2 and SigLIP image features, and it emits
seven action tokens per frame. Every MLP in the language model and in both vision towers is a
site (the small projector between them is not). Quality is how closely the pruned policy's
greedy action tokens follow the full policy's on held-out frames: the fraction of identical
tokens, and the mean absolute difference of the decoded actions in the policy's normalized
[-1, 1] units. For scale, the full policy's own difference from the recorded actions is
reported in the same units.

Calibration: eight frames from each of 48 episodes (episodes 0-47), each run teacher-forced on
the full policy's own six first action tokens. Evaluation: two frames
from each of 96 other episodes (2000-2095). Data: IPEC-COMMUNITY/bridge_orig_lerobot.

    python -m scripts.junk.openvla out.json            # unit deletion sweep
    python -m scripts.junk.openvla out.json weights    # single weights in the language model

The weights mode prunes every linear layer of the Llama-2 language model (not the vision towers
or projector) with llm_weights.prune_model, layer by layer, on the same calibration frames:
the energy-guided choice with refit at a sweep of sparsities, then magnitude, the energy score
without refit and 2:4 at 50%. Nothing is trained.

Needs OpenVLA's pinned stack: transformers 4.40.1, tokenizers 0.19.1, timm 0.9.10, and av.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from scripts.junk.llm_weights import linears, prune_model
from scripts.junk.sweep import DEV, KEEP, count, sweep, transformer_sites

REPO = "IPEC-COMMUNITY/bridge_orig_lerobot"
CALIB, EVAL = range(0, 48), range(2000, 2096)


def fetch(path):
    """Download with a wait on HTTP 429: anonymous Hub downloads are rate limited."""
    for attempt in range(30):
        try:
            return hf_hub_download(REPO, path, repo_type="dataset")
        except HfHubHTTPError as e:
            if e.response is None or e.response.status_code != 429 or attempt == 29:
                raise
            time.sleep(60)


def frames(episodes, per_episode, tasks):
    """(image, instruction, recorded action) at evenly spaced frames of each episode."""
    out = []
    for e in episodes:
        chunk = f"chunk-{e // 1000:03d}"
        tab = pq.read_table(fetch(f"data/{chunk}/episode_{e:06d}.parquet")).to_pylist()
        video = fetch(f"videos/{chunk}/observation.images.image_0/episode_{e:06d}.mp4")
        with av.open(video) as c:
            pics = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
        n = min(len(pics), len(tab))
        for i in range(per_episode):
            j = int(n * (i + 0.5) / per_episode)
            out.append((Image.fromarray(pics[j]), tasks[e], np.array(tab[j]["action"])))
    return out


def main(dest, mode="units"):
    tic = time.monotonic()
    tasks = {}
    for line in Path(fetch("meta/episodes.jsonl")).read_text().splitlines():
        r = json.loads(line)
        tasks[r["episode_index"]] = r["tasks"][0]
    calib, held = frames(CALIB, 8, tasks), frames(EVAL, 2, tasks)
    print("frames", len(calib), len(held), round(time.monotonic() - tic), flush=True)

    name = "openvla/openvla-7b"
    proc = AutoProcessor.from_pretrained(name, trust_remote_code=True)
    vla = (
        AutoModelForVision2Seq.from_pretrained(
            name, torch_dtype=torch.bfloat16, trust_remote_code=True
        )
        .to(DEV)
        .eval()
    )
    stats = vla.norm_stats["bridge_orig"]["action"]
    lo, hi = np.array(stats["q01"]), np.array(stats["q99"])

    def encode(pic, task):
        prompt = f"In: What action should the robot take to {task.lower()}?\nOut:"
        x = proc(prompt, pic).to(DEV, dtype=torch.bfloat16)
        ids = x["input_ids"]
        if ids[0, -1] != 29871:  # OpenVLA's predict_action appends this empty token
            ids = torch.cat([ids, torch.tensor([[29871]], device=DEV)], 1)
        return ids, x["pixel_values"]

    calib_inputs = [encode(p, t) for p, t, _ in calib]
    held_inputs = [encode(p, t) for p, t, _ in held]

    @torch.no_grad()
    def act(inputs):
        toks = []
        for ids, pix in inputs:
            out = vla.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                pixel_values=pix,
                max_new_tokens=7,
                do_sample=False,
            )
            toks.append(out[0, -7:].cpu())
        return torch.stack(toks)

    def normalized(tokens):
        bins = np.clip(vla.vocab_size - tokens.numpy() - 1, 0, len(vla.bin_centers) - 1)
        return vla.bin_centers[bins]

    ref = act(held_inputs)
    ref_actions = normalized(ref)
    recorded = np.stack([a for _, _, a in held])
    recorded = np.clip(2 * (recorded - lo) / (hi - lo) - 1, -1, 1)

    # Calibrate teacher-forced on the policy's own action tokens, so the statistics include the
    # positions that emit actions, not only the prompt and image.
    calib_actions = act(calib_inputs).to(DEV)
    calib_forced = [
        (torch.cat([ids, a[None, :-1]], 1), pix)
        for (ids, pix), a in zip(calib_inputs, calib_actions, strict=True)
    ]

    @torch.no_grad()
    def run_calibration():
        for ids, pix in calib_forced:
            vla(input_ids=ids, attention_mask=torch.ones_like(ids), pixel_values=pix)

    def evaluate():
        toks = act(held_inputs)
        a = normalized(toks)
        return {
            "token_match": float((toks == ref).float().mean()),
            "arm_l1_to_full": float(np.abs(a[:, :6] - ref_actions[:, :6]).mean()),
            "arm_l1_to_recorded": float(np.abs(a[:, :6] - recorded[:, :6]).mean()),
        }

    # Prismatic reads each vision tower at its second-to-last block, so the last block never
    # runs. Check that with hooks on every block, and count what never ran.
    blocks = [m for n, m in vla.named_modules() if n.endswith(".blocks") and "featurizer" in n]
    ran = set()
    hooks = [b.register_forward_hook(lambda m, i, o: ran.add(id(m))) for bs in blocks for b in bs]
    run_one = calib_inputs[0]
    with torch.no_grad():
        vla(
            input_ids=run_one[0],
            attention_mask=torch.ones_like(run_one[0]),
            pixel_values=run_one[1],
        )
    for h in hooks:
        h.remove()
    never = [b for bs in blocks for b in bs if id(b) not in ran]
    unused_blocks = {
        "count": len(never),
        "parameters": sum(p.numel() for b in never for p in b.parameters()),
    }
    print("vision blocks that never run:", unused_blocks, flush=True)

    if mode == "weights":
        record = {"model": name, "family": "vla", "frames": [len(calib), len(held)]}
        record.update(weight_sweep(vla, calib_forced, evaluate))
        record["seconds"] = time.monotonic() - tic
        record["device"] = torch.cuda.get_device_name()
        Path(dest).write_text(json.dumps(record, indent=1))
        print("wrote", dest, flush=True)
        return

    sites = [s for s in transformer_sites(vla) if "projector" not in s.name]
    print(f"{name}: {count(vla) / 1e6:.1f}M parameters, {len(sites)} sites", flush=True)
    record = {"model": name, "family": "vla", "frames": [len(calib), len(held)]}
    record["unused_vision_blocks"] = unused_blocks
    record.update(sweep(vla, sites, run_calibration, evaluate, KEEP))
    record["seconds"] = time.monotonic() - tic
    record["device"] = torch.cuda.get_device_name()
    Path(dest).write_text(json.dumps(record, indent=1))
    print("wrote", dest, flush=True)


WEIGHT_RUNS = [("refit", s, 0, 0) for s in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)] + [
    ("energy", 0.5, 0, 0),
    ("magnitude", 0.5, 0, 0),
    ("refit", 0.5, 2, 4),
    ("magnitude", 0.5, 2, 4),
]


class _Stop(Exception):
    pass


@torch.no_grad()
def weight_sweep(vla, calib_forced, evaluate):
    """Zero the language model's single weights by signal; score each run against the policy."""
    lm = vla.language_model
    layers = lm.get_decoder().layers
    lins = [lin for layer in layers for lin in linears(layer)]
    xs, kws = [], []

    def grab(m, args, kwargs):  # one entry per frame: frames differ in length
        xs.append(args[0] if args else kwargs["hidden_states"])
        kws.append({k: v for k, v in kwargs.items() if k != "hidden_states"})
        raise _Stop

    h = layers[0].register_forward_pre_hook(grab, with_kwargs=True)
    for ids, pix in calib_forced:
        # no KV cache: re-running a layer must not attend to keys cached on a past call
        with contextlib.suppress(_Stop):
            vla(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                pixel_values=pix,
                use_cache=False,
            )
    h.remove()
    snapshot = [lin.weight.detach().cpu().clone() for lin in lins]
    total, prunable = count(vla), sum(lin.weight.numel() for lin in lins)
    out = {"parameters": total, "prunable": prunable, "base": evaluate(), "runs": []}
    print("base", out["base"], flush=True)
    for how, sparsity, n, m in WEIGHT_RUNS:
        t0 = time.monotonic()
        zeroed = prune_model(lm, [x.clone() for x in xs], kws, sparsity, how, n, m)
        run = {"how": how, "sparsity": sparsity, "pattern": f"{n}:{m}" if m else "unstructured"}
        run.update(zeroed=zeroed, removed_fraction=zeroed / total, **evaluate())
        run["seconds"] = time.monotonic() - t0
        print(run, flush=True)
        out["runs"].append(run)
        for lin, w in zip(lins, snapshot, strict=True):
            lin.weight.copy_(w.to(lin.weight.device))
    out["after_restore"] = evaluate()
    return out


if __name__ == "__main__":
    main(*sys.argv[1:])
