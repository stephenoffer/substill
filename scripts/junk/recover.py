"""Delete, then recover by distillation: what sweep.py's one-shot deletions cost after training.

A model is narrowed as in sweep.py (energy ranking and refit, uniform widths), then trained to
copy the original. Quality is measured on the same held-out data as sweep.py, so the numbers
line up with its curves.

Both train every weight with forward-KL distillation (substill.losses.generative_kd.forward_kl),
AdamW, a short warmup and cosine decay:

* vision: on unlabeled ImageNet-train images, about 100 per class (104,584) from the
  evanarlian/imagenet_1k_resized_256 mirror, labels never read.
* llm: on C4 validation shards 1 and 2, which the calibration (shard 0) never read.

Arms: energy ranking with refit at each --keep, and, at the first --keep, random units without
the refit and the same training (the initialization control).

    python -m scripts.junk.recover out.json vision vit_base_patch16_224.augreg2_in21k_ft_in1k
    python -m scripts.junk.recover out.json llm unsloth/Llama-3.2-1B --keep 0.5
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from scripts.junk.sweep import (
    DEV,
    apply,
    count,
    grams,
    llm_setup,
    restore,
    snapshot,
    unit_scores,
    vision_setup,
)
from substill.losses.generative_kd import forward_kl

MIRROR = "evanarlian/imagenet_1k_resized_256"


class Unlabeled(Dataset):
    def __init__(self, per_class, transform):
        shards = sorted(
            f for f in HfApi().list_repo_files(MIRROR, repo_type="dataset") if "/train-" in f
        )
        import pyarrow.parquet as pq  # here, so LLM-only users need no pyarrow

        self.images, self.transform = [], transform
        for s in shards:
            tab = pq.read_table(hf_hub_download(MIRROR, s, repo_type="dataset"))
            labels = tab.column("label").to_pylist()
            seen = {}
            # Shards are class-ordered: the first per_class images of each class in each shard.
            # A class split across two shards gives up to twice that (104,584 images in all).
            for i, y in enumerate(labels):
                seen[y] = seen.get(y, 0) + 1
                if seen[y] <= per_class:
                    self.images.append(tab.column("image")[i].as_py()["bytes"])
        print("train images", len(self.images), flush=True)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(Image.open(io.BytesIO(self.images[i])).convert("RGB"))


def train_transform(name):
    if name.startswith("tv_"):
        mean, std, size = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 224
    else:
        import timm

        cfg = timm.data.resolve_data_config({}, model=timm.create_model(name, pretrained=False))
        mean, std, size = cfg["mean"], cfg["std"], cfg["input_size"][-1]
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=(0.35, 1)),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


def squarehead(student, teacher):
    """Mean over layers of ``||s - t||^2 / ||t - mean(t)||^2``, per Kurtic et al. (2023)."""
    loss = 0.0
    for s, t in zip(student, teacher, strict=True):
        s, t = s.float(), t.float()
        loss = loss + (s - t).square().mean() / t.var(dim=(0, 1)).mean().clamp_min(1e-8)
    return loss / len(student)


def distill(teacher, model, batches, logits, args, on_step=None):
    """Forward-KL distillation with AdamW, 2% linear warmup then cosine decay, bf16 autocast.

    ``on_step(step, opt)``, if given, runs after every optimizer step. A nonzero
    ``args.features`` adds that much of SquareHead's layer-wise loss (Kurtic et al. 2023): each
    decoder layer's output error, normalized by the teacher output's variance, averaged.
    """
    feat = getattr(args, "features", 0.0)
    kw = {"output_hidden_states": True} if feat else {}
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm, trace = max(1, args.steps // 50), []
    for step in range(args.steps):
        lr = args.lr * min(1.0, (step + 1) / warm)
        opt.param_groups[0]["lr"] = lr * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        x = next(batches).to(DEV, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        # Equal micro-batches, gradients summed: the same update in less memory.
        parts, loss = x.chunk(getattr(args, "accum", 1)), 0.0
        for xp in parts:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    to = teacher(xp, **kw)
                so = model(xp, **kw)
            part = forward_kl(logits(so).float(), logits(to).float())
            if feat:
                part = part + feat * squarehead(so.hidden_states[1:], to.hidden_states[1:])
            part = part / len(parts)
            part.backward()
            loss += float(part)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if on_step is not None:
            on_step(step, opt)
        trace.append(float(loss))
        if step % 500 == 0:
            print("step", step, "kd", round(trace[-1], 4), flush=True)
    model.eval()
    return trace


def forever(loader):
    while True:
        yield from loader


def vision_trainer(args):
    loader = DataLoader(
        Unlabeled(args.per_class, train_transform(args.model)),
        batch_size=args.batch,
        shuffle=True,
        num_workers=12,
        drop_last=True,
        pin_memory=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(0),
    )
    return lambda teacher, model: distill(teacher, model, forever(loader), lambda o: o, args)


def llm_trainer(args, tok):
    from datasets import load_dataset

    files = [f"en/c4-validation.0000{i}-of-00008.json.gz" for i in (1, 2)]
    docs = load_dataset("allenai/c4", data_files=files, split="train")["text"]
    need = args.steps * args.batch * args.seq + 1
    ids, n = [], 0
    for d in docs:  # documents joined with EOS, cut into training rows
        ids.append(torch.tensor(tok(d).input_ids + [tok.eos_token_id]))
        n += len(ids[-1])
        if n >= need:
            break
    rows = torch.cat(ids)[: need - 1].view(-1, args.seq)
    print("train rows", tuple(rows.shape), flush=True)
    seed = getattr(args, "seed", 0)  # llm_recover's --seed: the training data order
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(seed))

    def run(teacher, model, logits=lambda o: o.logits, on_step=None):
        batches = (rows[order[i : i + args.batch]] for i in range(0, len(rows), args.batch))
        return distill(teacher, model, batches, logits, args, on_step)

    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("family", choices=("llm", "vision"))
    p.add_argument("model")
    p.add_argument("--keep", type=float, nargs="+", default=[0.5])
    p.add_argument("--steps", type=int, default=4000)
    # 1e-4 destabilized Llama-3.2-1B (KD loss 0.46 -> 1.08 by step 3000) and left it worse
    # than no training; 1e-5 recovered it. Vision runs used 3e-5 to 3e-4 (see docs/junk.md).
    p.add_argument("--lr", type=float, help="peak learning rate (vision 1e-4, llm 1e-5)")
    p.add_argument("--batch", type=int, help="training batch (vision 128, llm 4)")
    p.add_argument("--seq", type=int, default=1024, help="llm training rows, in tokens")
    p.add_argument("--per-class", type=int, default=100)
    args = p.parse_args()
    tic = time.monotonic()
    if args.family == "vision":
        args.batch = args.batch or 128
        args.lr = args.lr or 1e-4
        model, sites, run_calibration, evaluate = vision_setup(
            args.model, argparse.Namespace(calib=2000, batch=100, data=None)
        )
        train = vision_trainer(args)
    else:
        from transformers import AutoTokenizer

        args.batch = args.batch or 4
        args.lr = args.lr or 1e-5
        model, sites, run_calibration, evaluate = llm_setup(
            args.model, argparse.Namespace(seq=2048, calib=128, ppl_windows=64, mc=1000, batch=4)
        )
        model.float()  # train in float32 under bf16 autocast; measure in float32 throughout
        train = llm_trainer(args, AutoTokenizer.from_pretrained(args.model))
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    gram_list = grams(sites, run_calibration)
    scores = [unit_scores(s, g) for s, g in zip(sites, gram_list, strict=True)]
    record = {"model": args.model, "args": vars(args), "parameters": count(model)}
    record["base"] = evaluate()
    print("base", record["base"], flush=True)
    saved = snapshot(sites)
    arms = [(k, True, None) for k in args.keep] + [(args.keep[0], False, 0)]
    record["runs"] = []
    for keep, refit, seed in arms:
        torch.manual_seed(0)
        apply(sites, gram_list, scores, keep, "uniform", refit, seed)
        model.eval()
        run = {
            "keep": keep,
            "refit": refit,
            "selection": "energy" if seed is None else "random",
            "parameters": count(model),
            "removed_fraction": 1 - count(model) / record["parameters"],
            "one_shot": evaluate(),
        }
        print("one shot", run, flush=True)
        t0 = time.monotonic()
        trace = train(teacher, model)
        model.eval()
        run["recovered"] = evaluate()
        run["train_seconds"] = time.monotonic() - t0
        run["kd_trace"] = trace[::50]
        record["runs"].append(run)
        print({k: v for k, v in run.items() if k != "kd_trace"}, flush=True)
        Path(args.out).write_text(json.dumps(record, indent=1))
        restore(sites, saved)  # back to the original shapes, then every weight to the original
        model.load_state_dict(teacher.state_dict())
    record["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(record, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
