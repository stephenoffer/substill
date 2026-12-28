"""Prune networks the language-model studies never touched, through substill's one-call API.

Every substill arm calls only ``substill.prune`` or ``substill.prune_while_distilling``, with
their defaults (output head and convolutional stem dense). The control, magnitude pruning,
zeroes the same matrices to the same shares with ``prune_weights(how="magnitude")``.

``oneshot`` (no training), each arm from the same original:

* ``substill-50``: ``substill.prune(model, calib, 0.5)``.
* ``budget-50``: the same with ``loss=``, so each matrix gets its own share.
* ``magnitude-50``: ``substill-50``'s matrices, each row's smallest half zeroed.
* ``substill-2:4`` and ``magnitude-2:4`` (models whose matrices all take the pattern).

``distill``, 70% removed with the per-matrix budget, same steps and data:

* ``gradual``: ``substill.prune_while_distilling(..., loss=...)``: cut to 20 points below
  each target, then the rest during distillation.
* ``oneshot-distill``: the same call with ``start_gap=0``: cut to the targets at once, then
  distilled with the cut held.

Families, and how quality is scored (share of the original's, on held-out data):

* ``vision``: torchvision ImageNet classifiers, ``tv_<arch>:<weights>``. ImageNetV2, split as
  in ``scripts/junk/sweep.py`` (2,000 calibration, 8,000 held-out images); top-1 accuracy.
  Distillation on unlabeled ImageNet-train images, as ``scripts/junk/recover.py``.
* ``sst2``: a sentence classifier fine-tuned on SST-2; above-chance accuracy on its 872
  validation sentences. Calibration and distillation on SST-2 training sentences.
* ``llm``: any causal LM; ``scripts/junk/llm_recover.score`` (above-chance accuracy on
  ARC-Easy and HellaSwag, and WikiText-2 perplexity), calibration on C4 as the survey.
  Distillation on the rows of ``scripts/junk/recover.py``'s ``llm_trainer``.

    python -m experiments.anynet.run out.json oneshot vision \
        tv_vit_b_16:ViT_B_16_Weights.IMAGENET1K_V1
    python -m experiments.anynet.run out.json oneshot sst2 \
        distilbert/distilbert-base-uncased-finetuned-sst-2-english
    python -m experiments.anynet.run out.json oneshot llm state-spaces/mamba-790m-hf --calib-seqs 32
    python -m experiments.anynet.run out.json distill llm Qwen/Qwen2.5-0.5B --arms gradual
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import substill
from substill.compression.matrices import find
from substill.compression.weight_prune import prune_weights

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ONESHOT = ("substill-50", "budget-50", "magnitude-50", "substill-2:4", "magnitude-2:4")
DISTILL = ("gradual", "oneshot-distill")


# -- families: a model, calibration batches, a loss for the budget, a score, training data --


class _Files(Dataset):
    def __init__(self, files, labels, transform):
        self.files, self.labels, self.transform = files, labels, transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image

        return self.transform(Image.open(self.files[i]).convert("RGB")), self.labels[i]


def vision(name, args):
    """A torchvision ImageNet classifier, on ImageNetV2 split as the survey splits it."""
    import tarfile

    from huggingface_hub import hf_hub_download

    from scripts.junk.sweep import vision_model

    model, transform = vision_model(name)
    model = model.to(DEV).eval()
    tar = hf_hub_download(
        "vaishaal/ImageNetV2", "imagenetv2-matched-frequency.tar.gz", repo_type="dataset"
    )
    root = Path(tar).parent / "imagenetv2-mf"
    if not root.exists():
        with tarfile.open(tar) as t:
            t.extractall(root, filter="data")
    files = sorted(root.rglob("*.jpeg"))
    labels = [int(f.parent.name) for f in files]
    assert len(files) == 10000 and len(set(labels)) == 1000
    order = torch.randperm(len(files), generator=torch.Generator().manual_seed(0)).tolist()

    def load(ix, batch):
        data = _Files([files[i] for i in ix], [labels[i] for i in ix], transform)
        return list(DataLoader(data, batch_size=batch, num_workers=8))

    calib, held = load(order[:2000], 50), load(order[2000:], 200)

    @torch.no_grad()
    def score(m, base=None):
        right = n = 0
        for x, y in held:
            right += int((m(x.to(DEV)).argmax(-1).cpu() == y).sum())
            n += len(y)
        return {"top1": right / n, "quality": right / n / base["top1"] if base else 1.0}

    def train():
        from scripts.junk.recover import Unlabeled, train_transform

        return DataLoader(
            Unlabeled(100, train_transform("tv_")),
            batch_size=args.batch or 128,
            shuffle=True,
            num_workers=12,
            drop_last=True,
            pin_memory=True,
            persistent_workers=True,
            generator=torch.Generator().manual_seed(args.seed),
        )

    loss = lambda m, b: F.cross_entropy(m(b[0]), b[1])  # noqa: E731
    return model, calib, loss, score, train, None


def sst2(name, args):
    """A sentence classifier fine-tuned on SST-2."""
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(DEV).eval()
    data = load_dataset("stanfordnlp/sst2")

    def batches(rows, size, labels=True):
        rows = sorted(rows, key=lambda r: len(r["sentence"]))  # little padding in a batch
        out = []
        for i in range(0, len(rows), size):
            part = rows[i : i + size]
            b = dict(tok([r["sentence"] for r in part], padding=True, return_tensors="pt"))
            if labels:
                b["labels"] = torch.tensor([r["label"] for r in part])
            out.append(b)
        return out

    g = torch.Generator().manual_seed(0)
    train_rows = list(
        data["train"].select(torch.randperm(len(data["train"]), generator=g).tolist())
    )
    calib = batches(train_rows[:2048], 32)
    held = batches(list(data["validation"]), 64)

    @torch.no_grad()
    def score(m, base=None):  # quality: the share of the original's above-chance accuracy
        right = n = 0
        for b in held:
            b = {k: v.to(DEV) for k, v in b.items()}
            right += int((m(**b).logits.argmax(-1) == b["labels"]).sum())
            n += len(b["labels"])
        acc = right / n
        return {"accuracy": acc, "quality": (acc - 0.5) / (base["accuracy"] - 0.5) if base else 1.0}

    def train():
        rows = train_rows[2048:]
        g = torch.Generator().manual_seed(args.seed)
        order = torch.randperm(len(rows), generator=g).tolist()
        size = args.batch or 32
        return [  # unlabeled: the distillation reads only the original's outputs
            dict(
                tok(
                    [rows[j]["sentence"] for j in order[i : i + size]],
                    padding=True,
                    return_tensors="pt",
                )
            )
            for i in range(0, len(rows) - size + 1, size)
        ]

    loss = lambda m, b: m(**b).loss  # noqa: E731
    return model, calib, loss, score, train, None


def llm(name, args):
    """A causal LM, set up and scored as the survey and experiments/refine do."""
    from transformers import AutoTokenizer

    from scripts.junk.llm_recover import score as llm_score
    from scripts.junk.sweep import llm_setup

    setup = argparse.Namespace(
        seq=2048, calib=128, ppl_windows=args.ppl_windows, mc=args.mc, batch=4
    )
    model, _, _, evaluate = llm_setup(name, setup)
    model.config.use_cache = False
    if DEV.type == "cpu":
        model.float()  # a bfloat16 backward pass runs on one core on a CPU
    data = evaluate.data
    calib = [c[None] for c in data["calib"][: args.calib_seqs]]

    def score(m, base=None):  # the original is scored by llm_setup's own evaluate
        return dict(evaluate(), quality=1.0) if base is None else llm_score(m, data, None, base)

    def train():  # the rows of scripts/junk/recover.py's llm_trainer, in its order
        from datasets import load_dataset

        tok = AutoTokenizer.from_pretrained(name)
        files = [f"en/c4-validation.0000{i}-of-00008.json.gz" for i in (1, 2)]
        docs = load_dataset("allenai/c4", data_files=files, split="train")["text"]
        size, seq = args.batch or 4, 1024
        need = args.steps * size * seq + 1
        ids, n = [], 0
        for d in docs:
            ids.append(torch.tensor(tok(d).input_ids + [tok.eos_token_id]))
            n += len(ids[-1])
            if n >= need:
                break
        rows = torch.cat(ids)[: need - 1].view(-1, seq)
        order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(args.seed))
        return [rows[order[i : i + size]] for i in range(0, len(rows), size)]

    def loss(m, ids):  # the budget's backward passes; a shorter prefix fits a scan in memory
        ids = ids[:, : args.loss_tokens]
        return m(ids, labels=ids).loss

    return model, calib, loss, score, train, args.budget_seqs


FAMILIES = {"vision": vision, "sst2": sst2, "llm": llm}


# -- arms ------------------------------------------------------------------------------------


def report_of(pruned):
    """What a :class:`substill.Pruned` report says, as JSON."""
    return {
        "sparsity": pruned.overall,
        "matrices": len(pruned.matrices),
        "pruned_weights": sum(m.param.numel() for m in pruned.matrices),
        "dense": pruned.dense,
        "unseen": pruned.unseen,
        "uncovered": pruned.uncovered[:10],
        "uncovered_weights": sum(n for _, n in pruned.uncovered),
        "targets": [round(t, 4) for t in pruned.targets],
    }


def oneshot(model, calib, loss, score, base, budget_batches, arms):
    """Each one-shot arm from the same original weights, scored with no training."""
    saved = {id(m.param): m.param.detach().to("cpu", copy=True) for m in find(model)}

    def restore():
        with torch.no_grad():
            for m in find(model):
                m.param.copy_(saved[id(m.param)])

    runs, plan = [], {}
    for arm in arms:
        restore()
        how, _, share = arm.partition("-")
        nm = {"n": 2, "m": 4} if share == "2:4" else {}
        tic = time.monotonic()
        if how == "magnitude":  # the matrices and shares substill chose, cut by magnitude
            if share not in plan:
                runs.append({"arm": arm, "skipped": f"substill-{share} did not run"})
                continue
            pruned = plan[share]
            with torch.no_grad():
                for mat, t in zip(pruned.matrices, pruned.targets, strict=True):
                    mat.assign(prune_weights(mat.weight(), None, t, how="magnitude", **nm))
            pruned.measure()
        else:
            try:
                pruned = substill.prune(
                    model,
                    calib,
                    0.5,
                    loss=loss if how == "budget" else None,
                    budget_batches=budget_batches,
                    **nm,
                )
            except ValueError as e:  # 2:4 on a model with a matrix it does not fit
                runs.append({"arm": arm, "skipped": str(e)})
                print(arm, "skipped:", e, flush=True)
                continue
            if how == "substill":
                plan[share] = pruned
        model.eval()
        run = {"arm": arm, "prune_seconds": time.monotonic() - tic, **report_of(pruned)}
        run["score"] = score(model, base)
        runs.append(run)
        print(arm, {k: v for k, v in run.items() if k not in ("targets", "uncovered")}, flush=True)
    restore()
    return runs


def distill(model, calib, loss, score, base, budget_batches, arms, train, args):
    """Each distillation arm on a fresh copy of the original; the original is never changed."""
    batches = train()
    runs = []
    for arm in arms:
        torch.manual_seed(args.seed)
        tic = time.monotonic()
        out = substill.prune_while_distilling(
            model,
            calib,
            batches,
            args.target,
            steps=args.steps,
            lr=args.lr,
            loss=loss,
            start_gap=0.0 if arm == "oneshot-distill" else 0.2,
            every=args.every,
            budget_batches=budget_batches,
            amp=torch.bfloat16 if DEV.type == "cuda" else None,
            on_step=lambda s, v: s % 500 == 0 and print("step", s, round(v, 4), flush=True),
        )
        run = {"arm": arm, "seconds": time.monotonic() - tic, **report_of(out.pruned)}
        run["score"] = score(out.student, base)
        run["cuts"], run["kd_trace"] = out.cuts, out.losses[::50]
        runs.append(run)
        print(arm, {k: v for k, v in run.items() if k not in ("targets", "kd_trace")}, flush=True)
        del out
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
    return runs


def main():
    """Run every arm on each model and write the results as JSON."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out")
    p.add_argument("mode", choices=("oneshot", "distill"))
    p.add_argument("family", choices=tuple(FAMILIES))
    p.add_argument("models", nargs="+")
    p.add_argument("--arms", nargs="+")
    p.add_argument("--target", type=float, default=0.7, help="distill: share removed")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, help="peak rate (vision 1e-4, sst2 3e-5, llm 1e-5)")
    p.add_argument("--batch", type=int, help="training batch (vision 128, sst2 32, llm 4)")
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--calib-seqs", type=int, default=128, help="llm calibration windows")
    p.add_argument("--budget-seqs", type=int, default=32, help="llm budget windows")
    p.add_argument("--loss-tokens", type=int, help="llm: tokens of each budget window (all)")
    p.add_argument("--mc", type=int, default=1000, help="llm: items per multiple-choice task")
    p.add_argument("--ppl-windows", type=int, default=64, help="llm: WikiText-2 windows")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.lr = args.lr or {"vision": 1e-4, "sst2": 3e-5, "llm": 1e-5}[args.family]
    arms = args.arms or list(ONESHOT if args.mode == "oneshot" else DISTILL)
    rec = {"mode": args.mode, "family": args.family, "args": vars(args), "models": []}
    tic = time.monotonic()
    for name in args.models:
        torch.manual_seed(0)
        model, calib, loss, score, train, budget = FAMILIES[args.family](name, args)
        if args.mode == "distill" and args.family == "llm":
            model.float()  # train in float32 under bf16 autocast, as experiments/refine
        entry = {"model": name, "parameters": sum(p.numel() for p in model.parameters())}
        entry["base"] = score(model)
        print(name, "base", entry["base"], flush=True)
        if args.mode == "oneshot":
            entry["runs"] = oneshot(model, calib, loss, score, entry["base"], budget, arms)
        else:
            entry["runs"] = distill(
                model, calib, loss, score, entry["base"], budget, arms, train, args
            )
        rec["models"].append(entry)
        Path(args.out).write_text(json.dumps(rec, indent=1))
        del model
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
    rec["seconds"] = time.monotonic() - tic
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
