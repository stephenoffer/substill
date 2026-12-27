"""How much of a pretrained model can be deleted with no retraining at all?

For every MLP (or ResNet bottleneck) in the model, rank its hidden units by the output energy
they write on calibration data, delete the lowest-ranked ones, and refit the output weights by
ridge least squares so the kept units cover for the deleted ones (substill's ``mlp_width``).
Nothing is trained. Quality is measured on held-out data the calibration never saw, for a sweep
of keep fractions, so each model gets a curve of parameters deleted against quality kept.

Two ways to spread the deletions:

* ``uniform``: every layer keeps the same fraction, so the result is an ordinary model of the
  same class that ``save_pretrained`` can write.
* ``global``: units compete across layers on their share of their own layer's output energy,
  so layers with more redundancy give up more. Layers end up with different widths.

Controls at two fractions: the same energy ranking without the refit, and random units without
the refit. They show that the deleted weights are chosen, not that the model tolerates any
deletion.

    python -m scripts.junk.sweep out.json llm Qwen/Qwen2.5-0.5B
    python -m scripts.junk.sweep out.json vision tv_resnet50:ResNet50_Weights.IMAGENET1K_V1
    python -m scripts.junk.sweep out.json vision vit_base_patch16_224.augreg2_in21k_ft_in1k

Data: calibration on C4 (LLMs) or 2,000 ImageNetV2 images (vision); evaluation on WikiText-2
test perplexity, ARC-Easy and HellaSwag (LLMs) or the other 8,000 ImageNetV2 images (vision).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from substill.compression.mlp_width import GramRecorder, narrow_mlp, refit_writer

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KEEP = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
CONTROL_KEEP = (0.8, 0.5)
GRAM_GB = float(os.environ.get("JUNK_GRAM_GB", 18))  # device memory for Gram accumulators
ROUND = 32  # kept widths are multiples of this, as fast kernels want


# -- sites ---------------------------------------------------------------------------------
class Site:
    """One prunable layer of units: ``owner`` holds them, ``writer`` reads them.

    kind ``mlp``: a gate/up/down or fc1/fc2 MLP. kind ``conv3``: a ResNet bottleneck's conv2
    output channels, read by the 1x1 conv3. kind ``conv2``: its conv1 output channels, read by
    the 3x3 conv2, whose Gram matrix is over im2col patches (unit c owns k*k patch columns).
    """

    def __init__(self, name, owner, kind):
        self.name, self.owner, self.kind = name, owner, kind

    @property
    def writer(self):
        o = self.owner
        if self.kind == "conv3":
            return o.conv3
        if self.kind == "conv2":
            return o.conv2
        return o.down_proj if hasattr(o, "down_proj") else o.fc2

    @property
    def patch(self):
        return self.owner.conv2.kernel_size[0] ** 2 if self.kind == "conv2" else 1

    @property
    def width(self):
        return self.flat_weight().shape[1] // self.patch

    def flat_weight(self):
        w = self.writer.weight
        return w.reshape(w.shape[0], -1)

    def rows(self, x):
        """The writer's input as ``(..., features)`` matching ``flat_weight``'s columns."""
        if self.kind == "conv3":
            return x.permute(0, 2, 3, 1)
        if self.kind == "conv2":
            c = self.owner.conv2
            p = F.unfold(x, c.kernel_size, c.dilation, c.padding, c.stride)
            return p.transpose(1, 2)  # channel-major, like conv weight.reshape(out, -1)
        return x


def transformer_sites(model):
    out = []
    for name, m in model.named_modules():
        gated = any(
            all(isinstance(getattr(m, n, None), nn.Linear) for n in (up, "down_proj"))
            for up in ("gate_proj", "gate_up_proj")
        )
        plain = all(isinstance(getattr(m, n, None), nn.Linear) for n in ("fc1", "fc2"))
        if gated or plain:
            out.append(Site(name, m, "mlp"))
    return out


def resnet_sites(model):
    """Two sites per Bottleneck, conv3's input first: the conv2 site needs conv2's deleted
    output rows already gone."""
    out = []
    for name, b in model.named_modules():
        if all(hasattr(b, a) for a in ("conv1", "bn1", "conv2", "bn2", "conv3", "bn3")):
            out += [Site(f"{name}.inner2", b, "conv3"), Site(f"{name}.inner1", b, "conv2")]
    return out


# -- calibration -----------------------------------------------------------------------------
@torch.no_grad()
def grams(sites, run_calibration, budget_gb=GRAM_GB):
    """Gram matrix of every site's writer input from the unmodified model, float32 on the CPU.

    Sites are recorded in groups whose float64 accumulators fit ``budget_gb`` on the device
    (``JUNK_GRAM_GB``, default 18), one calibration pass per group.
    """
    plan, group, size = [], [], 0.0
    for i, s in enumerate(sites):
        gb = s.flat_weight().shape[1] ** 2 * 8 / 1e9
        if group and size + gb > budget_gb:
            plan.append(group)
            group, size = [], 0.0
        group.append(i)
        size += gb
    plan.append(group)
    out = [None] * len(sites)
    for gi, group in enumerate(plan):
        by_writer = {id(sites[i].writer): sites[i] for i in group}
        writers = [sites[i].writer for i in group]
        with GramRecorder(writers, select=lambda m, x, b=by_writer: b[id(m)].rows(x)) as rec:
            run_calibration()
        for i, g in zip(group, rec.gram, strict=True):
            out[i] = None if g is None else g.float().cpu()  # None: the writer never ran
        rows = rec.count[0]
        del rec
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        print(f"calibration pass {gi + 1}/{len(plan)}: {len(group)} sites, {rows} rows", flush=True)
    return out


def unit_scores(site, gram):
    """Each unit's output energy E[a_j^2] * ||W[:, j]||^2, summed over its patch."""
    w = site.flat_weight().detach().double().cpu()
    return (gram.diagonal().double() * w.square().sum(0)).reshape(-1, site.patch).sum(1)


def energy_profile(scores):
    """Per layer: the fraction of units carrying 90%, 99% and 99.9% of the output energy, and
    the share of energy written by the weakest half of the units."""
    out = {"units_for_90": [], "units_for_99": [], "units_for_999": [], "weakest_half": []}
    for sc in scores:
        s = sc.sort(descending=True).values
        c = s.cumsum(0) / s.sum()
        for key, q in (("units_for_90", 0.9), ("units_for_99", 0.99), ("units_for_999", 0.999)):
            out[key].append((int((c < q).sum()) + 1) / len(s))
        out["weakest_half"].append(float(s[len(s) - len(s) // 2 :].sum() / s.sum()))
    return out


# -- narrowing -------------------------------------------------------------------------------
def allocate(sites, scores, keep, how):
    """How many units each site keeps at keep fraction ``keep``."""
    if how == "uniform":
        return [min(s.width, max(ROUND, round(keep * s.width / ROUND) * ROUND)) for s in sites]
    share = torch.cat([sc / sc.sum() for sc in scores])  # global: share of own layer's energy
    owner = torch.cat([torch.full((len(sc),), i) for i, sc in enumerate(scores)])
    top = share.topk(round(keep * len(share))).indices
    counts = torch.bincount(owner[top], minlength=len(sites)).tolist()
    return [max(c, min(ROUND, s.width)) for c, s in zip(counts, sites, strict=True)]


@torch.no_grad()
def narrow_site(site, units, gram, refit):
    w = site.flat_weight()
    cols = (units[:, None] * site.patch + torch.arange(site.patch)).reshape(-1)
    new = refit_writer(gram.to(DEV), w, cols.to(DEV)) if refit else w[:, cols.to(w.device)]
    if site.kind == "mlp":
        narrow_mlp(site.owner, units, writer_weight=new)
        return
    b, ix = site.owner, units.to(w.device)
    k = b.conv2.kernel_size[0] if site.kind == "conv2" else 1
    reader, norm, writer = (
        ("conv2", "bn2", "conv3") if site.kind == "conv3" else ("conv1", "bn1", "conv2")
    )
    setattr(b, reader, conv_like(getattr(b, reader), getattr(b, reader).weight[ix]))
    setattr(b, norm, bn_slice(getattr(b, norm), ix))
    setattr(b, writer, conv_like(getattr(b, writer), new.reshape(new.shape[0], len(ix), k, k)))


def conv_like(conv, weight):
    new = nn.Conv2d(
        weight.shape[1],
        weight.shape[0],
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        bias=False,
        device=weight.device,
        dtype=weight.dtype,
    )
    assert conv.bias is None and conv.groups == 1, "torchvision bottlenecks only"
    new.weight.copy_(weight)
    return new


def bn_slice(bn, ix):
    new = nn.BatchNorm2d(len(ix), eps=bn.eps).to(bn.weight.device)
    for a in ("weight", "bias", "running_mean", "running_var"):
        getattr(new, a).copy_(getattr(bn, a)[ix])
    return new.eval()


MODULES = (
    "gate_proj",
    "up_proj",
    "gate_up_proj",
    "down_proj",
    "fc1",
    "fc2",
    "conv1",
    "bn1",
    "conv2",
    "bn2",
    "conv3",
)


def snapshot(sites):
    """CPU copies of every module a site can replace, to undo a narrowing."""
    saved = {}
    for s in sites:
        entry = {
            n: copy.deepcopy(getattr(s.owner, n)).to("cpu") for n in MODULES if hasattr(s.owner, n)
        }
        if isinstance(getattr(s.owner, "intermediate_size", None), int):
            entry["intermediate_size"] = s.owner.intermediate_size
        saved[id(s.owner)] = entry
    return saved


def restore(sites, saved):
    for s in sites:
        for n, v in saved[id(s.owner)].items():
            setattr(s.owner, n, v if isinstance(v, int) else copy.deepcopy(v).to(DEV))


def apply(sites, gram_list, scores, keep, how, refit, random_seed):
    counts = allocate(sites, scores, keep, how)
    if random_seed is None:
        units = [sc.topk(c).indices.sort().values for sc, c in zip(scores, counts, strict=True)]
    else:
        g = torch.Generator().manual_seed(random_seed)
        units = [
            torch.randperm(len(sc), generator=g)[:c].sort().values
            for sc, c in zip(scores, counts, strict=True)
        ]
    for s, u, gr in zip(sites, units, gram_list, strict=True):
        narrow_site(s, u, gr, refit)
    return counts


def count(model):
    return sum(p.numel() for p in model.parameters())


# -- language models -----------------------------------------------------------------------
def llm_setup(name, args):
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(DEV).eval()
    seq = args.seq

    c4 = load_dataset(
        "allenai/c4", data_files="en/c4-validation.00000-of-00008.json.gz", split="train"
    )
    calib, g = [], torch.Generator().manual_seed(0)
    for i in torch.randperm(len(c4), generator=g).tolist():  # one random window per long document
        ids = tok(c4[i]["text"], return_tensors="pt").input_ids[0]
        if len(ids) > seq:
            s = torch.randint(len(ids) - seq, (1,), generator=g).item()
            calib.append(ids[s : s + seq])
            if len(calib) == args.calib:
                break
    calib = torch.stack(calib)

    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]
    ids = tok("\n\n".join(wiki), return_tensors="pt").input_ids[0]
    windows = ids[: len(ids) // seq * seq].view(-1, seq)[: args.ppl_windows]
    if model.config.model_type.startswith("gemma"):
        # Gemma is trained with BOS at the start of every sequence and goes wrong without it
        # (Gemma-3-1B: WikiText-2 perplexity 30 without, 14 with). Benchmark prompts get BOS from
        # the tokenizer; windows cut from a long stream do not, so give each window one.
        # Other models are left as the published survey measured them.
        calib[:, 0] = windows[:, 0] = tok.bos_token_id

    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test").select(range(args.mc))
    hs = load_dataset("Rowan/hellaswag", split="validation").select(range(args.mc))
    tasks = {
        "arc_easy": [
            (
                f"Question: {r['question']}\nAnswer:",
                [" " + t for t in r["choices"]["text"]],
                r["choices"]["label"].index(r["answerKey"]),
            )
            for r in arc
        ],
        "hellaswag": [
            (
                hs_clean(r["activity_label"] + ": " + r["ctx_a"] + " " + r["ctx_b"].capitalize()),
                [" " + hs_clean(e) for e in r["endings"]],
                int(r["label"]),
            )
            for r in hs
        ],
    }
    body = model.get_decoder()  # calibration needs no logits

    def run_calibration():
        for i in range(0, len(calib), args.batch):
            body(calib[i : i + args.batch].to(DEV))

    def evaluate():
        out = {"wikitext2_ppl": perplexity(model, windows)}
        for t, items in tasks.items():
            out[t] = choice_accuracy(model, tok, items)
        return out

    evaluate.data = {"tok": tok, "calib": calib, "windows": windows, "tasks": tasks}  # llm_dead
    return model, transformer_sites(model), run_calibration, evaluate


def hs_clean(text):  # lm-eval-harness's HellaSwag preprocessing
    text = text.strip().replace(" [title]", ". ")
    return re.sub(r"\[.*?\]", "", text).replace("  ", " ")


@torch.no_grad()
def perplexity(model, windows):
    nll = 0.0
    for x in windows:
        x = x[None].to(DEV)
        logits = model(x).logits[0, :-1].float()
        nll += F.cross_entropy(logits, x[0, 1:], reduction="sum").item()
    return math.exp(nll / (windows.shape[0] * (windows.shape[1] - 1)))


@torch.no_grad()
def choice_accuracy(model, tok, items):
    """Length-normalized log-likelihood multiple choice, as lm-eval-harness's acc_norm."""
    correct = 0
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for ctx, endings, label in items:
        c = tok(ctx).input_ids
        seqs = [c + tok(e, add_special_tokens=False).input_ids for e in endings]
        width = max(map(len, seqs))
        x = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=DEV)
        logp = model(x).logits.float().log_softmax(-1)
        scores = []
        for j, (s, e) in enumerate(zip(seqs, endings, strict=True)):
            tgt = torch.tensor(s[len(c) :], device=DEV)
            scores.append(
                logp[j, len(c) - 1 : len(s) - 1].gather(-1, tgt[:, None]).sum().item() / len(e)
            )
        correct += int(max(range(len(scores)), key=scores.__getitem__) == label)
    return correct / len(items)


# -- vision --------------------------------------------------------------------------------
def vision_setup(name, args):
    import tarfile

    from huggingface_hub import hf_hub_download
    from PIL import Image

    tar = hf_hub_download(
        "vaishaal/ImageNetV2", "imagenetv2-matched-frequency.tar.gz", repo_type="dataset"
    )
    root = Path(args.data or Path(tar).parent) / "imagenetv2-mf"
    if not root.exists():
        with tarfile.open(tar) as t:
            t.extractall(root, filter="data")
    files = sorted(root.rglob("*.jpeg"))
    label = [int(f.parent.name) for f in files]
    assert len(files) == 10000 and len(set(label)) == 1000, (len(files), len(set(label)))
    order = torch.randperm(len(files), generator=torch.Generator().manual_seed(0)).tolist()
    split = {"calib": order[: args.calib], "eval": order[args.calib :]}

    model, transform = vision_model(name)
    model = model.to(DEV).eval()
    cache = {}

    def batches(key):  # decode once, reuse for every sweep point
        if key not in cache:
            ix, cache[key] = split[key], []
            for i in range(0, len(ix), args.batch):
                part = ix[i : i + args.batch]
                x = torch.stack([transform(Image.open(files[j]).convert("RGB")) for j in part])
                cache[key].append((x.half(), torch.tensor([label[j] for j in part])))
        return ((x.to(DEV).float(), y.to(DEV)) for x, y in cache[key])

    @torch.no_grad()
    def run_calibration():
        for x, _ in batches("calib"):
            model(x)

    @torch.no_grad()
    def evaluate():
        right = n = 0
        for x, y in batches("eval"):
            right += int((model(x).argmax(-1) == y).sum())
            n += len(y)
        return {"top1": right / n}

    sites = resnet_sites(model) if name.startswith("tv_") else transformer_sites(model)
    return model, sites, run_calibration, evaluate


def vision_model(name):
    if name.startswith("tv_"):  # tv_<arch>:<weights enum>
        import torchvision

        arch, weights = name[3:].split(":")
        w = torchvision.models.get_weight(weights)
        return torchvision.models.get_model(arch, weights=w), w.transforms()
    import timm

    m = timm.create_model(name, pretrained=True)
    return m, timm.data.create_transform(**timm.data.resolve_data_config({}, model=m))


# -- driver --------------------------------------------------------------------------------
def sweep(model, sites, run_calibration, evaluate, keeps):
    total = count(model)
    owners = {id(s.owner): s.owner for s in sites}.values()
    tic = time.monotonic()
    gram_list = grams(sites, run_calibration)
    unused = [s for s, g in zip(sites, gram_list, strict=True) if g is None]
    sites = [s for s, g in zip(sites, gram_list, strict=True) if g is not None]
    gram_list = [g for g in gram_list if g is not None]
    scores = [unit_scores(s, g) for s, g in zip(sites, gram_list, strict=True)]
    record = {
        # MLPs the forward pass never reaches: deletable exactly, left in place here
        "unused_sites": [s.name for s in unused],
        "unused_parameters": sum(p.numel() for s in unused for p in s.owner.parameters()),
        "parameters": total,
        "site_parameters": sum(p.numel() for o in owners for p in o.parameters()),
        "sites": [s.name for s in sites],
        "calibration_seconds": time.monotonic() - tic,
        "energy": energy_profile(scores),
        "base": evaluate(),
        "runs": [],
    }
    print("base", record["base"], flush=True)
    saved = snapshot(sites)
    plan = [("uniform", k, True, None) for k in keeps] + [("global", k, True, None) for k in keeps]
    plan += [("uniform", k, False, None) for k in CONTROL_KEEP]
    plan += [("uniform", k, False, 0) for k in CONTROL_KEEP]
    for how, keep, refit, seed in plan:
        t0 = time.monotonic()
        widths = apply(sites, gram_list, scores, keep, how, refit, seed)
        run = {
            "allocation": how,
            "keep": keep,
            "refit": refit,
            "selection": "energy" if seed is None else "random",
            "parameters": count(model),
            "removed_fraction": 1 - count(model) / total,
            "widths": widths,
            **evaluate(),
            "seconds": time.monotonic() - t0,
        }
        record["runs"].append(run)
        print({k: v for k, v in run.items() if k != "widths"}, flush=True)
        restore(sites, saved)
    record["after_restore"] = evaluate()  # should equal base: the restore is exact
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("family", choices=("llm", "vision"))
    p.add_argument("model")
    p.add_argument("--seq", type=int, default=2048)
    p.add_argument("--calib", type=int)
    p.add_argument("--ppl-windows", type=int, default=64)
    p.add_argument("--mc", type=int, default=1000)
    p.add_argument("--batch", type=int)
    p.add_argument("--data", help="where to unpack ImageNetV2 (default: next to the download)")
    p.add_argument("--keep", type=float, nargs="+", default=list(KEEP))
    args = p.parse_args()
    llm = args.family == "llm"
    args.calib = args.calib or (128 if llm else 2000)
    args.batch = args.batch or (4 if llm else 100)
    torch.manual_seed(0)
    tic = time.monotonic()
    model, sites, run_calibration, evaluate = (llm_setup if llm else vision_setup)(args.model, args)
    print(f"{args.model}: {count(model) / 1e6:.1f}M parameters, {len(sites)} sites", flush=True)
    record = {"model": args.model, "family": args.family, "args": vars(args)}
    record.update(sweep(model, sites, run_calibration, evaluate, tuple(args.keep)))
    record["seconds"] = time.monotonic() - tic
    record["device"] = torch.cuda.get_device_name() if DEV.type == "cuda" else "cpu"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
