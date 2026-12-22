"""Plan item 3: which target the 23-coefficient prefix route should learn, and where it holds.

All fits use the lab's calibration rows (stream rows 592-656) and the step-256 student:

  mix_<a>    target a * teacher + (1 - a) * observed label, a in {0, .25, .5, .75, 1}.
             a=0 is the study's labels-only fit, a=1 its teacher fit.
  protected  teacher fit with each row's prefix mass held fixed (the study's protected arm)
  mass       teacher-fitted redistribution within the prefix (the protected fit) with the
             prefix's total mass from a logistic predictor fitted to observed labels
  mass_hard  the same two-stage fit with the within-prefix part also fitted to labels

By the chain rule for KL, a prediction's loss splits exactly into the binary choice of how
much mass the prefix gets and the conditional choice within it, so the two stages can take
different targets. The mixture weight is chosen by development perplexity (rows 48-80).
A variant is retained only if its perplexity beats mix_0, the same route fitted to labels on
identical rows, on held-out slices.

Slices: the study's WikiText-2 test rows and Shakespeare rows; one stretch of WikiText-2 test
at 128, 512 and 1024 tokens of context; CPython source; German and French book text. On
WikiText the change is also split by label type (numerals, capitalized word starts, other)
and for the quarter of rows with the fewest labels already in the prefix.

Run from the lab work directory with the text PYTHONPATH (lab.sh language).
Writes next/language.json.
"""

import hashlib
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from analyze import paired
from language import encode
from language_run import stats
from text_kd import CACHE, ROOT, inputs, read, reserved, save
from transformers import AutoTokenizer

from substill.compression.llama_absorb import gamma_fold_llama
from substill.compression.prefix import (
    fit_prefix,
    preserve_prefix_mass,
    set_prefix_mass,
    sparse_gain,
)

NEXT = Path("next")
MIX = [0.0, 0.25, 0.5, 0.75, 1.0]
CPYTHON = "https://raw.githubusercontent.com/python/cpython/v3.12.0/Lib/"
CODE_FILES = ["argparse.py", "dataclasses.py", "difflib.py", "textwrap.py", "json/decoder.py"]
BOOKS = "https://huggingface.co/datasets/Helsinki-NLP/opus_books/resolve/main/"
BOOK_FILES = {"german": ("de-en", "de"), "french": ("en-fr", "fr")}


def mix_name(a):
    return f"mix_{a:g}"


def download(url, path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            path.write_bytes(r.read())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(ids, width, count):
    ids = ids[: ids.numel() // width * width].view(-1, width)
    assert len(ids) >= count, (len(ids), count)
    return ids[:count].clone()


def slices(tok, teacher):
    """New evaluation rows with the teacher's final states; sources and digests."""
    out, sources = {}, {}
    lines = pq.read_table(Path("data/wiki/test.parquet"))["text"].to_pylist()
    wiki = tok("\n".join(t for t in lines if t.strip()), return_tensors="pt").input_ids[0]
    span = wiki[: 48 * 512]  # the same text at three context lengths
    for width in (128, 512, 1024):
        out[f"wiki_ctx{width}"] = span.view(-1, width).clone()
    text = []
    for name in CODE_FILES:
        path = Path("next_data/cpython") / name
        sources["cpython/" + name] = download(CPYTHON + name, path)
        text.append(path.read_text())
    out["code"] = rows(tok("\n".join(text), return_tensors="pt").input_ids[0], 128, 128)
    for label, (pair, lang) in BOOK_FILES.items():
        path = Path("next_data/opus_books") / pair / "train.parquet"
        url = BOOKS + pair + "/train-00000-of-00001.parquet"
        try:
            sources[f"opus_books/{pair}"] = download(url, path)
        except OSError as err:  # record and continue: one missing slice should not void the rest
            sources[f"opus_books/{pair}"] = f"unavailable: {err}"
            continue
        sentences = [t[lang] for t in pq.read_table(path)["translation"].to_pylist()]
        out[label] = rows(tok("\n".join(sentences), return_tensors="pt").input_ids[0], 128, 128)
    hidden = {k: encode(teacher, x) for k, x in out.items()}
    return {k: (out[k], hidden[k]) for k in out}, sources


def row_features(a):
    """Per-prediction inputs to the mass predictor: base log odds of the prefix, the
    conditional mean of each feature over the prefix and each feature's maximum."""
    q = a["q"].double()
    X = a["X"].double()
    m = q.sum(-1).clamp(1e-12, 1 - 1e-12)
    mean = ((q / m[..., None])[..., None] * X).sum(-2)
    return torch.cat([(m / (1 - m)).log()[..., None], mean, X.amax(-2)], -1)


def fit_logistic(Z, y, ridge=1e-3, steps=50):
    """Ridge logistic regression by damped Newton on standardized inputs."""
    mu, sd = Z.mean(0), Z.std(0).clamp_min(1e-8)
    A = torch.cat([torch.ones(len(Z), 1, dtype=Z.dtype), (Z - mu) / sd], 1)
    w = torch.zeros(A.shape[1], dtype=Z.dtype)

    def loss(w):
        z = A @ w
        return float((torch.nn.functional.softplus(z) - y * z).mean() + ridge * w @ w / 2)

    for _ in range(steps):
        p = torch.sigmoid(A @ w)
        g = A.T @ (p - y) / len(A) + ridge * w
        if g.abs().max() < 1e-10:
            break
        H = (A * (p * (1 - p))[:, None]).T @ A / len(A)
        H.diagonal().add_(ridge)
        step = torch.linalg.solve(H, g)
        scale, before = 1.0, loss(w)
        while loss(w - scale * step) > before and scale > 1e-6:
            scale /= 2
        w = w - scale * step
    return {"mu": mu, "sd": sd, "w": w}


def predict_logit(model, Z):
    A = torch.cat([torch.ones(len(Z), 1, dtype=Z.dtype), (Z - model["mu"]) / model["sd"]], 1)
    return A @ model["w"]


def mass_shift(q, cond, logit):
    """set_prefix_mass on every prediction whose prefix holds less than all the mass."""
    flat = q.shape[-1]
    q2, c2, t2 = q.reshape(-1, flat), cond.reshape(-1, flat), logit.reshape(-1)
    mask = q2 > 0
    logq = q2.log()
    out = preserve_prefix_mass(logq, mask, c2)
    ok = torch.logsumexp(logq.masked_fill(~mask, -torch.inf), -1) < math.log1p(-1e-6)
    out[ok] = set_prefix_mass(logq[ok], mask[ok], c2[ok], t2[ok])
    return out.view_as(q)


def fit(a):
    X, q, p, hit = a["X"], a["q"], a["p"], a["label"].float()
    theta = {mix_name(w): fit_prefix(X, q, w * p + (1 - w) * hit) for w in MIX}
    theta["protected"] = fit_prefix(X, q, p, preserve_mass=True)
    theta["protected_hard"] = fit_prefix(X, q, hit, preserve_mass=True)
    Z = row_features(a).flatten(0, 1)
    mass = fit_logistic(Z, hit.any(-1).flatten().double())
    return theta, mass


def shifts(a, theta, mass):
    q = a["q"].double()
    X = a["X"].double()
    out = {k: X @ v for k, v in theta.items() if k.startswith("mix_")}
    out["protected"] = preserve_prefix_mass(q.log(), q > 0, X @ theta["protected"])
    logit = predict_logit(mass, row_features(a).flatten(0, 1)).view(q.shape[:-1])
    out["mass"] = mass_shift(q, X @ theta["protected"], logit)
    out["mass_hard"] = mass_shift(q, X @ theta["protected_hard"], logit)
    return out


@torch.no_grad()
def evaluate(m, x, h, W, theta, mass, group, labels=None):
    """Per-row NLL and KL for each arm; per-token NLL changes when labels are requested."""
    rec = {"base": {"rows": [], "kl_rows": []}}
    tokens = {"base": [], "hit": [], "label": []}
    for xs, hs in zip(x.split(group), h.split(group), strict=True):
        a = stats(m, xs, hs, W)
        q = a["q"].double()
        hit = a["label"].float()
        arms = shifts(a, theta, mass)
        nll, kl = a["nll"].double(), a["kl"].double()
        rec["base"]["rows"] += nll.mean(1).tolist()
        rec["base"]["kl_rows"] += kl.mean(1).tolist()
        if labels is not None:
            tokens["base"].append(nll)
            tokens["hit"].append(hit.any(-1))
            tokens["label"].append(xs[:, 1:])
        for k, b in arms.items():
            new_nll = nll - sparse_gain(q, hit, b)
            new_kl = kl - sparse_gain(q, a["p"].double(), b)
            r = rec.setdefault(k, {"rows": [], "kl_rows": []})
            r["rows"] += new_nll.mean(1).tolist()
            r["kl_rows"] += new_kl.mean(1).tolist()
            if labels is not None:
                tokens.setdefault(k, []).append(new_nll)
        del a
    for r in rec.values():
        r["ppl"] = math.exp(float(np.mean(r["rows"])))
        r["kl"] = float(np.mean(r["kl_rows"]))
    if labels is not None:
        rec["_tokens"] = {k: torch.cat(v) for k, v in tokens.items()}
    return rec


def categories(tokens, kind, width=8):
    """Mean NLL by label category and on low-repeat rows, with an 8-row block bootstrap."""
    label = tokens["label"]
    groups = {
        "numeral": kind["numeral"][label],
        "capitalized": kind["capital"][label],
        "other": ~(kind["numeral"][label] | kind["capital"][label]),
    }
    seen = tokens["hit"].double().mean(1)
    low = seen <= seen.quantile(0.25)
    groups["few_repeats"] = low[:, None].expand_as(label)
    arms = [k for k in tokens if k not in ("hit", "label")]
    rng = np.random.default_rng(14319)
    out = {}
    for name, mask in groups.items():
        count = mask.double().sum(1).numpy()
        sums = {k: (tokens[k] * mask).sum(1).numpy() for k in arms}
        blocks = len(count) // width
        c = count[: blocks * width].reshape(blocks, width).sum(1)
        s = {k: v[: blocks * width].reshape(blocks, width).sum(1) for k, v in sums.items()}
        draw = rng.integers(0, blocks, size=(20000, blocks))
        row = {"tokens": int(count.sum())}
        for k in arms:
            row[k] = float(sums[k].sum() / count.sum())
            if k != "base":
                delta = (s[k][draw].sum(1) - s["base"][draw].sum(1)) / c[draw].sum(1)
                row[k + "_minus_base_ci"] = np.quantile(delta, [0.025, 0.975]).tolist()
        out[name] = row
    return out


def token_kinds(tok):
    pieces = tok.convert_ids_to_tokens(list(range(len(tok))))
    numeral = torch.tensor([any(ch.isdigit() for ch in p) for p in pieces])
    capital = torch.tensor([p.startswith("▁") and len(p) > 1 and p[1].isupper() for p in pieces])
    return {"numeral": numeral, "capital": capital}


def compare(rec, width):
    out = {}
    arms = [k for k in rec if not k.startswith("_")]
    for cand in arms:
        if cand == "base":
            continue
        for ctrl in ("base", "mix_0"):
            if cand == ctrl:
                continue
            a, b = rec[ctrl], rec[cand]
            out[f"{cand}_over_{ctrl}"] = {
                "ppl": paired(a["rows"], b["rows"], "log", width),
                "kl": paired(a["kl_rows"], b["kl_rows"], "mean", width),
            }
    return out


def strip(rec):
    return {k: v for k, v in rec.items() if not k.startswith("_")}


@torch.no_grad()
def main():
    torch.set_num_threads(16)
    NEXT.mkdir(exist_ok=True)
    tic = time.monotonic()
    m = read(ROOT / "lm_base_256")
    x, y, W = inputs()
    calib = stats(m, x[592:656], y[592:656], W)
    theta, mass = fit(calib)
    del calib
    dev = evaluate(m, x[48:80], y[48:80], W, theta, mass, 16)
    chosen = min(MIX, key=lambda a: dev[mix_name(a)]["ppl"])
    print("fits done", round(time.monotonic() - tic, 1), "chosen mix", chosen, flush=True)
    tok = AutoTokenizer.from_pretrained(Path("data/llama"), local_files_only=True)
    teacher = gamma_fold_llama(read(Path("data/llama")))
    new, sources = slices(tok, teacher)
    del teacher
    evals = {
        "wiki": (*reserved(CACHE, Path("data"), 2304, 256), 16, 8),
        "drama": (*torch.load(ROOT / "drama.pt", weights_only=True), 16, 8),
        "wiki_ctx128": (*new["wiki_ctx128"], 16, 8),
        "wiki_ctx512": (*new["wiki_ctx512"], 4, 2),
        "wiki_ctx1024": (*new["wiki_ctx1024"], 2, 1),
    }
    for k in ("code", "german", "french"):
        if k in new:
            evals[k] = (*new[k], 16, 8)
    kinds = token_kinds(tok)
    results = {}
    for name, (xs, hs, group, width) in evals.items():
        rec = evaluate(m, xs, hs, W, theta, mass, group, labels=name == "wiki")
        results[name] = {"arms": strip(rec), "comparisons": compare(rec, width), "block": width}
        if name == "wiki":
            results[name]["categories"] = categories(rec["_tokens"], kinds)
        print(
            name,
            round(time.monotonic() - tic, 1),
            {k: round(v["ppl"], 3) for k, v in strip(rec).items()},
            flush=True,
        )
    held_out = [k for k in results if k != "wiki_ctx128"]
    retained = {
        arm: all(
            results[s]["comparisons"][f"{arm}_over_mix_0"]["ppl"]["ci"][0] > 0 for s in held_out
        )
        for arm in ["mass", "mass_hard", "protected", mix_name(chosen), "mix_1"]
        if arm != "mix_0"
    }
    save(
        NEXT / "language.json",
        {
            "fits": {k: v.tolist() for k, v in theta.items()},
            "mass_model": {k: v.tolist() for k, v in mass.items()},
            "dev": strip(dev),
            "chosen_mix": chosen,
            "slices": results,
            "retained_over_labels_only": retained,
            "retention_rule": "95% interval of the perplexity reduction over mix_0 above zero "
            "on every held-out slice",
            "sources": sources,
            "seconds": time.monotonic() - tic,
        },
    )


if __name__ == "__main__":
    main()
