# Paired: fitting each MLP writer on what the narrowed network feeds it

`shrink_mlps` and the guide's loop refit every down-projection on the **original** model's
activations, each layer on its own (`refit_writer`). Once earlier layers are narrowed, a kept
unit sees different inputs from those it was fitted on. An outside review ("Substill paired
study", 27 December 2026, on d5811280) keeps the same units but fits each writer block by block
on the narrowed prefix's own activations, toward a target that also asks the layer to repair
part of the drift it receives:

    (1 - beta) * y_local + beta * y_teacher + alpha * (r_teacher - r_student) - bias

`y_local` is the original MLP's write on the narrowed prefix, `y_teacher` its write on the
original prefix, `r` the residual stream entering the MLP, anchored to the kept columns with a
ridge (`paired.py`, the review's solver and a batched version of its example). With beta = alpha
= 0 this is sequential recalibration; the review's recipe is beta = 0.25, alpha = 0.125.

On CPU, with 8,192 C4 positions to calibrate, ridge 0.2 and half of every MLP kept, the review
measured WikiText-2 perplexity 15.5% lower than the energy refit on Qwen2.5-0.5B
(66.3 against 78.5) and 7.6% lower on SmolLM2-135M, and 5.8% and 4.8% lower than sequential
recalibration at the same ridge. Its 256-question ARC-Easy sample showed no accuracy gain.
The exchange experiment found that a CPU result at that scale can fail at the survey's 262,144
calibration rows, so this asks the question there.

The review's library fixes (padding, `keep=1`, index types, zero ridge, the recorder) went into
substill directly, each with a test that failed before; its guide section, example and public
`refit_paired_writer` wait on this experiment.

## Setup (`run.py`)

The junk survey's data and scoring (`scripts/junk/sweep.py`): 128 C4 windows of 2,048 tokens
to calibrate, WikiText-2 perplexity on 64 windows of 2,048 tokens, ARC-Easy and HellaSwag (1,000
items each) as quality, the share of the original's accuracy above chance. Every arm keeps the
same units, the energy ranking on the original model's Gram, the same number in every layer
(75% and 50%, blocks of 32). Nothing is trained. Each arm also reports perplexity on 16 more C4
windows from documents calibration did not use (`c4_val_ppl`).

| Arm | Writer |
|---|---|
| `energy:r` | `refit_writer` on the original model's Gram, each layer on its own (the current path) |
| `local:r` | block by block on the narrowed prefix, target `y_local` (beta 0, alpha 0) |
| `partial:r` | block by block on the narrowed prefix, beta 0.25, alpha 0.125 |

each at ridge `r` = 0.01 and 0.1. The run checks that replaying the blocks reproduces the
ordinary forward pass of both the original and the narrowed model on the first batch (it
stops otherwise; a replay bug once corrupted a whole run).

Models: Qwen2.5-0.5B, Llama-3.2-1B, Qwen2.5-1.5B and SmolLM2-1.7B: the families whose MLP write
is added to the residual stream unscaled (Gemma and OLMo-2 normalize it first, which the target
does not model).

## Rule (fixed before the runs, 2026-12-28)

For each model and keep fraction (8 pairs) and each method, the ridge is the one of 0.01 and 0.1
with the lower held-out C4 perplexity. With those ridges, `partial` passes if:

- its WikiText-2 perplexity is lower than both `energy`'s and `local`'s in at least 7 of the 8
  pairs,
- its geometric-mean WikiText-2 perplexity over the 8 pairs is at least 3% below `energy`'s, and
- its mean quality over the 8 pairs is no lower than `energy`'s.

If it passes, `refit_paired_writer` and a block-by-block option join the library for language
models, and the recovery check comes next: the same distillation from the `energy` and
`partial` starts, with its own rule written here before it runs. If it fails, the code stays
here and the docs keep the energy refit. `local` is reported against `energy` but not judged.

## Results (2026-12-28): passes

One L40S per model (`pair-*`); no job log has a traceback, both replays matched the ordinary
forward pass exactly (difference 0) in every block-by-block arm, and restoring the original
weights gave back the original scores. Held-out C4 chose ridge 0.01 for every method in every
pair, so the table shows the 0.01 arms. WikiText-2 perplexity (quality kept, %), no training:

| Model | Keep | `energy` | `local` | `partial` | `partial` against `energy` |
|---|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | 75% | 18.64 (78.5) | 18.59 (78.7) | **18.30** (80.6) | 1.8% lower |
| | 50% | 32.85 (55.4) | 33.20 (57.9) | **30.42** (56.9) | 7.4% lower |
| Llama-3.2-1B | 75% | 15.25 (79.0) | 15.30 (78.3) | **15.00** (79.3) | 1.7% lower |
| | 50% | 27.53 (55.3) | 28.42 (54.9) | **26.02** (56.2) | 5.5% lower |
| Qwen2.5-1.5B | 75% | **14.51** (70.8) | 14.49 (70.8) | 14.51 (71.6) | level (14.511 against 14.507) |
| | 50% | 26.40 (46.7) | 26.65 (45.5) | **25.99** (46.8) | 1.6% lower |
| SmolLM2-1.7B | 75% | 13.70 (76.2) | 13.72 (77.3) | **13.46** (77.7) | 1.8% lower |
| | 50% | 23.15 (56.4) | 23.55 (57.7) | **21.24** (55.0) | 8.3% lower |

**Rule:** `partial` is lower than both `energy` and `local` in 7 of the 8 pairs (bar 7; the
exception is Qwen2.5-1.5B at 75%, where it is level with `energy`), its geometric-mean
perplexity is 3.5% below `energy`'s (bar 3%), and its mean quality is 0.7 points higher (bar:
not lower). It passes. The gain grows with the cut: 1.7–1.8% at 75% on three models, 5.5–8.3% at
half width on three. `local` alone, fitting on the narrowed prefix toward the original MLP's write
there, is worse than `energy` in 6 of 8 pairs: the gain comes from the target's teacher write and
drift repair, not from refitting on the narrowed inputs. Quality moves within the benchmarks'
noise either way (SmolLM2-1.7B at half width is 1.4 points lower, Qwen2.5-0.5B at 75% 2.1
higher). Fitting all MLPs block by block took 9–52 s on one L40S, two to three times the energy
refit.

So the paired refit joins the library as an option of `shrink_mlps` for language models (the
default stays the energy refit until the recovery check below), with `refit_paired_writer`
exported. One run per pair, no training.

## Recovery check (rule written 2026-12-28, before the runs)

Does the paired start's lead survive distillation? `scripts/junk/llm_recover.py` gains an arm
`mlp_paired`: the units of its `mlp` arm (energy ranking, a third of the parameters removed
through MLP width), with the writers refitted by `shrink_mlps(refit="paired")` instead of
`refit_writer`; then both arms get the same forward-KL distillation (6,000 steps of 4 × 1,024
C4 tokens at lr 1e-5, data order 0). One job per model runs both arms: Llama-3.2-1B
(`prec-llama1b`) and Qwen2.5-1.5B (`prec-q15`, `--accum 4`). Earlier `mlp` runs at these settings
kept 67.4% and 69.7% (Llama-3.2-1B, two orders) and 64.0% (Qwen2.5-1.5B).

**Rule.** If, after training, `mlp_paired` has lower WikiText-2 perplexity than `mlp` on both
models and its mean quality is not lower, `refit="paired"` becomes `shrink_mlps`'s default for
language models whose blocks it can replay. Otherwise the docs say the gain is in the start.

**Recovery result (2026-12-28): fails; the gain is in the start.** No job log has a traceback.
A third of the parameters removed through MLP width (Llama-3.2-1B keeps 49% of each MLP,
Qwen2.5-1.5B 56%), then the same 6,000 steps of distillation from each start:

| Model | Arm | One shot: perplexity (quality) | After distillation | Training |
|---|---|---:|---:|---:|
| Llama-3.2-1B | `mlp` | 28.09 (54.2%) | 18.111 (68.1%) | 46 min |
| | `mlp_paired` | **26.51** (55.1%) | 18.160 (68.5%) | 46 min |
| Qwen2.5-1.5B | `mlp` | 22.55 (52.1%) | 14.540 (64.5%) | 82 min |
| | `mlp_paired` | **22.42** (52.1%) | 14.543 (65.0%) | 82 min |

The paired start begins 5.6% and 0.6% lower in perplexity and ends level: 0.3% higher on Llama
and equal on Qwen, with quality 0.4 and 0.5 points higher, inside the benchmarks' noise. The rule
needed lower perplexity on both models, so it fails: `refit="paired"` stays an option, the
default stays the energy refit, and the docs say the gain holds only before training. This
matches what the exchange experiment found on SmolVLA: a better one-shot start that distillation
erases. One run per model.
