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
