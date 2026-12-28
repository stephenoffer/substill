# Exchange: choosing MLP units by the error left after the refit

`substill.energy_units` ranks an MLP's hidden units by the output energy each writes alone,
`E[a_j^2] ||W[:, j]||^2`, and `refit_writer` then refits the down-projection for the survivors.
The ranking ignores that two units can write the same thing: it keeps both copies, and the refit
cannot bring back a direction nobody kept. `substill.compression.exchange` (from an outside
review, "Substill correlation study", 27 December 2026) chooses units by the error left
**after** the refit instead:

- `exchange_units(initial="obs", damping="shrinkage", rounds=0)` ranks each unit by the cost
  of deleting it while every other unit is free to compensate, `||W[:, j]||^2 / [K^-1]_jj` with
  `K = A + ridge * diag(A)`, then refits the survivors jointly.
- `rounds > 0` then tries exact drop/add exchanges, each scored by a Schur complement and
  accepted only if the refitted objective falls.
- `allocate_neurons` gives each layer its own width under the same total, from
  `E[a_j^2] * sum_o s_o W_oj^2`, with `s` the next-token loss gradient's mean square at the
  MLP's output.

On SmolLM2-135M (CPU, 48 WikiText-2 windows of 128 tokens, three calibration draws), per-layer
widths plus `obs` cut perplexity 9.6% against the current path, and 2.1% against per-layer
widths with the current refit at ridge 0.1; swaps added nothing over `obs`. This experiment
asks whether that holds at the survey's scale, on the models substill is measured on.

`run.py` uses the junk survey's data, models and scoring (`scripts/junk/sweep.py`): 128 C4
windows of 2,048 tokens for calibration, WikiText-2 perplexity on 64 windows of 2,048 tokens,
ARC-Easy and HellaSwag (1,000 items each) as quality, the share of the original's accuracy
above chance; 2,000 ImageNetV2 images to calibrate and the other 8,000 to score vision models.
Nothing is trained. Every arm keeps the same number of units in every layer (blocks of 32),
except `alloc+`, which keeps the same total.

| Arm | Units | Writer |
|---|---|---|
| `energy:0.01` | energy ranking (the current path) | `refit_writer`, ridge 0.01 (its default) |
| `energy:0.1`, `energy:1` | energy ranking | `refit_writer`, ridge 0.1 or 1 |
| `obs:0.2` | single-deletion cost, shrunk Gram | joint refit, `ridge * diag(A)` |
| `swaps:0.2` | `obs`, then up to 3 rounds of exchanges | same |
| `alloc+energy:0.01`, `alloc+obs:0.2` | per-layer widths (LLMs only), then as above | as above |

Models: Qwen2.5-0.5B, Llama-3.2-1B and Gemma-3-1B (pt), keeping 75% and 50% of every MLP's
units; ViT-B/16 and ConvNeXt-B, the same two fractions.

SmolVLA gets the same comparison where the README's result comes from: every MLP of the
vision encoder, the text model and the action expert halved, on the capacity lab's frames and
noise (`scripts/capacity/vla_compress.py select`, stage `vla-select`), scored as the mean
squared difference from the full policy's actions on the 30 held-out test frames and the 30
later frames. Arms `energy:0.01` (the published 0.032), `energy:0.1`, `obs:0.2`, `swaps:0.2`.

**Rules (fixed before the runs):**

- **Selection.** `obs` replaces the energy ranking in the docs if it has lower WikiText-2
  perplexity than the best of the three `energy` ridges in at least 5 of the 6 LLM
  model-and-fraction pairs, with quality averaged over the six no lower, and higher top-1 in at
  least 3 of the 4 vision pairs. The best ridge is picked per pair on these same numbers, which
  favours the current path.
- **Swaps.** The docs recommend `rounds > 0` only if `swaps` beats `obs` on perplexity by more
  than 1% averaged over the six LLM pairs, and in at least 5 of them.
- **Allocation.** The docs recommend `allocate_neurons` only if `alloc+obs` beats `obs` on
  perplexity in at least 5 of the 6 LLM pairs, with quality averaged over the six no lower.
- **SmolVLA.** `obs` (or `swaps`) is the recommended start for the robot policy if its mean
  squared difference from the full policy is lower than the best `energy` ridge's on both the
  test and the later frames.
- If none of the selection, allocation and SmolVLA rules passes, the code stays out of the
  library.

**Added after the first results** (Qwen2.5-0.5B at 75%, ViT-B/16 and ConvNeXt-B), and not
part of the rules: `obs:0.01` and `swaps:0.01`. The study chose ridge 0.2 on 8,192
calibration rows; with the survey's 262,144 rows, the best `energy` ridge was the smallest,
0.01, on every finished pair, so the 0.2 arms may lose on regularization rather than on which
units they keep. These arms separate the two. The language-model jobs were rerun whole for
this and for a crash in the `alloc+` arms (the loss gradients were on the GPU, the Grams on
the CPU); the vision jobs ran only the two new arms.

**Confirmation rule (written 2026-12-28 02:03 UTC, after the vision and SmolVLA results for
all arms and before any language-model result for the 0.01 arms).** The 0.2 arms lost to the
energy refit on vision and SmolVLA, but at ridge 0.01 `swaps` beat `energy:0.01` on all four
vision pairs and lowered SmolVLA's test-frame error 30% [13, 42] (later frames 20% [-27, 51]).
Those numbers chose the ridge, so they cannot confirm it. One candidate,
`swaps:0.01` (`exchange_units(initial="obs", damping="shrinkage", ridge=0.01, rounds=3)`), is
judged against `energy:0.01`, the current default and the best `energy` ridge everywhere so
far, on data it has not been chosen on:

- **Language models:** lower WikiText-2 perplexity in at least 5 of the 6 pairs, with quality
  averaged over the six no lower.
- **Vision:** higher top-1 in at least 5 of 6 pairs on three models not yet run here: DeiT-B,
  Swin-B and CLIP ViT-B/16, at 75% and 50%.
- **SmolVLA:** lower mean squared difference from the full policy on both the test and the
  later frames, calibrated on the other half of the training frames (`train[1::2]` instead of
  `train[::2]`), the same arms otherwise.

`swaps:0.01` becomes a documented option for each family whose test it passes, and only
those; `obs:0.01` is reported beside it but not judged.

**Recovery rule for SmolVLA (written after the confirmation results, before the run).**
`swaps:0.01` passed on SmolVLA and on the three new vision models and failed on all six
language-model pairs. On SmolVLA its start, 0.022 on the test frames, is close to the published
policy after training (0.019). The question is whether the advantage survives the same
training. Two jobs run the capacity lab's two-stage recovery with four noise draws per frame
(`vla:multi`, published as 0.019 test and 0.008 later frames), one from the energy start and
one from the `swaps:0.01` start (`vla:multi-swaps`). `swaps:0.01` is the recommended start for
the robot policy if, after training, its mean squared difference from the full policy is lower
than the energy start's on both the test and the later frames. Otherwise the docs say the
advantage is only before training.

These are one run per pair, and with no training. A better start can vanish once the model is
distilled, which is a separate question: if a rule passes, the recovery check comes next, with
its own rule written here before it runs.

## Results (2026-12-28)

Every job ran on one L4 GPU; `run.py`'s results are in `results/` (`exch-*` first round,
`exch2-*` the reruns and added arms, `exch3-*` the confirmation models), SmolVLA's in
`results/exch*-vla.json`. The energy refit reproduces the published numbers: SmolVLA's halved
policy at 0.0316 (published 0.032), Llama-3.2-1B at half width 27.5 (survey 27.5).

WikiText-2 perplexity (quality kept, %), no training:

| Arm | Qwen2.5-0.5B 75% | Qwen2.5-0.5B 50% | Llama-3.2-1B 75% | Llama-3.2-1B 50% | Gemma-3-1B 75% | Gemma-3-1B 50% |
|---|---:|---:|---:|---:|---:|---:|
| `energy:0.01` | 18.63 (80.2) | 32.82 (55.0) | 15.26 (78.2) | 27.53 (54.6) | 17.06 (70.0) | 31.49 (45.6) |
| `energy:0.1` | 18.73 (79.7) | 33.28 (54.7) | 15.26 (77.4) | 27.92 (54.8) | 17.14 (69.0) | 31.98 (45.8) |
| `energy:1` | 19.25 (77.8) | 35.58 (53.1) | 15.55 (78.3) | 29.50 (54.6) | 17.66 (69.2) | 34.57 (43.8) |
| `obs:0.2` | 18.94 (82.4) | 40.80 (53.5) | 15.66 (77.1) | 27.79 (53.0) | 17.49 (69.6) | 36.97 (46.9) |
| `swaps:0.2` | 19.11 (83.4) | 33.37 (55.0) | 15.65 (78.3) | 28.21 (53.0) | 17.34 (70.6) | 37.81 (46.4) |
| `alloc+energy:0.01` | 17.30 (78.7) | 30.70 (55.2) | 15.12 (76.8) | 27.41 (53.1) | 17.55 (69.2) | 32.62 (45.5) |
| `alloc+obs:0.2` | 17.49 (87.1) | 30.24 (57.4) | 15.58 (76.4) | 27.32 (53.3) | 19.53 (69.0) | 38.73 (46.7) |
| `obs:0.01` | 38.56 (79.2) | 199.50 (46.0) | 16.28 (76.4) | 29.45 (51.7) | 20.30 (69.7) | 38.03 (46.9) |
| `swaps:0.01` | 19.04 (83.6) | 171.50 (51.3) | 16.14 (75.9) | 29.71 (53.6) | 20.15 (69.5) | 38.71 (46.7) |
| original | 12.54 | 12.54 | 9.51 | 9.51 | 10.47 | 10.47 |

ImageNetV2 top-1 (%), 8,000 held-out images, no training:

| Arm | ViT-B/16 75% | ViT-B/16 50% | ConvNeXt-B 75% | ConvNeXt-B 50% | DeiT-B 75% | DeiT-B 50% | Swin-B 75% | Swin-B 50% | CLIP ViT-B/16 75% | CLIP ViT-B/16 50% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `energy:0.01` | 73.56 | 67.04 | 74.65 | 63.30 | 65.29 | 57.79 | 73.10 | 63.98 | 74.52 | 65.35 |
| `energy:0.1` | 73.41 | 66.62 | 74.48 | 62.28 |  |  |  |  |  |  |
| `energy:1` | 73.29 | 64.85 | 73.66 | 56.62 |  |  |  |  |  |  |
| `obs:0.2` | 73.69 | 66.88 | 74.45 | 61.72 |  |  |  |  |  |  |
| `swaps:0.2` | 73.56 | 67.29 | 74.46 | 63.30 |  |  |  |  |  |  |
| `obs:0.01` | 73.70 | 67.03 | 74.69 | 62.96 | 65.30 | 57.51 | 73.12 | 64.44 | 74.22 | 62.79 |
| `swaps:0.01` | 73.81 | 67.35 | 74.79 | 64.54 | 65.58 | 57.95 | 73.11 | 64.54 | 74.38 | 66.12 |
| original | 75.59 | 75.59 | 76.39 | 76.39 | 71.33 | 71.33 | 75.99 | 75.99 | 76.51 | 76.51 |

SmolVLA, every MLP halved, no training: mean squared difference from the full policy's actions (reduction against `energy:0.01` with a 95% interval over the 30 episodes; positive is better):

| Calibration frames | Arm | Test frames | Later frames |
|---|---|---:|---:|
| `train[::2]` | `energy:0.01` | 0.0316 | 0.0230 |
| `train[::2]` | `energy:0.1` | 0.0382 -21% [-38, -8] | 0.0328 -43% [-60, -26] |
| `train[::2]` | `obs:0.2` | 0.0334 -6% [-28, +8] | 0.0278 -21% [-73, +12] |
| `train[::2]` | `swaps:0.2` | 0.0316 -0% [-19, +15] | 0.0247 -7% [-48, +17] |
| `train[::2]` | `obs:0.01` | 0.0258 +18% [+1, +33] | 0.0187 +19% [-19, +44] |
| `train[::2]` | `swaps:0.01` | 0.0221 +30% [+13, +41] | 0.0184 +20% [-26, +51] |
| `train[1::2]` | `energy:0.01` | 0.0310 | 0.0240 |
| `train[1::2]` | `swaps:0.01` | 0.0254 +18% [-1, +32] | 0.0180 +25% [-9, +49] |
| `train[1::2]` | `obs:0.01` | 0.0269 +13% [-3, +29] | 0.0183 +24% [-11, +49] |

Each arm's fitting time, summed over layers: 15-27 s for the energy refit on the 1B language
models, 80-95 s for `obs`, 160-250 s for `swaps`; 1-3 s, 4-6 s and 8-16 s on the vision models;
2 s and 21 s on SmolVLA.

**Rules:**

- **Selection, `obs:0.2`: fails.** It beat the best energy ridge on perplexity in 0 of 6
  language-model pairs (by 0.9% to 24% worse) and on top-1 in 1 of 4 vision pairs.
- **Swaps over `obs` at 0.2: fails.** 3 of 6 pairs better; the mean, +2.4%, comes from one pair
  (Qwen2.5-0.5B at half width, where `obs:0.2` itself did badly).
- **Allocation, `alloc+obs` over `obs`: fails,** 4 of 6 pairs (5 needed). It lost on
  Gemma-3-1B at both widths. With the energy refit, per-layer widths lowered perplexity on
  Qwen2.5-0.5B (6-7%) and slightly on Llama-3.2-1B (under 1%), and raised it on Gemma-3-1B (3-4%).
- **SmolVLA at ridge 0.2: fails.** `obs:0.2` was worse than `energy:0.01` on both frame sets;
  `swaps:0.2` tied on the test frames and was worse on the later ones.
- **Confirmation, `swaps:0.01`:** language models **fail**, 0 of 6, perplexity 2% to 5x worse
  (Qwen2.5-0.5B at half width: 171 against 33). Vision **passes**, 5 of 6 on the three new
  models (one of the five by a single image, Swin-B at 75%). SmolVLA **passes**: with the other
  half of the training frames, 18% lower on the test frames and 25% lower on the later ones,
  each interval reaching just past zero; with the first half, 30% and 20%.

So `exchange_units` joins the library with `swaps:0.01` as its defaults, documented for vision
models and robot policies only, and `allocate_neurons` stays here (`allocate.py`).

**What failed, and what is not known.** The study's ridge of 0.2 was tuned on 8,192 calibration
rows. On the survey's 262,144 the energy refit got worse as its ridge grew (0.01 was best in
every pair), and at 0.01 the same selection does better than at 0.2 in all four pairs of the two
vision models run at both, and on SmolVLA. At 0.01 the selection helps the vision models and
SmolVLA and hurts every language model. On Qwen2.5-0.5B `obs:0.01` collapses (perplexity 199 at
half width) while each layer's refit, measured on CPU with WikiText-2 calibration and C4 held
out, is only 7% worse than the energy refit's and its weights grow no more; the cause was not
found. The language models also disagree with each other on per-layer widths, so this equal-cost
allocation is not a safe default for them.

**Not measured.** Distillation after the new start, on language models (no rule passed) and on
SmolVLA (the recovery jobs above, pending). Closed-loop robot success. One run per pair, and
the vision gains are a fraction of a point.

## Round 4: language models (rule written 2026-12-28 05:42 UTC, before the runs)

**Why the language models might lose.** The energy refit regularizes every unit by one
ridge, 1% of the kept units' mean energy. `exchange_units` with `damping="shrinkage"` gives
each unit 1% of its own energy. A language model's MLPs have a few units with huge
activations, which set the mean, so the energy refit holds ordinary units much closer to their
original weights than the shrinkage does. `damping="fixed"` is the energy refit's ridge, and
no language-model run used it.

**Arms**, on Qwen2.5-0.5B, Llama-3.2-1B and Gemma-3-1B at 75% and 50% (`LLM_ROUND4`), each
against `energy:0.01` run in the same job:

| Arm | What it tests |
|---|---|
| `obs-fixed:0.01`, `swaps-fixed:0.01` | the selection with the energy refit's ridge |
| `sens+swaps-fixed:0.01` | the same, weighting each output by its next-token loss gradient |
| `obs/uniform:0.01` | the shrinkage selection, refitted with the energy refit (is it the units?) |
| `energy/shrink:0.01` | the energy units, refitted with shrinkage (is it the refit?) |

**Rule.** A variant of the first three rows is a language-model candidate if its WikiText-2
perplexity is lower than `energy:0.01`'s in at least 5 of the 6 pairs and its mean quality is
not lower. The candidate is the one with the lowest mean perplexity ratio among those passing.
These models were used to pick the arm, so the candidate must then pass the same rule on
three language models no earlier round used (Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-1B; their
jobs run all three variants at once to save time, and only the candidate is judged). If it
passes, the library's defaults depend on the model: language models get the candidate,
vision models and robot policies keep `swaps:0.01`. If none passes, language models keep
`energy_units` and `refit_writer`, and say so.

## Round 5: dropping units a block at a time (rule written 2026-12-28 06:07 UTC, before the runs)

**What round 4 showed before it finished.** On Qwen2.5-0.5B the damage comes with the units,
not the refit: the `obs` units refitted the energy way lose as much as with their own refit,
and the energy units refitted with shrinkage equal the energy refit. A local CPU pilot (Qwen2.5-0.5B,
half width, 65,536 C4 rows, 32 WikiText-2 windows of 1,024 tokens) agreed. The likely cause is
the ranking: each unit is scored by what deleting it alone would cost with every other unit
present, so two units that carry the same signal both look free, and both go. Three rounds of
swaps repair at most 192 of the ~2,400 units a layer drops. `initial="greedy"` drops units in
64 blocks instead, updating every cost after each block (exact on small problems against brute
force, `tests/compression/test_exchange.py`). In the pilot it brought half-width perplexity
from 45.8 (`obs`) to 39.1, against 38.7 for the energy refit.

**Arms.** Language models (the round-4 three and Qwen2.5-1.5B, SmolLM2-1.7B, OLMo-2-1B, at
75% and 50%): `energy:0.01`, `greedy:0.01`, `gswaps:0.01` (greedy, then three rounds of swaps),
`sens+greedy:0.01` (weighted by each output's next-token loss gradient). Vision (ViT-B/16,
ConvNeXt-B, DeiT-B, Swin-B, CLIP ViT-B/16) and SmolVLA (both calibration halves,
`vla-select-greedy`): `energy:0.01`, `swaps:0.01`, `greedy:0.01`, `gswaps:0.01`.

**Rules.**

- *Language models.* An arm passes if its WikiText-2 perplexity is lower than `energy:0.01`'s
  in at least 10 of the 12 pairs, and in at least 5 of the 6 pairs of the three models no
  earlier round used, with mean quality not lower. If more than one passes, the lowest mean
  perplexity ratio wins, and it becomes the language-model default of `shrink_mlps`. If none
  passes, language models keep the energy refit.
- *Vision and robot policies.* `greedy` or `gswaps` replaces `swaps:0.01` as their default if
  it has higher top-1 than `swaps:0.01` in at least 7 of the 10 vision pairs and lower SmolVLA
  error on both frame sets with both calibration halves. Otherwise `swaps:0.01` stays.


## Results, rounds 4 and 5 and the SmolVLA recovery (2026-12-28)

Files: `exch4-*` (round 4, the first three language models), `exch5-*` (round 4's variants on the
three new language models), `exch6-*` (round 5), `exch6-vla-{a,b}.json` (round 5 on SmolVLA,
calibrated on `train[::2]` and `train[1::2]`), `exch-vla-rec-{energy,swaps}.json` (the recovery
pair). No job log has a traceback. Each arm is judged against `energy:0.01` from its own job.

**Round 4: no candidate.** WikiText-2 perplexity:

| Arm | Qwen2.5-0.5B 75% | 50% | Llama-3.2-1B 75% | 50% | Gemma-3-1B 75% | 50% | Lower in |
|---|---:|---:|---:|---:|---:|---:|---:|
| `energy:0.01` | 18.63 | 32.82 | 15.26 | 27.53 | 17.06 | 31.49 | |
| `obs-fixed:0.01` | 41.16 | 216.47 | 16.42 | 30.42 | 20.54 | 38.09 | 0 of 6 |
| `swaps-fixed:0.01` | 19.60 | 177.77 | 16.32 | 30.77 | 20.24 | 38.96 | 0 of 6 |
| `sens+swaps-fixed:0.01` | 18.90 | 62.10 | 16.23 | 28.07 | 20.35 | 41.30 | 0 of 6 |
| `obs/uniform:0.01` | 37.70 | 203.86 | 16.35 | 29.88 | 20.29 | 38.08 | |
| `energy/shrink:0.01` | 18.63 | 32.86 | 15.24 | 27.25 | 17.05 | 31.53 | |

The two diagnostic rows settle the question round 4 asked: the energy units refitted with
shrinkage match the energy refit (within 1% everywhere), and the `obs` units refitted the
energy way lose as badly as with their own refit. The damage comes from which units are kept,
not from the refit's ridge. On the three new models the first three rows were lower in 1, 2
and 1 of 6 pairs.

**Round 5, language models: fails.** No arm reaches 10 of 12.

| Arm | Lower than `energy:0.01` in | New models | Mean perplexity ratio | Mean quality change |
|---|---:|---:|---:|---:|
| `greedy:0.01` | 3 of 12 | 3 of 6 | 1.050 | +1.1 |
| `gswaps:0.01` | 2 of 12 | 2 of 6 | 1.053 | +1.3 |
| `sens+greedy:0.01` | 4 of 12 | 2 of 6 | 1.058 | +0.2 |

Dropping units a block at a time fixes the collapse on Qwen2.5-0.5B (half width 32.85 against
`obs`'s 199.5, energy 32.82) but does not beat the energy ranking: both block-wise arms are 5–8%
worse on Llama-3.2-1B, 15–28% worse on Gemma-3-1B and up to 8% worse on OLMo-2-1B, within 1% on
Qwen2.5-0.5B and SmolLM2-1.7B, and 1–3% better only on Qwen2.5-1.5B. Language models keep
`energy_units` and `refit_writer`.

**Round 5, vision and SmolVLA: both block-wise arms pass.** ImageNetV2 top-1 (%):

| Model | Keep | `energy:0.01` | `swaps:0.01` | `greedy:0.01` | `gswaps:0.01` |
|---|---|---:|---:|---:|---:|
| ViT-B/16 | 75% | 73.56 | 73.81 | 73.71 | 73.72 |
| | 50% | 67.04 | 67.35 | 67.97 | 68.08 |
| ConvNeXt-B | 75% | 74.65 | 74.79 | 74.60 | 74.71 |
| | 50% | 63.30 | 64.54 | 65.51 | 65.48 |
| DeiT-B | 75% | 65.29 | 65.58 | 65.64 | 65.66 |
| | 50% | 57.79 | 57.95 | 59.15 | 59.21 |
| Swin-B | 75% | 73.10 | 73.11 | 72.99 | 73.00 |
| | 50% | 63.98 | 64.54 | 65.19 | 65.18 |
| CLIP ViT-B/16 | 75% | 74.52 | 74.38 | 74.54 | 74.59 |
| | 50% | 65.35 | 66.12 | 67.16 | 67.14 |

`greedy` and `gswaps` each beat `swaps:0.01` in 7 of the 10 pairs (the bar). Against
`energy:0.01`, `gswaps` is higher in 9 of 10, by 0.82 points on average and up to 2.18
(ConvNeXt-B at half width); the one loss is Swin-B at 75%, by 0.10.

SmolVLA, every MLP halved, no training: mean squared difference from the full policy's actions,
with the reduction against `energy:0.01` and its paired 95% bootstrap interval over the 30
episodes:

| Calibration | Arm | Test frames | Later frames |
|---|---|---:|---:|
| `train[::2]` | `energy:0.01` | 0.0316 | 0.0230 |
| | `swaps:0.01` | 0.0221, 30% [13, 41] | 0.0184, 20% [−26, 51] |
| | `greedy:0.01` | 0.0215, 32% [13, 45] | 0.0134, 42% [13, 59] |
| | `gswaps:0.01` | 0.0186, 41% [22, 52] | 0.0131, 43% [15, 59] |
| `train[1::2]` | `energy:0.01` | 0.0310 | 0.0240 |
| | `swaps:0.01` | 0.0254, 18% [−1, 32] | 0.0180, 25% [−8, 48] |
| | `greedy:0.01` | 0.0247, 20% [−6, 40] | 0.0134, 44% [21, 58] |
| | `gswaps:0.01` | 0.0211, 32% [10, 47] | 0.0132, 45% [22, 59] |

Both block-wise arms are lower than `swaps:0.01` on both frame sets with both halves, so both
pass. The rule did not say how to choose between two passing arms. We take `gswaps`
(`exchange_units(initial="greedy", rounds=3)`): it is lower than `greedy` on all four SmolVLA
frame sets and higher in 7 of the 10 vision pairs, and against `swaps:0.01` its SmolVLA error is
16–17% lower on the test frames (intervals [−0.1, 26] and [1, 30]) and 27–29% lower on the later
ones ([10, 44] and [10, 41]). It becomes the default of
`exchange_units` and of `shrink_mlps` for vision models and robot policies. It costs about twice
`greedy`'s fitting time: 30 s for all of SmolVLA's MLPs against 16 (`swaps` 21, energy 2), and
13 s against 7 on ViT-B/16.

**SmolVLA recovery: the advantage is only before training.** After the capacity lab's two-stage
distillation with four noise draws per frame, the `swaps:0.01` start ends at 0.0182 on the test
frames against the energy start's 0.0192 (5% lower, [−22, 31]) and at 0.0081 on the later frames
against 0.0079 (2% higher, [−32, 23]). The rule needed lower on both, so it fails: the docs say the
gain is in the start. This was measured with `swaps:0.01`, before `gswaps` existed; whether the
larger `gswaps` start survives training is not measured.
