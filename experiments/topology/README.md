# Topology experiment: can multi-layer criteria find dead weight that substill misses?

Substill judges each weight by the output energy it writes in its own layer, `W_ij² E[x_j²]`,
zeroes the lowest in every row and refits the rest of the row by least squares. This experiment
asks whether criteria that look further, across time and across layers, find more dead weight
at the same sparsity. It is separate from the library: nothing here changes `substill/`.

The ideas, from the question that started it:

1. **A weight is dead if its signal never changes.** An input that is almost constant makes its
   weight write almost a constant, which a bias carries for free. The weight's value is in how
   much its contribution *varies*, not how large it is.
2. **A weight is dead if what it writes does not matter downstream.** A weight can write a lot
   into an output that later layers ignore or cancel. Judging it by its own layer's output
   misses that; judging it by the final prediction does not.
3. **Simpler relationships across layers.** If what a block computes is close to a linear
   function of what an earlier layer holds, a cheap linear map can stand in for it.
4. **Connections that grow and die over time,** as synapses do: prune weights that carry
   nothing and regrow connections where the training signal asks for one, possibly between
   distant layers, while the total number of weights only goes down.

`literature.md` reviews what neuroscience and machine learning say about each.

## What the literature says

`literature.md` has the full review, with references. The parts that shaped this design:

- **Brains remove unreliable inputs, not quiet ones.** Synapses that are out of step with
  competing inputs onto the same neuron are eliminated; silencing a whole junction does not
  eliminate its synapses, and sensory deprivation slows spine loss rather than speeding it.
  Each neuron's total input is held near a set point. That supports keeping substill's
  per-neuron (per-row) budget, and it is a reason to expect less from the `sensitive` arm.
- **Downstream-aware row weighting has a weak record in LLMs.** Wanda's ablation found per-row
  budgets beat letting rows compete. The full curvature version (LLM Surgeon) does win, at
  hundreds of times the cost.
- **The strongest lead is fitting the dense model's output.** Pruning layer by layer and fitting
  each layer to its own output lets errors pile up; fitting the dense model's output repairs
  them (Shin et al., EMNLP 2024, and GPTAQ's equivalent for quantization). That became the
  `dense-target` arm.
- **Replacing blocks with linear maps loses to weight pruning** at equal parameter count
  (ReplaceMe, LinearPatch keep 90-94% at 15-25% removed), so idea 3's block replacement is
  demoted to a measurement.
- **Prune-and-regrow without training (DSnoT) and gradual pruning schedules** give real gains
  on top of SparseGPT; they are phase 2 candidates.

## Phase 1: one-shot, against substill's weight pruning

`run.py` prunes every decoder linear layer of a dense LLM with each method below, layer by
layer, and evaluates without training. Calibration and evaluation are the junk survey's
(`scripts/junk/sweep.py`): 128 × 2,048 C4 tokens, WikiText-2 perplexity and the first 1,000
items of ARC-Easy and HellaSwag. Quality is mean accuracy above chance relative to the dense
model's, as on the survey page.

| Method | Mask | Refit against | Bias |
|---|---|---|---|
| `substill` | lowest `W²/[A⁻¹]ⱼⱼ` in each row | `A = E[xxᵀ]` | — |
| `centered` (idea 1) | lowest `W²/[C⁻¹]ⱼⱼ` in each row | `C = A − μμᵀ` | `+(W − W′)μ` |
| `global` (control) | lowest `W²/[A⁻¹]ⱼⱼ` in each 128-column block, rows compete | `A` | — |
| `sensitive` (idea 2) | lowest `sᵢ W²/[A⁻¹]ⱼⱼ` in each block | `A` | — |
| `sensitive+centered` | lowest `sᵢ W²/[C⁻¹]ⱼⱼ` in each block | `C` | `+(W − W′)μ` |
| `dense-target` (cross-layer) | substill's, on `W_c` | `Ã = E[x̃x̃ᵀ]` | — |
| `dense-target+centered` | substill's, on `W_c` | `C̃` | `+Wμ − W′μ̃` |
| `dense-writers` | `dense-target` for `o_proj` and `down_proj`, `substill` for the rest | | — |

`sᵢ = E[(∂L/∂yᵢ)²]` is how strongly the dense model's next-token loss reacts to output `i`
of the layer, through every layer after it, from one backward pass per calibration sequence.
`x̃` is a layer's input in the model pruned so far and `x` its input in the dense model;
`W_c = W·E[xx̃ᵀ]·Ã⁻¹` is the best map from the pruned inputs to the dense layer's output, so
pruning it fits each layer to what the dense model computes there.

Why these can win:

- `centered` solves `min E‖(W − W′)x − b‖²`, which has the bias as an extra free variable, so
  on each layer's own output it can only match or beat substill (tested in
  `tests/test_topology_criteria.py`). Whether that carries through the whole network is the
  question.
- `dense-target` solves `min E‖Wx − W′x̃‖²`, the error against the dense model's output, where
  substill solves `min E‖Wx̃ − W′x̃‖²`. Each layer can then undo damage from the layers above.
- `sensitive` changes only which rows give up weights; every layer keeps exactly the same number.
  `global` gives rows the same freedom without the downstream signal, so `sensitive` has to
  beat `global`, not just `substill`, for idea 2 to get credit.

Cost: biases added to layers that had none count against the weights removed (`bias_added`;
under 0.1% of a model). Every method zeroes the same number of weights in every layer.

**Decision rule, fixed before the runs.** A method beats substill if it keeps more quality at
50%, 60% and 70% sparsity on at least two of the three models and loses on none by more than
1.5 points (the benchmarks' noise). Models: Qwen2.5-0.5B, Llama-3.2-1B, Gemma-3-1B. A winner is
then checked on a larger model before anything moves into the library.

```bash
bash scripts/junk/submit.sh topo-llama1b g6e.4xlarge topology unsloth/Llama-3.2-1B
python scripts/junk/fetch.py <job id> topo-llama1b experiments/topology/results/llama32-1b.json
```

## Phase 1 results (2026-12-26)

Qwen2.5-0.5B, Llama-3.2-1B and Gemma-3-1B, every decoder linear layer pruned, no training. Full
tables: `python -m experiments.topology.summarize experiments/topology/results/*.json`. Substill
rerun in a second job gave identical numbers, so the runs are deterministic; the benchmarks'
own sampling noise (1,000 items each) is still about ±1.5 points of quality.

Quality kept, points against substill (WikiText-2 perplexity in brackets, substill's first):

| Model, sparsity | substill | sensitive | global (control) | centered | dense-target | dense-writers |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B, 50% | 86.9% (19.3) | −4.8 (18.5) | +5.5 (19.2) | −0.7 (20.1) | −49.4 (248) | −48.2 (126) |
| Qwen2.5-0.5B, 60% | 64.6% (38.1) | +0.7 (31.2) | +0.0 (35.4) | −5.1 (47.2) | −31.7 (344) | −38.7 (295) |
| Qwen2.5-0.5B, 70% | 29.5% (163) | +4.1 (131) | +10.7 (172) | +2.9 (183) | −4.8 (531) | −5.6 (761) |
| Llama-3.2-1B, 50% | 77.9% (17.2) | +3.7 (15.9) | +1.7 (19.2) | −6.6 (18.8) | −57.9 (265) | −42.2 (56.6) |
| Llama-3.2-1B, 60% | 57.2% (31.6) | +5.0 (28.1) | −1.1 (47.3) | −5.5 (34.8) | −39.4 (370) | −35.9 (219) |
| Llama-3.2-1B, 70% | 29.9% (112) | +0.9 (85.2) | +2.7 (121) | −6.8 (109) | −13.2 (769) | −17.1 (1,244) |
| Gemma-3-1B, 50% | 80.4% (15.1) | −1.2 (14.8) | −5.6 (15.2) | −2.6 (15.5) | −36.4 (38.5) | −9.5 (17.4) |
| Gemma-3-1B, 60% | 59.7% (25.7) | −0.9 (24.0) | +2.7 (24.6) | −2.0 (25.7) | −28.2 (89.4) | −9.6 (33.9) |
| Gemma-3-1B, 70% | 35.0% (65.0) | +1.7 (54.0) | +4.4 (59.3) | +1.7 (69.6) | −9.3 (208) | −5.1 (112) |

The Gemma-3-1B rows are a rerun (2026-12-27): the first runs replayed layer 0's attention
arguments in every layer, which is wrong for Gemma 3's alternating sliding-window and full
attention. Each layer now replays its own, checked against the forward pass. No verdict below
changes.

**By the rule fixed in advance, nothing beats substill.** No method keeps more quality at all
three sparsities on two of the three models without a loss beyond 1.5 points.

- **Downstream sensitivity (idea 2) is the one real signal.** It lowers perplexity at every
  cut on every model: 2–8% at 50%, up to 18% at 60% and 13–24% at 70%. On the benchmarks it
  beats substill at all three cuts on Llama-3.2-1B, but loses 4.8 points on Qwen2.5-0.5B at
  50% and 1.2 on Gemma-3-1B at 50%. The `global` control, which gives rows the same freedom
  without the signal, makes perplexity worse on Llama (47.3 against 31.6 at 60%), so the gain
  is the downstream signal's, not the freedom's. Its benchmark wins at 70% (+4.4 to +10.7)
  are on models that keep only 30–40% there.
- **Weights on near-constant inputs (idea 1) are rare.** On each layer's own output the
  centered refit with a bias beats substill, as it must, but by about 1% (0.2–10% by layer,
  SmolLM2-135M); substill's refit already absorbs most of what such inputs write. End to end
  it is worse at most cuts.
- **Fitting each layer to the dense model's output (cross-layer) fails.** It reproduces
  substill exactly in the first layer, then its error grows faster from the third layer on,
  on the calibration text itself (SmolLM2-135M: 0.28 against 0.13), so it is not
  overfitting. The cause is regression dilution: a least-squares fit from damaged inputs to
  the dense target shrinks its outputs toward their mean, and for layers feeding a
  nonlinearity (queries and keys into the softmax, gate and up into the gated product) the
  shrinkage flattens attention and gating, and it compounds. Restricting the dense target to
  the two layers that write into the residual stream (`dense-writers`) helps on calibration
  text locally (0.078 against 0.132) but fails on held-out text at full scale.

## Phase 2b: where to cut, from the downstream signal (2026-12-26)

Phase 1's one signal, the loss sensitivity of each layer's outputs, chose *which weights in a
row* to cut and lost on the benchmarks. Here it chooses only *how much of each layer* to cut;
inside a layer every row keeps substill's equal share and substill's selection and refit.
Each weight's estimated loss increase if cut alone, `E[(dL/dy_i)^2] E[x_j^2] W_ij^2 / 2`
(the diagonal Fisher), is put on one scale across all layers; one threshold sets each layer's
sparsity, clipped to the target +- 10 points, so that the model's total matches the target
exactly (`layer-sensitive`). The control `layer-energy` drops the sensitivity and allocates by
output energy `E[x_j^2] W_ij^2` alone.

Quality kept, points against substill (WikiText-2 perplexity):

| Model | 50% | 60% | 70% | 80% |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B, substill | 86.9% (19.3) | 64.6% (38.1) | 29.5% (163) | 22.1% (637) |
| layer-sensitive | +1.0 (17.5) | +3.9 (26.6) | **+14.5 (81.6)** | +3.2 (349) |
| layer-energy (control) | −8.3 (23.1) | −20.4 (88.5) | −1.5 (276) | −13.1 (4,391) |
| Llama-3.2-1B, substill | 77.9% (17.2) | 57.2% (31.6) | 29.9% (112) | 19.7% (484) |
| layer-sensitive | +3.3 (16.3) | +4.7 (31.2) | +4.6 (88.1) | −0.6 (286) |
| layer-energy (control) | −6.0 (19.9) | −9.2 (55.2) | −4.9 (283) | −8.5 (4,175) |
| Gemma-3-1B, substill | 80.4% (15.1) | 59.7% (25.7) | 35.0% (65.0) | 24.1% (197) |
| layer-sensitive | +0.5 (15.0) | +3.1 (24.6) | +3.8 (61.1) | +1.9 (169) |
| layer-energy (control) | −4.9 (16.2) | +0.1 (29.3) | +3.2 (75.6) | +1.2 (266) |

(Gemma-3-1B rerun on the fixed layer replay, as in phase 1; the first run gave +0.8, +0.6, +2.3
and +0.8.)

**`layer-sensitive` passes the rule fixed in advance**: more quality at 50, 60 and 70% on all
three models, and no loss anywhere beyond 1.5 points (its one loss is −0.6, at 80% on
Llama-3.2-1B, where perplexity still falls from 484 to 286). Perplexity is lower in all 12
cells and nearly halves at 70% on Qwen2.5-0.5B. The control loses at every cut on Qwen and
Llama and raises perplexity in every cell, so the gain is the downstream signal's, not the
reallocation's. The extra cost is one backward
pass per calibration sequence (13 s on Llama-3.2-1B).

What it chooses (Llama-3.2-1B at 70%): query and gate projections are cut hardest (78% and
77% on average, many at the 80% cap), values, keys and attention outputs least (60–61%, most
at the 60% floor); depth matters little (66–70% per layer). Many layers sit at the clip, so
a wider range may do better; that is untested. In brain terms, connections go where no
downstream neuron would notice their loss, rather than where activity is lowest.

**At 7–8B it does not hold everywhere.**

| Model | 50% | 60% | 70% |
|---|---:|---:|---:|
| Llama-3.1-8B, substill | 85.5% (9.3) | 73.3% (15.2) | 43.3% (37.2) |
| layer-sensitive | +3.1 (9.0) | +1.9 (14.4) | +6.0 (32.4) |
| Qwen2.5-7B, substill | 95.3% (8.1) | 87.4% (10.5) | 61.9% (20.6) |
| layer-sensitive | +0.3 (7.8) | +2.8 (10.5) | **−3.3 (23.3)** |

On Qwen2.5-7B at 70% it loses beyond the noise, in quality and in perplexity. So the rule's
three small models pass, but one of two larger ones fails at the deepest cut: not yet a
method to put in substill. Untested explanations: the ±10-point clip lets some layer of
Qwen2.5-7B go to 80% where it should not, or one calibration backward pass per sequence
estimates sensitivity too noisily at 7B. Next: a narrower clip (±5) and whether the gain
survives distillation.

## Phase 2: prune while distilling (partly in)

`grow.py` compares, at 70% with equal training (3,000 steps of distillation): one-shot then a
fixed mask (the baseline); gradual activity-based pruning; the same with gradient-guided
regrowth (`rewire`); repeated substill refits on the student (`develop`); and the baseline
and `develop` with SquareHead's layer-wise loss (`-sq`, running). Background in
`literature_structural.md`.

Quality kept after distillation (WikiText-2 perplexity):

| Arm | Qwen2.5-0.5B | Llama-3.2-1B |
|---|---:|---:|
| oneshot (substill, then fixed mask) | 59.1% (29.1) | 56.2% (26.4) |
| gradual | **65.4% (26.6)**, +6.2 | 57.4% (25.3), +1.2 |
| rewire | 63.2% (27.2), +4.1 | **58.1% (25.4)**, +1.9 |
| develop | 64.0% (26.2), +4.9 | 56.4% (**24.7**), +0.2 |
| develop-sq (with SquareHead) | 63.5% (26.3), +4.4 | 56.5% (24.8), +0.3 |
| oneshot-sq | 58.8% (29.2), −0.3 | 55.2% (26.5), −1.0 |

Pruning while distilling helps on both models, in quality and in perplexity, even though the
gradual arms end with slightly more removed (70.0% against substill's 69.5%). The gain is large
on Qwen2.5-0.5B and within noise on Llama-3.2-1B, where perplexity still falls 4–6%. Rerunning
`gradual` in another job (`experiments/organic/results/org1-*.json`) gave 64.7% and 57.7%:
run-to-run noise of about 0.7 points on top of the benchmarks' own. Measured properly
since (2026-12-27): ten runs of `gradual` on Qwen2.5-0.5B (three data orders and seven
repeats of the first in other experiments' jobs) span 62.3–67.2%, mean 65.0%, standard
deviation 1.6 points; seven on Llama-3.2-1B span 57.4–58.9%, mean 58.1%, 0.7. A
1.5-point bar on one run is one standard deviation on Qwen. `gradual` still beats `oneshot`
in every pairing (oneshot 58.1–59.1% on Qwen, 56.1–56.2% on Llama). Regrowth adds nothing
reliable over gradual pruning alone; SquareHead's layer-wise loss adds nothing to `develop` or to `oneshot`.
The first `oneshot-sq` runs pruned to 50%, not 70% (a bug, fixed: the arm name check missed
the suffix); they are void (`grow3-*` replaces them).

## Later phases

- **Phase 2, connections that change over time, without training:** gradual pruning on a
  decreasing-rate schedule (the brain prunes fast, then slowly), and DSnoT-style swaps that
  regrow a pruned weight where it would cut the reconstruction error and drop a weaker one,
  keeping the count fixed. Both start from the phase 1 winner.
- **Phase 3, during the recovery distillation:** prune and regrow at a fixed or shrinking
  budget (RigL and SET style, phase 1's criterion choosing what to prune), against substill's
  fixed mask at equal steps and equal GPU time.
- **Measurement only, simpler relationships across layers:** how much of each block's output
  a rank-r linear map of an earlier residual stream explains, and what it would cost. The
  literature says block replacement loses to weight pruning at equal size, so this runs only
  if phases 1-2 leave a reason to.

Each phase starts only if the one before it gives a reason to. Phase 1 leaves one: the
downstream signal. The next test is whether it can keep its perplexity gain without the
benchmark losses, by using it to allocate sparsity between layers while each row keeps
substill's equal budget, which the literature and the `global` control both favor.

## Audit: does more freedom between layers help? (2026-12-27)

Phase 2b's allocation kept every layer within 0.1 of the target. `--spread 0.25` lets layers
range from 45% to 95% at a 70% target. **Question (fixed before the runs, `topo5-*`, one-shot,
Qwen2.5-0.5B and Llama-3.2-1B at 50%, 60%, 70%):** if more freedom helps, spread 0.25 beats
spread 0.1 by more than 1.5 points on at least four of the six cuts, losing none by more.

**Result (2026-12-27): misses the bar (3 of 6 cuts, not 4), loses none.** Quality (perplexity),
one-shot, spread 0.25 against spread 0.1:

| Cut | Qwen2.5-0.5B | Llama-3.2-1B |
|---|---|---|
| 50% | 88.2% (17.2) vs 87.9% (17.5), +0.3 | **86.9% (16.1)** vs 81.2% (16.3), +5.7 |
| 60% | **73.9% (25.9)** vs 68.5% (26.6), +5.4 | 61.8% (32.1) vs 61.9% (31.2), −0.1 |
| 70% | **53.7% (72.1)** vs 44.0% (81.6), +9.7 | 35.9% (91.5) vs 34.5% (88.1), +1.4 |

Against substill's equal shares, spread 0.25 at 70% on Qwen keeps 53.7% instead of 29.5%. More
freedom between layers helps more often than not, and never hurt by more than noise here.
