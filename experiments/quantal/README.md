# Quantal: bits, not synapses

A synapse holds about 26 distinguishable sizes, about 4.7 bits (Bartol et al. 2015, eLife
4:e10778). Brains are small by precision as well as by connection count. In ML, 4-bit
weights give the best accuracy for a fixed number of model bits (Dettmers and Zettlemoyer,
ICML 2023), and quantization usually beats pruning at equal size (Kuzmin et al., NeurIPS
2023). The idea came from the third literature review (`../literature_mechanisms.md`, §1).

Separate from `experiments/topology` on purpose: it imports `grow.py`'s `Pruner` unchanged and
adds fake quantization only inside this folder.

## Phase 1 (`run.py`)

Arms, all with `grow.py`'s data, steps (3,000 × 4 × 1,024 tokens), loss and learning rate:

| Arm | What it is |
|---|---|
| `g70` | the clean recipe: gradual pruning from 50% to 70% removed |
| `g70-q4` | the same, with 4-bit survivors for the last 40% of training |
| `g50-q4` | gradual from 30% to 50%, then 4-bit |
| `dense-q4`, `dense-q3` | no pruning, 4 or 3 bits for the last 40% |

Quantization: symmetric, one fp16 scale per 128 inputs, straight-through gradient. Storage is
counted per original weight: kept values, one scale for every original group of 128 (pruned
zeros are quantized with their group, so each group keeps its scale), plus a 1-bit mask where
anything is removed (`g70` in bf16: 0.3 × 16 + 1 = 5.8 bits; `g70-q4`: 0.3 × 4 + 0.125 + 1 =
2.33 bits).

**Rule (fixed before the runs):** `g70-q4` keeps `g70`'s quality within 1.5 points and its
WikiText-2 perplexity within 5% on both Llama-3.2-1B and Qwen2.5-0.5B (then it is 2.6 times
smaller at equal quality). Separately, pruning earns a place on top of quantization only if
`g50-q4` (2.56 bits) beats `dense-q3` (3.13 bits) by more than 1.5 points on both models.

**Result (2026-12-27): the main rule fails; the second passes; and quantization beats
pruning outright at equal storage.** Quality kept (WikiText-2 perplexity):

| Arm | Bits per original weight | Qwen2.5-0.5B | Llama-3.2-1B |
|---|---:|---:|---:|
| `g70` (bf16 survivors) | 5.80 | 62.3% (26.7) | 58.9% (25.3) |
| `dense-q4` | 4.13 | **102.5% (14.1)** | **97.6% (10.7)** |
| `dense-q3` | 3.13 | 73.1% (23.9) | 77.1% (17.1) |
| `g50-q4` | 3.13 | 88.0% (17.1) | 86.7% (14.3) |
| `g70-q4` | 2.33 | 60.6% (29.1) | 57.9% (26.6) |

- Main rule, fails: 4-bit survivors cost 1.7 points and 8.9% perplexity on Qwen2.5-0.5B, and
  1.0 point and 5.2% on Llama-3.2-1B (the bar is 1.5 points and 5%).
- Second rule, passes: pruning half the weights and quantizing the rest to 4 bits beats
  3-bit quantization without pruning at the same storage, by 14.9 points on Qwen and
  9.6 on Llama. At about 3 bits per weight, pruning earns its place on top of quantization.
- The larger lesson: at 4.1 bits, plain 4-bit quantization keeps all of the quality, while
  70% pruning with bf16 survivors keeps under 60% at 5.8 bits. Per bit stored, quantization
  is far ahead of unstructured pruning at 70%, as Kuzmin et al. (2023) found, and the useful
  frontier is mild pruning plus low bits. This is the brain's lesson from the literature
  review: few-bit synapses, not few synapses.

(The first write of these results charged the dense arms on Qwen a 1-bit mask because a few
of its weights are exactly zero to begin with; corrected in the JSON and the code. It also
charged the scales only for the surviving share of each group, which put `g50-q4` at 3.06 bits
and `g70-q4` at 2.24 and made `g50-q4` look slightly cheaper than `dense-q3`; every group keeps
its scale, so they are 3.13 and 2.33. Corrected in the JSON and the code; the outcomes are
unchanged. The rules above are left as they were fixed before the runs: their "2.56 bits" for
`g50-q4` was a slip, and the arm is 3.13 bits, the same as `dense-q3`.)

## Phase 2: the frontier between pruning and bits

Arms (same recipe; bits per original weight with a 1-bit mask): `g30-q4` (3.93), `g60-q4`
(2.72), `g50-q3` (2.63), `dense-q2` (2.13), alongside phase 1's `dense-q4` (4.13), `dense-q3`
(3.13), `g50-q4` (3.13) and `g70-q4` (2.33).

**Question (exploratory, fixed before the runs):** at about 2.2–2.7 bits per weight, which is
best: more pruning with 4 bits, half pruning with 3 bits, or no pruning with 2 bits? An arm
counts as better than another only if it leads by more than 3 points (two standard deviations
of the recipe's noise on Qwen) on both models.

**Phase 2 (2026-12-27):** Qwen2.5-0.5B below; Llama-3.2-1B: `g30-q4` 94.8% (11.2), `g60-q4`
71.0% (18.4), `g50-q3` 71.8% (19.4), `dense-q2` 4.7% (3,174).


| Arm | Bits | Quality (perplexity) |
|---|---:|---:|
| `dense-q4` | 4.13 | 102.5% (14.1) |
| `g30-q4` | 3.93 | 95.6% (14.5) |
| `dense-q3` | 3.13 | 73.1% (23.9) |
| `g50-q4` | 3.13 | 88.0% (17.1) |
| `g60-q4` | 2.72 | 75.7% (20.8) |
| `g50-q3` | 2.63 | 68.4% (25.8) |
| `g70-q4` | 2.33 | 60.6% (29.1) |
| `dense-q2` | 2.13 | 5.9% (1,567) |

Below about 3 bits per weight, pruning is necessary: 2-bit without pruning collapses on both
models (5.9% and 4.7%). Between pruning more at 4 bits and pruning less at 3 bits (2.6–2.7
bits) neither wins by the 3-point bar on both models: +7.3 for 4-bit on Qwen, −0.8
on Llama. At about 3.9 bits, 30% pruned with 4-bit keeps 95–96% on both.
