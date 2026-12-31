# Refine: the library version of what worked

`substill.compression.gradual` (`GradualPruner`) and `substill.compression.allocation`
(`OutputSensitivity`, `loss_saliency`, `layer_sparsities`) are the library forms of
`experiments/topology`'s `gradual` recipe and phase 2b allocation; unit tests check that they
reproduce the experiment code exactly (`tests/compression/test_gradual_allocation.py`). This
runs them through the real training at full scale, alone and combined. Arms are described in
`run.py`.

**Rules (fixed before the runs):**
- The library `gradual` reproduces the experiment: it lands inside the eight-run range of
  `gradual` (62.3–67.2% on Qwen2.5-0.5B, 57.4–58.9% on Llama-3.2-1B, allowing the 1.5-point
  standard deviation either side).
- Allocation helps during training if `gradual-alloc` beats `gradual` from the same job on both
  models, by more than 1.5 points on average over the two, with perplexity no worse on both.
- More freedom helps if `gradual-alloc-0.25` beats `gradual-alloc` the same way.

## Results (2026-12-27)

Quality kept (WikiText-2 perplexity), 70% removed, 3,000 steps:

| Arm | Qwen2.5-0.5B | Llama-3.2-1B |
|---|---:|---:|
| `gradual` (library) | 63.0% (27.6) | 58.4% (25.3) |
| **`gradual-alloc`** | **68.4% (24.4)** | **62.4% (23.7)** |
| `gradual-alloc-0.25` | 70.1% (24.1) | 60.8% (24.0) |
| `oneshot-alloc` | 63.0% (25.4) | 58.1% (24.4) |

- The library `gradual` reproduces the experiment (inside 62.3–67.2% and 57.4–58.9%). Pass.
- `gradual-alloc` beats `gradual` by +5.4 and +4.0 in the same jobs (+3.5 and +4.3 against the
  ten- and seven-run means), with lower perplexity on both. Pass: 68.4% and 62.4% are above
  every one of the seventeen `gradual` runs.
- `gradual-alloc-0.25` against `gradual-alloc`: +1.7 and −1.6. Fail: spread 0.1 stays.
- Allocation alone, one-shot then distilled, adds 4 and 2 points over uniform one-shot
  (58.1–59.1% and 56.1–56.2%), less than cutting gradually; the two add up.

## Replicates (2026-12-27, `ref2-*`)

`gradual-alloc` with two more orders of the training data (`--seed 1`, `--seed 2`):

| Data order | Qwen2.5-0.5B | Llama-3.2-1B |
|---|---:|---:|
| 0 (above) | 68.4% (24.4) | 62.4% (23.7) |
| 1 | 66.4% (24.5) | 60.8% (23.6) |
| 2 | 66.2% (24.3) | 59.4% (23.6) |
| **Mean** | **67.0%** (sd 1.2) | **60.8%** (sd 1.5) |
| `gradual`, every layer 70% | 64.9% (sd 1.6, ten runs) | 58.1% (sd 0.7, seven runs) |

The first run was the best of three on both models, so the same-job gain above (+5.4 and
+4.0) overstated it. On the means the gain is +2.1 on Qwen and +2.7 on Llama, +2.4 averaged
over the two: still above the rule's 1.5 points. On Llama all three runs are above all seven
`gradual` runs; on Qwen the two replicates sit inside `gradual`'s range (above seven of its ten
runs). Perplexity separates completely on both: 24.3–24.5 against 26.6–27.6, and 23.6–23.7
against 25.2–25.4. The pass stands, at about +2 to +3 points of quality rather than +4 to +5.

## Phase 2: other sparsities, and a third model family (`ref3-*`)

The recipe is measured at 70% on two families. This checks that the per-layer budget still
helps at 50% and 60% removed, and on Gemma-3-1B, whose layers alternate sliding-window and full
attention. The Gemma run uses the fixed layer replay (each layer gets its own attention
arguments; `scripts/junk/llm_weights.layer_inputs`) and splits each batch in two (`--accum 2`)
to fit its 262k-token vocabulary. Each job runs `gradual` and `gradual-alloc`, same data order,
each layer starting 20 points below its target.

**Rules (fixed before the runs):**
- Lower sparsities: on Qwen2.5-0.5B and Llama-3.2-1B at 50% and 60%, `gradual-alloc` beats
  `gradual` from the same job by more than 1 point of quality averaged over the four pairs,
  with lower WikiText-2 perplexity in every pair. (One run per pair; at 70% the gain was +2.4
  averaged over the two models, and perplexity separated completely.)
- Third family: on Gemma-3-1B at 70%, `gradual-alloc` beats `gradual` from the same job by more
  than 1.5 points of quality, with lower perplexity.

**Result, lower sparsities (2026-12-27): passes.** Quality kept (WikiText-2 perplexity):

| Model, removed | `gradual` | `gradual-alloc` | Gain |
|---|---:|---:|---:|
| Qwen2.5-0.5B, 50% | 94.3% (15.8) | 99.7% (15.3) | +5.4 |
| Qwen2.5-0.5B, 60% | 81.6% (19.3) | 85.6% (18.2) | +4.1 |
| Llama-3.2-1B, 50% | 87.6% (13.3) | 90.3% (13.0) | +2.7 |
| Llama-3.2-1B, 60% | 74.8% (17.2) | 78.0% (16.5) | +3.1 |

The per-layer budget wins every pair, by +3.8 on average (the bar was 1), with lower
perplexity in every pair. One run each; on Qwen a single run's noise is about 1.6 points, so
each pair alone is suggestive, but four wins of 2.7–5.4 points out of four are not noise. At
50%, Qwen2.5-0.5B with the budget scores within 0.4 points of the original on the benchmarks,
though its perplexity is still 15.3 against 12.5.

**Result, third family (2026-12-27): passes.** Gemma-3-1B at 70% removed: `gradual` 60.4%
(perplexity 21.3), `gradual-alloc` 63.1% (20.8), +2.7 points with lower perplexity (the bar
was 1.5). Replicated in Phase 3 below. After the 50% starting cut,
before training, the two arms were 78.8% and 79.7%.

## Phase 3: Gemma-3-1B replicates (`ref4-*`)

Two more orders of the training data (`--seed 1`, `--seed 2`) for the Gemma-3-1B pair above,
both arms in each job. These run on commit 9dcb0ff, where `prune_weights(how="refit")` keeps
a row's no-refit cut when that scores lower on the refit's own objective (a few rows per
model change); both arms in a job share it, so each pair is like for like.

**Rule (fixed before the runs):** over the three data orders, `gradual-alloc` beats `gradual`
by more than 1.5 points of quality on average, with lower perplexity in every pair.

**Result (2026-12-27): passes.** Quality kept, with WikiText-2 perplexity in brackets:

| Data order | `gradual` | `gradual-alloc` | Gain |
|---|---:|---:|---:|
| seed 0 (`ref3-gemma3-1b`) | 60.4% (21.3) | 63.1% (20.8) | +2.7 |
| seed 1 (`ref4-gemma3-1b-s1`) | 57.9% (21.3) | 61.6% (20.7) | +3.7 |
| seed 2 (`ref4-gemma3-1b-s2`) | 59.3% (21.3) | 62.6% (20.6) | +3.3 |
| Mean | 59.2% | 62.4% | +3.2 |

The average gain is 3.2 points (the bar was 1.5), and perplexity is lower in every pair. The
spread across data orders is 1.3 points for `gradual` and 0.8 for `gradual-alloc`, so the
smallest gain (+2.7) is still twice the larger spread. Seed 0 ran on the code before 9dcb0ff
and seeds 1 and 2 on 9dcb0ff; the 50% starting cut, before training, scored 78.5% and 80.8%
on 9dcb0ff against 78.8% and 79.7% before it.
