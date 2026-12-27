# Experience: refining the topology from what the model sees in use

Brains rewire from experience: connections that carry what an animal actually encounters are
kept, and the rest fade. A deployed network sees a stream of real inputs, and every
evaluation run produces activation statistics for free. Can those statistics refine which
connections a compressed model keeps, without labels or gradients?

Substill already prunes from activation statistics: each layer's input Gram matrix, measured
on calibration text (C4 by default), decides which weights carry signal and how the survivors
are refitted. So the first question is simply whether the calibration text matters: whether
measuring on what the model is used for keeps more of the quality that use needs.

Kept separate like `experiments/organic/` and `experiments/learned/`: read-only imports of
substill and the shared scripts; each phase has a rule written before it runs.

## Phase 0: calibrate on the use, not on C4 (`calibrate.py`)

Same pruning, four calibration sets of 128 x 2,048 tokens, each disjoint from the
evaluation: `c4` (default), `wiki` (WikiText-2 train; evaluated on its test split), `tasks`
(ARC-Easy and HellaSwag train items with their correct answers; evaluated on ARC-Easy test and
HellaSwag validation), `mixed` (a third of each). Also, how much the activity itself moves
between sets: the rank correlation of every MLP unit's output contribution
`E[h^2] ||W_down[:, a]||^2`, and the overlap of the lowest 20%.

**Rule (fixed before the GPU runs):** experience refinement is worth building (statistics
gathered during use, refreshed as use shifts) if, on Llama-3.2-1B or Qwen2.5-0.5B at 60% or
70%, calibrating on a domain improves that domain's score over C4 by more than 1.5 points of
benchmark quality or 5% of WikiText-2 perplexity, and `mixed` loses nowhere to `c4` by more
than 1.5 points.

**First runs void (2026-12-26).** `calibrate.py` left the model's KV cache on, so the layer
input capture carried a cache that every later layer call appended to, and pruning read
attention over stale keys: substill's own C4 run at 60% on Llama-3.2-1B gave perplexity
40.4 against 31.6 in every earlier run. Fixed (`use_cache = False`, as every other driver
sets); results moved to `results/void/`; rerunning.

**Result (2026-12-26, rerun with the fix): passed.** Substill's C4 runs now match every
earlier run exactly (Llama-3.2-1B at 60%: 57.2%, perplexity 31.6). Quality kept (WikiText-2
perplexity):

| Calibration | Llama-3.2-1B 60% | 70% | Qwen2.5-0.5B 60% | 70% |
|---|---:|---:|---:|---:|
| c4 (substill's default) | 57.2% (31.6) | 29.9% (112) | 64.6% (38.1) | 29.5% (163) |
| wiki | 56.6% (**22.6**) | 32.8% (**53.0**) | 68.0% (**30.0**) | 34.4% (**107**) |
| tasks | **68.7%** (42.0) | **42.0%** (135) | 68.3% (43.7) | 28.6% (229) |
| mixed (a third each) | 64.5% (25.0) | 35.9% (59.9) | **72.2%** (33.2) | 28.4% (124) |

Calibrating on a domain improves that domain by far more than the bar: WikiText-2 perplexity
falls 21–53%, and task calibration adds 11.5 and 12.1 points of benchmark quality on
Llama-3.2-1B (3.7 and −0.9 on Qwen2.5-0.5B). The mixed set loses nowhere beyond noise (worst
−1.1) and improves perplexity everywhere. Activity really moves with the text: the rank
correlation of MLP units' contributions between domains is 0.56–0.74, and only 52–62% of the
lowest-contributing 20% are shared.

Caveat: the task set is the benchmarks' own training items with their answers, so part of
the gain may be format (question, answer layout), not knowledge. A use-matched calibration
is the premise of the idea, but this is the friendliest case for it.

## Phase 1: does the gain survive distillation? (`distill.py`)

The C4-calibrated one-shot and gradual recipes recover a lot during distillation (on C4). If
distillation erases the calibration difference, it matters only for one-shot use.
**Rule (fixed before the runs):** at 70% with the gradual recipe, mixed calibration keeps
more than 1.5 points more quality than C4 calibration on both models, perplexity no worse.

**Result (2026-12-26): fails the bar narrowly; a small, consistent gain.** Quality kept
(WikiText-2 perplexity) after distillation at 70%:

| Arm | Qwen2.5-0.5B | Llama-3.2-1B |
|---|---:|---:|
| c4, gradual | 65.4% (27.3) | 58.2% (25.4) |
| **mixed, gradual** | **66.7% (25.9)**, +1.35 | **59.5% (24.6)**, +1.3 |
| c4, one-shot | 58.1% (29.1) | 56.1% (26.4) |
| mixed, one-shot | 59.0% (26.9), +0.9 | 52.2% (23.8), −3.9 |

Mixed calibration lowers perplexity in every comparison (by 3–10%) and wins on quality in
three of four, but by less than the 1.5-point bar, and loses 3.9 points one-shot on Llama; and distillation erased most of
the one-shot gain (+7.6 and +7.3 points at 60% before training). Eight runs of the same
gradual recipe on Qwen2.5-0.5B span 62.3–67.2% (standard deviation about 1.5 points), and six
on Llama-3.2-1B span 57.4–58.9% (about 0.7): on one run each, the +1.3 on Llama is about two
standard deviations, the +1.35 on Qwen less than one.

## Later, if phase 1 passes

- **Streaming statistics:** update the Gram matrices from evaluation traffic with a decay, and
  re-prune and refit when they drift (substill's refit needs only the Gram).
- **Redundant units:** units whose activity is nearly a copy of another's (correlation above
  0.99) are merged, and units whose activity barely varies fold into a bias. Phase 1 of the
  topology experiment found the second rare in pretrained models; use may differ.
