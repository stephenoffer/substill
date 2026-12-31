# Learned: gradient descent chooses the topology

Instead of a rule deciding which weights survive, gradient descent decides, with the weight
count as part of the objective: keep the fewest weights at the least loss of accuracy.
Kept separate like the other experiments: read-only imports, its own training loop (a copy of
the shared one, because scores need their own learning rate), rules fixed before runs.

## How (`scores.py`)

Every weight gets a learned score. The network uses only the highest-scoring weights over the
whole model, as many as the budget allows, so the topology across rows, layers and matrix
types is learned, not set by a rule. Scores move by the straight-through rule of movement
pruning: a score's gradient is the loss gradient at the weight times the weight. Cut weights
keep their values and return if their score climbs back. Substill prunes to 50% first; the
budget then falls to 30% kept over the first 60% of training, and the rest of training fits
the final mask. Equal data, steps and learning rate to `experiments/topology/grow.py`.

**Why a budget and not a price.** The direct form of the idea is a loss of
`distillation + lambda * (expected weights kept)`, with per-weight hard-concrete gates
(Louizos et al. 2018) and `lambda` adjusted to reach a size. Built and tested first on a small
model, it was unstable: the gates lag the target, then overshoot and shut together, and a shut
gate (clamped at zero) gets no gradient to reopen, so the size undershoots its target (13% kept
against 45%) and stays there. A fixed budget is the same objective with `lambda` chosen exactly,
without those dynamics.

## Phase 1 rule (fixed before the GPU runs)

At 70% removed, learned scores beat the best clean recipe measured with the same training
(`oneshot` and `gradual` in `experiments/topology/results/grow-*.json`) by more than 1.5 points
of quality on both Llama-3.2-1B and Qwen2.5-0.5B, with perplexity no worse.

**Result (2026-12-26), Qwen2.5-0.5B: fails badly.** 29.2% quality (perplexity 132), against
65.4% for `gradual` with the same training. The masks churned: 9–20 million weights changed
side at every recompute (every 20 steps), and the distillation loss rose from about 0.5 to
4.6 by the end of the ramp. The learned allocation came out uniform (69–71% removed in every
matrix type), so it did not learn a topology either. Likely cause, untested: sign steps of
0.01 add up to more than the spread of the starting scores within a few hundred steps, so
the mask follows noisy gradient signs, not the weights' importance. A retry would need a
step 10–100 times smaller and a rule set before it runs.

**Retry (rule fixed before the runs):** score steps of 0.001 and 0.0001 on Qwen2.5-0.5B
(`learn3-*`). Either one moves to Llama-3.2-1B only if it gets within 1.5 points of
`gradual` (65.4%) with a churn under 1% of the weights per recompute late in the ramp;
otherwise the learned-scores idea is closed.

**Retry results (2026-12-26), Qwen2.5-0.5B:**

| Score step | Quality (perplexity) | Weights changing per recompute, late in the ramp |
|---|---|---|
| 0.01 (first run) | 29.2% (132) | 11.2M (3.1%) |
| 0.001 | **67.1%** (28.5) | 1.1M (0.3%) |
| 0.0001 | 63.2% (29.7) | 0.8M (0.2%) |
| `gradual` (reference) | 65.4% (26.6) | — |

Step 0.001 passes the retry rule (+1.7 points over `gradual`, stable) and moves to
Llama-3.2-1B (`learn3-llama1b-1e3`, running). Its perplexity is 7% worse than `gradual`'s, so
the phase 1 rule ("perplexity no worse") is not met on Qwen yet. And it learned no topology:
every matrix in every layer ends at exactly 70% removed. Scores start centred within each row,
and steps this small never move a row's scores past its neighbours', so the global top-k
reproduces substill's equal per-row shares; what it learned is which weights within a row to
keep. Llama-3.2-1B at step 0.01 (`learn2-llama1b`) collapsed like Qwen did: 6.6%, perplexity
2,645.

**Llama-3.2-1B at step 0.001 (`learn3-llama1b-1e3`): fails; the idea is closed.** 52.9%
quality (perplexity 27.4) against `gradual`'s 57.4% (25.3) and 57.7% on its rerun: 4.5 points
worse, with a stable mask (3.3M weights, about 0.3%, changing per recompute late in the ramp)
and again exactly 70% removed in every matrix. Learned scores won on one model by 1.7 points
and lost on the other by 4.5, with worse perplexity on both; the phase 1 rule needs a win on
both.

## What it would tell us

Where gradient descent puts the weights (`layer_sparsity` in the results) is itself a map of
the topology the task wants, to compare with substill's equal shares and with the
downstream-sensitivity allocation of `experiments/topology` phase 2b.

## Audit and fair retest (2026-12-27)

The runs above never tested a flexible topology. `start_scores` centres each row's scores at
its own cut point, so the global top-k starts as substill's equal per-row shares, and steps
small enough to be stable never move one row's scores past another's: every matrix ended at
exactly 70%. `--init global` starts from `global_scores`, the log of each weight's estimated
loss increase (`s_i E[x_j^2] W_ij^2 / 2` with the dense model's loss gradients), which is
comparable across rows and layers, so the global top-k starts from a cross-layer allocation
and can move weights between layers. **Rule (fixed before the runs, `learn4-*`, score step
0.001):** beats `gradual` by more than 1.5 points of quality on both models with perplexity no
worse.

**Retest result (2026-12-27): fails; the idea is closed.** With scores comparable across
layers, learned scores do learn a topology: the attention query matrices end 81–84% removed
and the value matrices 50–52% (the gate projection 76–79%, down 64%). Quality 65.4%
(perplexity 23.4) on Qwen2.5-0.5B and 60.9% (24.0) on Llama-3.2-1B, against `gradual`'s means
of 64.9% and 58.1% (ten and seven runs): +0.4 and +2.8, so not on both models. Against
`gradual` with the per-layer budget of `experiments/refine` (means 67.0% and 60.8% over three
data orders), it is 1.6 points lower on Qwen, though with lower perplexity (23.4 against
24.3–24.5), and level on Llama: no better, while the budget takes one backward pass instead of
1,800 steps of learning.
