# Audit of the brain-inspired pruning experiments (2026-12-27)

The hypothesis: substill removes individual weights inside one layer at a time; a more
flexible method that simplifies connections across several layers should do better. This
audit checks, experiment by experiment, whether each one tested what it claimed, what it found,
and whether the line is worth pursuing. Every number is quality kept (the mean over
ARC-Easy and HellaSwag of the share of the dense model's above-chance accuracy) with WikiText-2
perplexity in brackets, at 70% of every decoder linear layer's weights removed unless stated.

## The noise floor, measured late

The same `gradual` recipe, run ten times on Qwen2.5-0.5B (three data orders and seven repeats
of one in other experiments' jobs), spans 62.3–67.2%, standard deviation 1.6 points; seven
times on Llama-3.2-1B, 57.4–58.9%, 0.7. Every rule's bar was 1.5 points on one run: one
standard deviation on Qwen. Results within about 3 points on Qwen are not separable on one run.
This was known only after most rules were fixed; from now on, rules ask for 3 points or
replicates.

## Experiment by experiment

| Experiment | What it tested | Worked as designed? | Result |
|---|---|---|---|
| Topology phase 1 | Multi-layer *criteria* (output sensitivity, centring, dense targets), one-shot | Yes | No criterion beats substill's per-row refit once survivors are refit; sensitivity lowers perplexity only |
| Topology phase 2b | Cross-layer *budget*: one threshold on estimated loss, ±0.1 per layer | Yes | **Wins one-shot** on 4 of 5 models (Qwen-0.5B +14.5 at 70%); loses on Qwen2.5-7B at 70% (−3.3) |
| Topology phase 2 | Prune while distilling (gradual), rewiring, repeated refits, layer-wise loss | Yes (one bug, fixed: `oneshot-sq` first ran at 50%) | **Gradual wins**: +4–7 on Qwen, +1–2 on Llama, every pairing; the rest add nothing |
| Organic synapses | Grown connections between MLP units up to 8 layers apart | **No**: synapses trained at lr 1e-5 from zero could reach about 0.02, too small to matter | Tie or loss; retest with 100× faster synapses running |
| Learned scores | Gradient descent chooses the mask under a budget | **No**: scores centred within each row reproduced equal per-row shares; every matrix ended at exactly 70% | +1.7 Qwen, −4.5 Llama; retest with cross-layer scores running |
| Experience | Calibrate on the text the model will see | Yes, after a bug (KV cache left on voided the first runs) | One-shot gains of 7+ points; after distillation +1.3 on both, within noise; perplexity better everywhere |
| Quantal | Fewer bits per surviving weight | Yes (storage count bug fixed) | **4-bit beats 70% pruning outright at equal storage**; below 3 bits, pruning + 4-bit is the frontier |
| Silent | Units that never fire | Yes | None exist (1 in 100,000+); the rare ones are the most important |
| Consolidate | Hold important weights near the teacher | Yes | Monotonically worse with the pull (−1.9 to −9.3) |
| Predictive | Low-rank prediction + sparse residual | Yes | Worse at every split (best −3.7) |
| Replay | KL-prioritized revisiting; the teacher's own text | Yes (sampling bug caught by a test; a length bug voided the first teacher-text run, fixed) | Every arm worse than C4: −3.9 prioritized, −4.3 teacher text, −2.4 half and half |

## Why cross-layer flexibility gave less than expected

1. **The refit makes the choice of weights matter less.** Substill does not just delete; it
   re-solves each row's survivors to reproduce what the deleted weights wrote. Many different
   masks reach about the same function after that (degeneracy, as in Marder's circuits), so a
   cleverer *selection* rule, multi-layer or not, has little left to gain (phase 1).
2. **The network is already connected across layers.** Every layer writes into the residual
   stream that every later layer reads. A direct synapse from layer j−8 to layer j adds a path
   the residual already provides; when training was free to choose, it grew synapses mostly
   from one layer back (654k from one layer back against 49k from eight, Llama).
3. **Where flexibility does pay, it is in the budget, not the wiring.** Letting each layer take a
   different share of the cut, by how much the loss depends on it, is the one cross-layer lever
   that won (phase 2b), and the gain grows with sparsity (Qwen at 70%: 29.5% to 44.0%).
4. **Distillation shrinks one-shot differences.** A 7-point one-shot gain from calibration became
   1.3 points after 3,000 steps of distillation. Training repairs much of what a better choice
   would have saved, which is also why pruning *during* training beats any one-shot choice.
5. **Two of the most flexible tests were broken by design** (synapses too slow to grow, learned
   scores pinned to per-row shares). Their fair retests are below.

## Retests (fixed before the runs)

| Retest | Result |
|---|---|
| Synapses learning 100× faster | 65.4% and 56.7% against `gradual`'s means of 65.0% and 58.1%: fails, closed |
| Learned scores comparable across layers | Learns a real topology (query matrices 81–84% removed, value 50–52%); 65.4% and 60.9%: fails on Qwen, closed |
| Wider per-layer budget, one-shot (±0.25) | +5.7 to +9.7 on 3 of 6 cuts, no loss beyond noise: misses the 4-of-6 bar |
| Library gradual + per-layer budget (`experiments/refine`) | **68.4% and 62.4%**, above all seventeen `gradual` runs: passes. Over three data orders: **67.0% and 60.8%**, +2.0 and +2.7 over `gradual`'s means, perplexity lower in every run |
| Replay with the teacher's own text | First run void (2,080-token padded rows); rerun 62.3%, and 64.2% half and half, against C4's 66.6%: fails, closed |

## Verdict

Cross-layer flexibility does pay, in one specific form: **where** the cut goes, not **how** the
remaining weights are wired. A per-layer budget from one backward pass, used as the targets
of gradual pruning during distillation, is the best recipe found: at 70% removed, on average
over three orders of the training data, 67.0% of Qwen2.5-0.5B's quality and 60.8% of
Llama-3.2-1B's, against 58.6% and 56.2% for substill's original prune-then-distill and 65.0%
and 58.1% for gradual pruning with every layer equal. The first run of it (68.4% and 62.4%)
was the luckiest of three. Both pieces are now in the library
(`substill.compression.allocation`, `substill.compression.gradual`), opt-in, with
`prune_weights` unchanged.

What does not pay, on this evidence: new wiring between layers (synapses), learning the mask by
gradient descent (it finds an allocation, but no better than one backward pass gives: 1.6
points lower on Qwen, level on Llama, one run each), holding weights near the teacher,
low-rank plus sparse, loss-prioritized data, and distilling on the teacher's own text.

Worth pursuing next, in order:
1. Done: the recipe passes at 50% and 60% (+2.7 to +5.4 points over equal cuts in four single
   runs) and on a third family, Gemma-3-1B at 70% (+3.2 on average over three data orders,
   +2.7 to +3.7 each), with lower perplexity in every run (`experiments/refine`). Next:
   replicates at 50% and 60%, and the recipe on larger models.
2. Its bit budget: at equal storage, 4-bit quantization beats 70% pruning, and 30–50% pruning
   plus 4 bits is the frontier (`experiments/quantal`). The per-layer budget may move that
   frontier; untested.
3. The learned topology (query matrices prunable to 80%+, value matrices to 50%) as a prior
   for the allocation; untested.
4. Larger models: the one-shot allocation lost on Qwen2.5-7B at 70%. The combined recipe is
   measured on 0.5B and 1B only; 7B distillation does not fit the 48 GB GPUs available.
