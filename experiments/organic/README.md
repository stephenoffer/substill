# Organic topology: growing a brain-like network out of a clean one

A trained transformer is a clean grid: every layer has the same shape, and every neuron talks
to the next layer only through the residual stream, one fixed-width channel that every layer
reads and writes. Brains are not built like that. Neurons make sparse, direct connections to
partners several stages away; nearby neurons connect more cheaply than distant ones, so
neurons that work together end up close together; and what a brain learns is laid down as new
connections that grow where activity is correlated and die where it is not.

This experiment asks whether a network distilled from a clean model can grow into that
messier, more organic shape and be **smaller for the same quality** than substill's best
clean result. The rule of the game does not change: the total number of weights must go
down, so every new connection is paid for by removing others.

## Kept separate on purpose

- Nothing here edits substill, `experiments/topology/`, or the shared training and evaluation
  scripts. It imports them read-only. If it needs a change in shared code, that change goes
  here instead, as a copy, until a result earns it a place.
- `experiments/topology/` holds the ideas that have worked so far (per-layer allocation by
  downstream sensitivity; gradual and refit schedules during distillation, pending). Its
  numbers are the baselines here and are not rerun with organic code mixed in.
- Each phase has a decision rule written before its run. A phase that fails is recorded and
  stops; later phases build only on phases that passed.

## The pieces, and what each borrows from the brain

1. **Direct synapses across layers.** A sparse connection from MLP unit `b` of layer `i` to
   MLP unit `a` of layer `j > i`, added to `a`'s activity before the down projection. It
   bypasses the residual stream's bottleneck (2,048 numbers wide on Llama-3.2-1B, against
   8,192 MLP units per layer).
2. **Growth where error meets activity.** A synapse is worth growing where the error at the
   target and the activity at the source are consistently correlated: the gradient
   `sum_t dL/dh_a x_b`, which is RigL's growth rule and a Hebbian rule gated by error.
3. **A map.** Each unit gets a position, placed so units that fire together sit together
   (as in cortical maps), and a synapse's cost grows with its length. This keeps the search
   for new synapses local and gives the network a shape.
4. **Death.** Synapses whose removal no downstream unit notices are cut; a unit left with no
   inputs or outputs is removed whole.

## Phases

### Phase 0: is a distant synapse worth more than a local one? (`probe.py`, running)

No training. A substill-pruned model (70%) is probed: for target layers at half, three
quarters and full depth, the estimated value of every possible new synapse from units 1, 2,
4 and 8 layers back, against restoring the best pruned weights of the target layer itself,
at budgets of 1,000 to 100,000 connections. Value is `g^2 / 2F`: the gradient squared over
its per-token curvature (scale-free); the plain `|g|` is recorded too.

**Rule (fixed before the GPU runs):** phase 1 goes ahead only if, on Llama-3.2-1B or
Qwen2.5-0.5B, distant synapses (distance 2 or more) are worth at least as much per parameter
as local ones at some budget, in at least two of the three target layers. Otherwise the
residual stream already carries what distant synapses would, and growing them cannot beat
spending the same weights locally.

**Result (2026-12-26): passed.** Gain of the best distant synapses (distance 2 or more)
over the best local ones, per parameter:

| Target layer | 1k synapses | 10k | 100k |
|---|---:|---:|---:|
| Llama-3.2-1B, layer 8 of 16 | 1.48× | 1.50× | 1.32× |
| Llama-3.2-1B, layer 12 | 1.02× | 1.03× | 0.92× |
| Llama-3.2-1B, layer 15 (last) | 0.52× | 0.46× | 0.45× |
| Qwen2.5-0.5B, layer 12 of 24 | 1.21× | 1.31× | 1.42× |
| Qwen2.5-0.5B, layer 18 | 0.87× | 1.05× | 1.36× |
| Qwen2.5-0.5B, layer 23 (last) | 0.51× | 0.76× | 1.09× |

Middle layers want input from below that the residual stream does not carry; the last layer
does not. Distance matters little within eight layers, and the best synapses converge on a
few hub units (Llama layer 12: the best 1,000 reach 9–11 of 8,192 units). Caveats: by plain
`|g|`, which depends on each layer's activity scale, local wins everywhere; and each gain is
counted alone, which flatters hub-heavy pools most. Only training settles it.

SmolLM2-135M on CPU (development run, 16 sequences of 512 tokens): local wins everywhere;
distant synapses are worth 45–85% as much, nearly independent of distance, and the best
ones converge on few target units (26–117 of 1,536 for the best 1,000): hubs.

### Phase 1: grow direct synapses during distillation (only if phase 0 passes)

Start from the best clean recipe in `experiments/topology/`. During the pruning schedule,
grow synapses from phase 0's best pool, paid for by pruning the same number of extra local
weights, and cut them again by the same rule as local weights. Compare with the same recipe
without them, at equal weights and steps. Rule (tightened before any phase 1 run): more
than 1.5 points more quality at 70% on both Llama-3.2-1B and Qwen2.5-0.5B (the benchmark
noise), with perplexity no worse.

**Result (2026-12-26), Qwen2.5-0.5B: fails.** With 0.2% of the weights spent on 686,000
grown synapses and the same total removed (70.0%), quality 63.2% (perplexity 26.9) against
the same recipe without them, 64.7% (27.1): 1.5 points worse, perplexity 1% better. The
synapses grew mostly from one layer back and fewer with distance (174k, 129k, 104k, 82k,
64k, 52k, 43k and 37k from 1 to 8 layers back). Llama-3.2-1B's synapses arm ran out of memory
twice on a 48 GB GPU: autograd kept every synapse's input at every token for the backward
pass, which grows as the synapses fill their slots. `Transmit` now recomputes it in chunks
in the backward (the same gradients, checked against autograd in a test), and Llama is
rerunning, on the 48 GB GPU with the lean code and on 80 GB GPUs with the old code.

**Underfunded? (exploratory, fixed before the run):** Qwen2.5-0.5B again with five times the
budget (1% of the weights as synapses, `org1e-q05-1pct`). If it beats `gradual` by more than
1.5 points with perplexity no worse, the budget was the problem and phase 1 is rerun at 1% on
both models; otherwise the budget is ruled out as the reason.

**Results (2026-12-26): fails on both models; the budget is ruled out; phase 2 does not
start.**

| Run | Synapses grown | Quality (perplexity) | `gradual` reference |
|---|---:|---:|---:|
| Llama-3.2-1B, 0.2% budget (lean `Transmit`, 48 GB) | 1.82M | 57.5% (25.5) | 57.7% (25.3), same setup |
| Qwen2.5-0.5B, 0.2% | 0.69M | 63.2% (26.9) | 64.7% (27.1) |
| Qwen2.5-0.5B, 1% | 3.43M | 63.7% (27.8) | 64.7% (27.1) |

On Llama the synapses are a wash; on Qwen five times the budget does no better and its
perplexity is worse, because the extra local pruning that pays for them costs more than they
return. Where training chose to grow them says the same: on Llama 654k came from one layer
back and 49k from eight (Qwen at 1%: 859k and 190k), so the gradient prefers the residual
stream's near neighbours, which the residual connection already links. The 80 GB nodes
(p5.4xlarge, p4de.24xlarge) never got a machine; the lean backward made them unnecessary.


### Phase 2: the map

Place units by co-activation, restrict growth to neighbourhoods, charge synapses by length.
Rule: matches phase 1's quality with less search, or beats it.

### Phase 3: unit death and birth

Remove units left without connections; allow a removed unit's budget to found a new one
where error is concentrated (the hubs phase 0 found). Rule: fewer weights at phase 2's
quality.

## Honest limits

Sparse, irregular connections save parameters and memory but need sparse kernels to save
time; these experiments count weights, as substill's survey does, not speed.

## Audit and fair retest (2026-12-27)

The synapses above could not matter. They start at zero and train at the shared learning
rate, 1e-5; Adam moves a weight by about the learning rate per step, so after 3,000 steps a
synapse is at most about 0.02, against source activities of 0.15–0.5 and the values its own
gain estimate asks for (on SmolLM2-135M the top candidates' Newton values `-g/F` are about 15,
inflated by picking the smallest `F`, but far above 0.02). `--synapse-scale 100` makes each
value 100 times its parameter, so synapses learn 100 times faster than other weights.
**Rule (fixed before the runs, `org2-*`):** beats `gradual` by more than 1.5 points of quality
on both models with perplexity no worse.

**Retest result (2026-12-27): fails; closed.** With synapses learning 100 times faster,
Qwen2.5-0.5B kept 65.4% (perplexity 26.9) and Llama-3.2-1B 56.7% (25.7), against `gradual`'s
means of 65.0% and 58.1%: +0.4 and −1.4. Where they grew did not change (most from one layer
back). The final synapse values were not recorded, so whether they grew large is unchecked;
what is checked is that giving them room to grow did not help.
