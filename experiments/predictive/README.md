# Predictive: predict with a low-rank map, prune only the residual

Predictive coding sends only what a prediction misses (Rao and Ballard 1999). The ML analogue
is sparse plus low rank (OATS, Zhang and Papyan, ICLR 2025; HASSLE-free): each weight matrix
is `A B + S`. Published results stop at 50%; at 70% the comparison is open. From the third
literature review (`../literature_mechanisms.md`, §2).

Separate from `experiments/topology`: it imports `grow.py`'s `Pruner` unchanged.

## Phase 1 (`run.py`)

Per decoder linear layer, layer by layer: `A B` is the rank-`r` truncation of `(W - S) D`
mapped back by `D^-1` (`D` the input RMS per channel), `S` is substill's prune and refit of
`W - A B`; three alternations. Then `gradual` prunes `S` further during distillation while
`A`, `B` and everything else train. `lrs-<kappa>` gives the low-rank part `kappa` of each
layer's kept values; every arm stores 30% of the original values (70% removed), the same as
`g`, the plain gradual recipe.

**Rule (fixed before the runs):** at 70%, the best `lrs` arm on Qwen2.5-0.5B (on quality),
applied unchanged to Llama-3.2-1B, beats `g` from the same job by more than 1.5 points of
quality on both models with WikiText-2 perplexity no worse.

**Result (2026-12-27), Qwen2.5-0.5B: fails; not run on Llama.** Every arm stores 30.0% of the
values. Quality kept (WikiText-2 perplexity), one-shot then after distillation:

| Arm | Low-rank share | One-shot (at the 50%-equivalent start) | Recovered |
|---|---:|---:|---:|
| `g` | 0 | 90.0% (18.9) | **63.5% (27.1)** |
| `lrs-0.1` | 3.0% of values | 84.6% (19.2) | 57.6% (27.6) |
| `lrs-0.2` | 6.0% | 80.9% (20.1) | 59.8% (29.5) |
| `lrs-0.3` | 9.0% | 82.3% (21.1) | 56.6% (31.4) |

Spending part of the budget on a low-rank predictor loses at every share, before training
and after. The best arm is 3.7 points and 9% perplexity behind plain gradual pruning, so the
rule cannot be met on Llama. At 70% removed, the residual after a low-rank fit is not sparser
than the weight itself: pretrained LLM weights are not low rank plus sparse at this budget.
