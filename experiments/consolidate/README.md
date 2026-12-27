# Consolidate: protect the teacher's important weights during recovery

Synapses that carry important, old memories become hard to change, while new learning goes to
the plastic ones (metaplasticity, Abraham and Bear 1996; cascade synapses, Benna and Fusi
2016). In ML: elastic weight consolidation (Kirkpatrick et al. 2017). From the third
literature review (`../literature_mechanisms.md`, §6). No published use during recovery of a
pruned LLM was found.

Separate from `experiments/topology`: it imports `grow.py`'s `Pruner` unchanged.

## Phase 1 (`run.py`)

All arms: `grow.py`'s `gradual` recipe to 70% removed, same data, steps, loss. Importance `F`
is the teacher's diagonal empirical Fisher on 128 sequences of the `mixed` calibration set,
mean 1 per layer.

- `g70`: the recipe.
- `ewc-<lam>` (1e-4, 1e-3, 1e-2): after each step, survivors move back toward the teacher by
  `min(1, lam F)` of the gap (the proximal step of the EWC penalty, outside Adam).
- `meta-<alpha>` (1, 10): each weight's step is shrunk to `1 / (1 + alpha F)`.

**Rule (fixed before the runs):** the best `ewc` or `meta` setting on Qwen2.5-0.5B, chosen on
quality, then applied unchanged to Llama-3.2-1B, beats `g70` from the same job by more than
1.5 points of quality on both models with WikiText-2 perplexity no worse.

**Result (2026-12-27), Qwen2.5-0.5B: fails; not run on Llama.** Quality kept (WikiText-2
perplexity) and the survivors' mean relative distance from the teacher:

| Arm | Quality (perplexity) | Drift from the teacher |
|---|---:|---:|
| `g70` | **64.9% (26.6)** | 0.092 |
| `ewc-1e-4` | 63.0% (27.8) | 0.083 |
| `ewc-1e-3` | 59.5% (30.2) | 0.055 |
| `ewc-1e-2` | 55.6% (39.1) | 0.018 |
| `meta-1` | 62.7% (28.6) | 0.092 |
| `meta-10` | 61.5% (31.8) | 0.092 |

The harder the important weights are held to the teacher's values, the worse the student:
quality falls steadily with the pull, from 1.9 to 9.3 points behind, and slowing them instead
costs 2.2 and 3.4. Recovery needs the important weights to move: after 70% of their
neighbours are cut, the teacher's values are no longer right for them. The Fisher is heavy
tailed (median 0.23, 99.9th percentile 78 times the mean), so a few weights carried most of
the pull.
