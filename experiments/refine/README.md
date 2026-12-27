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
| `oneshot-alloc` | 63.0% (25.5) | 58.1% (24.4) |

- The library `gradual` reproduces the experiment (inside 62.3–67.2% and 57.4–58.9%). Pass.
- `gradual-alloc` beats `gradual` by +5.4 and +4.0 in the same jobs (+3.4 and +4.3 against the
  ten- and seven-run means), with lower perplexity on both. Pass: 68.4% and 62.4% are above
  every one of the seventeen `gradual` runs.
- `gradual-alloc-0.25` against `gradual-alloc`: +1.7 and −1.6. Fail: spread 0.1 stays.
- Allocation alone, one-shot then distilled, adds 4 and 2 points over uniform one-shot
  (58.1–59.1% and 56.1–56.2%), less than cutting gradually; the two add up.

Replicates of `gradual-alloc` with two more data orders per model are running (`ref2-*`).
