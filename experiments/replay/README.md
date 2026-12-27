# Replay: distil on the teacher's own text, and revisit what the student gets wrong

During sleep the hippocampus replays recent experience, compressed and weighted toward what
matters (Wilson and McNaughton 1994; Ambrose et al. 2016); prioritized experience replay is
the RL analogue (Schaul et al. 2016). From the third literature review
(`../literature_mechanisms.md`, §5).

Separate from `experiments/topology`: it imports `grow.py`'s `Pruner` and `recover.py`'s
`distill` unchanged; only the batches differ.

## Phase 1 (`run.py`)

All arms: `gradual` to 70% removed, 3,000 steps of 4 × 1,024 tokens, forward KL.

- `c4`: C4 rows (the reference; same rows as every other experiment, own order).
- `replay`: 12,000 rows the dense teacher writes from 32-token C4 prompts, temperature 1.
- `mix`: half of each batch from each.
- `prio`: C4, with half of each batch redrawn from a 500-row buffer of unseen C4 rows with
  probability proportional to each row's current student-teacher KL, rescored every 300 steps.

**Rule (fixed before the runs):** the best arm on Qwen2.5-0.5B (on quality), applied
unchanged to Llama-3.2-1B, beats `c4` by more than 1.5 points of quality on both models with
WikiText-2 perplexity no worse.

**Result so far (2026-12-27), Qwen2.5-0.5B:** `c4` 66.6% (perplexity 26.6); `prio` 62.7%
(27.9), 3.9 points worse: well beyond the recipe's noise (standard deviation about 1.5).
Spending half of every batch on the 500 rows the student currently gets most wrong narrows the
data it learns from, and that costs more than the focus returns. `replay` and `mix` ran out of
memory after `c4` (the script kept the previous arm's student alive; fixed in every
experiment script) and are rerunning (`rep1b-q05`), which regenerates the teacher's 12M tokens
(146 minutes the first time).

**`rep1b-q05` void (2026-12-27).** Its `replay` arm scored 61.1% (27.5) but did not test the
idea: Qwen2.5's generation config sets `max_new_tokens=2048`, which overrides `max_length`, so
the teacher wrote 2,080-token rows (twice the tokens per step, padded wherever a sample
stopped early), and `mix` crashed joining them to 1,024-token C4 rows. `generate` now asks for
exactly `seq - prompt` new tokens and checks the length; rerunning as `rep2-q05`.

**Result (2026-12-27, `rep2-q05`): fails on Qwen2.5-0.5B; closed, so Llama-3.2-1B was not
run.** With 1,024-token rows of the teacher's own text (70 minutes to generate):

| Arm | Quality kept (perplexity) | Against `c4` |
|---|---:|---:|
| `c4` (`rep1-q05-a`) | 66.6% (26.6) | |
| `mix` | 64.2% (27.2) | −2.4 |
| `replay` | 62.3% (27.6) | −4.3 |
| `prio` (`rep1-q05-b`) | 62.7% (27.9) | −3.9 |

The best arm, `mix`, is 2.4 points below `c4` and 0.8 below `gradual`'s ten-run mean (65.0%),
with higher perplexity. No way of choosing the data beat plain C4.
