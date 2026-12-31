# Capacity study: audit and follow-up experiments

This note audits the capacity patch and the study *What survives recovery* (22 December 2026), and reports the follow-up experiments from the study's section 6. Every run was a GPU job launched by `scripts/capacity/submit.sh`. The patch's numbers come from the capacity lab kit; the follow-ups extend that kit with the scripts in `scripts/capacity/`.

## Summary

- **The patch is mathematically sound.** Every formula in `capacity.py` and `prefix.py` matches the study's derivations, and the tests pass. One real defect: `fit_prefix` silently returned unconverged coefficients when it ran out of Newton steps. It now checks the gradient after the last step and warns. Two new primitives support the follow-ups: `set_prefix_mass` and `euler_adjoint_metric`.
- **The study reproduces from scratch.** The study notes that its full pipeline had never been rerun in a clean environment. A fresh run on a new machine reproduced every robot comparison to within 0.5 percentage points, most to five or six significant figures. Of 466 paired comparisons, two changed which side of zero their interval sits on, both in one training-only-basis diagnostic. The language student re-trains slightly differently, which moves WikiText comparisons by at most 0.9 points but makes the Shakespeare gains 1–4 points smaller, with the same sign.
- **The arithmetic checks out.** Recomputing the kit's `results.json` from its raw per-row records gives the shipped file to 1e-9 relative. The five citations I did not already know resolve to the papers named.
- **The main reservations are about what the numbers mean, not whether they are right.** See [Methodology](#3-methodology).
- **Follow-ups ([section 4](#4-follow-up-experiments)).** Of the robot changes, only recovering on several antithetic teacher draws per state helped: the first 10 actions track the teacher 36% better and the action distribution moves measurably closer, while whole-chunk error stays within noise. Weighting the metric toward the first actions changed nothing measurable. A demonstration term turned distillation into fine-tuning and wrecked teacher fidelity. For language, no target variant beats the labels-only route everywhere, but teacher-weighted targets win at 512–1,024 tokens of context, where the route's gain doubles. The route's language gain is real but fades as the student improves: from 23% to 14% of perplexity as the student goes from 133 to 64 perplexity, under 1% on a pretrained Qwen2.5-1.5B, and nothing out of domain there. The 15-route expert gives no CPU latency win, and the 25% compression milestone was out of reach for a change confined to cross-attention.
- **A latent training hazard.** llama-160m's BOS embedding row is all zero, and restricted students inherit it. A BOS-initial training row sends a ~1e34 gradient into that row through RMSNorm's singular point, which stopped the lab recipe's longest runs.
- **Round two ([section 5](#5-round-two-improvements-made-and-validated)).** Substill now guards zero embedding rows, trains a 1B student from a 4B teacher in 33 GiB, and defaults LRD to a learning rate 10% better than the old one. At its new rate LRD beats the lab's prune-and-distill recipe at every seed, by 3.8–3.9% at matched updates, though it costs 1.7–1.8× the time per update. Its margin over its own frozen-basis control is 2.7% when both are tuned on the rows it is reported on; a later rerun at today's defaults, with the rate chosen on held-out rows, gives 2.35% (section 5). The published 5.0% compared whole recipes, not just training `V`. A new MLP-narrowing primitive and staged recovery compress the study's SmolVLA by 39%, to 276M parameters. Its action error to the full policy is 0.019, about 1% of the policy's own error to the demonstrations, and it runs 25.5% faster on CPU. Closed-loop task success is not measured.

## 1. Code audit

Scope: `substill/compression/capacity.py`, `substill/compression/prefix.py`, `tests/compression/test_capacity.py`, `docs/capacity.md` as delivered in `Substill-Capacity.patch`. The patch is committed verbatim, and fixes are a separate commit.

| Finding | Severity | Resolution |
|---|---|---|
| `fit_prefix` returned whatever it had after `steps` Newton iterations, with no signal, and never checked the gradient after the final update | Medium: a caller could use a non-minimizer believing it optimal | Gradient checked after the last step; `RuntimeWarning` when still above `tol`. Test added |
| `test_rollout_adjoint_matches_full_autograd` re-derived the reverse Euler recursion inline and exercised no library code | Low: the lab's adjoint lived only in an experiment script | Added `euler_adjoint_metric` to the library; the test now checks it against full autograd, including the adjoint at the initial state |
| `route_spectrum` error message mentioned a nonexistent `rank` argument | Trivial | Fixed |
| `RouteSpectrum.factor` flips column order in the Euclidean branch before an SVD that is invariant to it | None (redundant, harmless) | Left as is |

Checked and cleared: causality of every feature (payload *j* pairs with state *j*−1; suffix matches end before the payload; prior surprise uses logits at *j*−1); one slot per distinct ID; `prefix_step` against `prefix_design` at every prefix length; the exact sparse KL identity; the Newton gradient and categorical Hessian; protected-mass normalization; budget arithmetic (ranks 69 and 137, the 41.6% Q/O reduction, the MAC crossover at *L* = 179); optimality of `B = R⁻¹UᵣUᵣᵀRW` for the two-sided metric; greedy rank allocation with ties. I also tested two suspected problems that turned out not to exist: float32 metrics built as `gᵀg` are exactly symmetric, so the strict symmetry check does not misfire, and Newton converges at tolerances down to 1e-15.

Repository tests in the lab's pinned environment (Python 3.12, PyTorch 2.11 CPU): 394 passed, 1 failed. The failure is `tests/pipeline/test_fsd_cpsd_integration.py::test_cpsd_components_compose_and_train` (CPI 8.09e-2 against random 7.88e-2), in code the patch does not touch. Locally on PyTorch 2.16 that test and `test_streaming_pca_randomized_matches_exact` fail. Both look like tolerance-sensitive tests, not regressions from this work.

## 2. Mathematics and evidence

I rederived the study's results that the patch relies on: the exact KL improvement and its Hessian; the chain-rule split into a binary mass term and a conditional term; the rank lower bound `rank(L+D) ≥ 1024 − 384` and the Eckart–Young bound; the cross-attention bound `rank ΔY ≤ H` under value-only perturbation; linear independence of `tanh(cₕx)` via a Vandermonde matrix in `cₕ²`; the generalized low-rank optimum; the anchored writer regression; and the demonstration-error decomposition, including its numbers (+0.01507 and −0.00207 for the cross terms). All hold under the assumptions the study states.

The kit's `capacity/results.py`, rerun on its raw measurements, reproduces the shipped `results.json` to 1e-9 relative. I spot-checked the headline table, section 3's tables and the recorded-action numbers against it.

Citations: arXiv 2506.17639 (RLRC), 2505.17974 (GFWSVD), 2606.19993 (AIR), 2610.02832 (FastOPD) and 2604.05656 (SnapFlow) all resolve to the papers named, with matching content. The others are well-known papers.

## 3. Methodology

These do not make any number wrong. They limit what the numbers support.

1. **The language student is weak.** The recovered student has perplexity 141.6 against the teacher's 36.9 after 256 updates of 2 × 128 tokens. This repository's own LRD reaches about 71–75 at the same 3.07× compression after 2,000 steps in its benchmark protocol (`docs/benchmarks.md`). A copy route helps most when the model misses what is in its context, so the 22% gain may shrink for a well-trained student. The study names this as untested (item 4). Section 4 tests it.
2. **Teacher information is not where the perplexity gain comes from.** The labels-only fit beats the teacher fit on perplexity on both slices (−2.7% and −6.5%; −2.5% and −5.6% on reproduction). The teacher fit wins only on teacher KL. The study says this. Its headline table nonetheless leads with the teacher fit.
3. **The robot headline mixes architecture with method.** 98.43% compares 15 routes against 10 inherited heads. The 76.65% same-architecture comparison is the informative one, and the study says so. Total compression is 1.02%. MAC parity holds only for key length ≤ 178, and no latency was measured.
4. **The final-action metric was chosen after seeing results,** the variable-rank allocation was an exact optimum of a surrogate that then lost, and first-action error against demonstrations is 3.08% worse than the activation-metric arm (interval −7.37 to −0.85). The study reports all three.
5. **The demonstration comparison is a proxy.** Demonstrations are standardized with statistics from training episodes 0–7, not the policy's normalizer, and the teacher's own error against them is 0.715 in standardized units. Small relative changes against demonstrations carry little information about task success.
6. **Small samples and many comparisons.** 30 test episodes of one task; 32 text blocks; 466 comparisons in `results.json` with no multiplicity control. The study's intervals are conditional on the fitted checkpoints and say so.
7. **Out-of-domain numbers are sensitive to the student's exact weights.** The reproduced student's Shakespeare perplexity is 561 against 615 shipped, from small numerical differences in 256 updates on identical, hash-pinned data. Shakespeare comparisons should be read with that sensitivity in mind.

## 4. Follow-up experiments

Each item of the study's section 6, what was run, and what it showed. Intervals are paired 95% percentile bootstraps (20,000 draws) over episodes or text blocks, as in the study. Robot comparisons average the two recovery orders per episode unless stated.

### Item 1: protect the executed actions (`protect.py`)

Two changes to the study's best arm (15 routes, rank 69, final-action metric, 64 updates):

- **Task-weighted metric.** Probes scaled by `w_t^(1/2)` with `w_t ∝ 2^(−t/10)`, so the first action weighs 3.5 and the last 0.12. This estimates `JᵀWJ` instead of `JᵀJ`. The uniform rebuild matched the study's adjoint route to 7e-8.
- **Demonstration term.** SmolVLA's own flow-matching loss on the recorded demonstrations of the 12 training frames, added with weight 0.1 or 1.0.

Selection used only development episodes 20–27 at two frames each, by first-10-action error to the demonstration, fixed in code before any test score existed. It picked the 1.0 demonstration weight.

| Against the study's arm | Teacher, 50-action MSE | Teacher, first 10 actions | Demonstration, first action (original frames) | Demonstration, 50 actions (later frames) |
|---|---:|---:|---:|---:|
| Task-weighted metric | +1.1% [−25.5, +19.9] | +5.7% [−23.7, +27.4] | −0.5% [−1.4, +0.1] | +0.2% [0.0, +0.4] |
| + demonstrations ×0.1 | 17× worse | 9.7× worse | +4.1% [+2.8, +5.7] | −1.1% [−2.1, −0.1] |
| + demonstrations ×1.0 (selected) | 160× worse | 90× worse | +18.7% [+13.1, +24.3] | −4.3% [−6.7, −2.0] |

Positive percentages favor the candidate. The task-weighted metric changes nothing measurable: the two recovery orders point in opposite directions and the pooled intervals span zero. The demonstration term doesn't protect anything. It turns distillation into fine-tuning on 12 frames: teacher fidelity collapses (the selected arm is three times worse than the 10-head inherited student's 0.0184), first-action error against the original frames' demonstrations improves, and whole-chunk error on the later frames gets worse. Because demonstrations are standardized with episodes 0–7 statistics rather than the policy's normalizer, part of the gain may be a learned offset between the two action spaces. **Neither change should replace the study's arm.** The selection rule chose an arm that wrecks the stated objective; it should have constrained teacher fidelity, and selecting on 16 development frames is too noisy to rank arms whose demonstration errors differ by 2%.

### Item 2: distill conditional behavior (`protect.py`)

Recovery on four teacher draws per training state (the original noise, its negation, a new draw and its negation) instead of one, at the same 64 updates. Evaluated on matched noise and on four extra noise draws per test state.

| Against the study's arm | Result |
|---|---|
| Teacher, first 10 actions, matched noise | **+35.5% [+6.0, +49.7]**, 17 of 30 episodes |
| Teacher, 50-action MSE, matched noise | +13.8% [−21.6, +38.5] |
| Teacher, 50-action MSE, four new noise draws | +10.6% [−17.9, +31.7] |
| Energy distance to the teacher's draws | **−0.025 [−0.042, −0.007]**, 23 of 30 episodes closer |
| Demonstration error | within 0.6% either way; first 10 actions on original frames 0.5% worse |

Multi-draw targets bring the student's action distribution measurably closer to the teacher's and help the executed prefix, at four times the teacher rollouts during calibration. Whole-chunk error doesn't move beyond noise, and the two orders disagree on the later frames. Combining multi-draw targets with the task-weighted metric gave nothing extra. This is the one robot follow-up worth keeping, as a recovery option to confirm with more seeds.

### Item 3: language task labels (`language_next.py`)

Fits on the study's 64 calibration rows: target mixtures `a·teacher + (1−a)·label` for `a` in {0, .25, .5, .75, 1}; the protected fit; and a two-stage fit using `set_prefix_mass`: teacher-fitted redistribution within the prefix plus a logistic predictor of the prefix's total mass fitted to labels (`mass`), or both stages fitted to labels (`mass_hard`). Development rows chose `a = 0`, labels only.

Perplexity change against the labels-only route (positive is better for the candidate):

| Slice | Labels-only vs none | Teacher only (`a=1`) | `a=0.75` | `mass` | `mass_hard` |
|---|---:|---:|---:|---:|---:|
| WikiText-2, 128 tokens (study rows) | 23.8% | −2.5 [−2.9, −2.1] | −1.1 | −1.2 | −0.3 [−0.7, 0.0] |
| Shakespeare (study rows) | 41.1% | −5.6 | −3.3 | −2.3 | −1.6 |
| WikiText-2 test, 128 tokens | 16.7% | −1.4 | −0.4 | −0.9 | −0.4 |
| same text, 512 tokens | 28.1% | +0.4 [−0.1, +0.8] | **+1.0 [+0.7, +1.3]** | −1.1 | −1.7 |
| same text, 1,024 tokens | 33.5% | **+2.0 [+1.1, +2.7]** | **+2.3 [+1.6, +2.9]** | −1.2 | −2.5 |
| CPython source | 85.4% | −12.2 | −7.5 | +1.4 [−0.5, +3.8] | +0.2 |
| German book text | 32.8% | −0.2 | +0.3 | +0.3 | −1.3 |
| French book text | 28.5% | −0.1 | +0.3 | **+1.4 [+1.1, +1.8]** | −1.4 |

- **No variant passes the plan's retention rule** (beat labels-only on every held-out slice). Labels-only remains the default for perplexity at the study's context length.
- **The teacher's value grows with context.** At 512 and 1,024 tokens, teacher-weighted targets beat labels-only by 1–2.3% with intervals clear of zero, and the route's overall gain grows from 17% to 34% on the same text. The development choice made at 128 tokens does not transfer. A context-dependent mixture is the next thing to try.
- The two-stage mass predictor does not beat labels-only on WikiText or Shakespeare, so splitting mass from redistribution doesn't help there. It is best on French and code.
- Where the gain comes from, on the study's WikiText rows: numerals improve by 0.48 nats per token and capitalized word starts by 0.52, against 0.20 for other tokens. The quarter of rows with the fewest labels already in the prefix still improve by 0.11 nats [0.09, 0.13].
- Code shows an 85% perplexity reduction, but the 160M teacher is poor at code (student base perplexity 2,225), so this mostly measures copying of repeated identifiers and indentation.

### Item 4: test permanence (`permanence.py`)

**A. Stronger students of the same teacher.** 52.9M-parameter students of llama-160m at 3.07×, three seeds, three budgets of 2 × 128-token updates on identical unseen WikiText-2 rows per seed, two recipes: the lab's (energy-selected init, forward KL, lr 2e-4, cosine) and this repository's LRD at width ratio 0.5 with its own defaults. After each run the route was fitted on the study's calibration rows and scored on the study's test rows. One L4 GPU per seed.

| Recipe, updates | Seeds | WikiText PPL, no route | Reduction, teacher fit | Reduction, labels fit | Teacher-KL reduction, teacher fit | Shakespeare reduction, labels fit |
|---|---:|---:|---:|---:|---:|---:|
| Lab recipe, 256 | 3 | 132.7 ± 1.5 | 20.4% | 22.6% | 9.1% | 42.3% |
| Lab recipe, 2,048 | 3 | 86.5 ± 0.9 | 12.5% | 16.9% | 6.0% | 32.7% |
| Lab recipe, 8,192 | 3 (2 without the BOS row, see below) | 63.6 ± 0.3 | 8.7% | 14.0% | 4.2% | 28.4% |
| LRD, 256 | 3 | 166.6 ± 1.6 | 24.3% | 26.5% | 10.8% | 45.5% |
| LRD, 2,048 | 3 | 100.8 ± 0.6 | 15.7% | 19.5% | 8.4% | 38.4% |
| LRD, 8,192 | 3 | 70.4 ± 0.1 | 9.5% | 14.5% | 5.1% | 32.3% |

Every per-run interval excludes zero, and seeds agree within about a point.

**B. A strong small model.** Qwen2.5-1.5B (grouped-query attention, 1.54B parameters) with Qwen2.5-7B as teacher, no recovery, same route and fits on 64 WikiText-2 training rows:

| Slice | PPL, no route | Reduction, teacher fit | Reduction, labels fit |
|---|---:|---:|---:|
| WikiText-2, 128 tokens | 19.28 | 0.5% [0.4, 0.7] | 0.9% [0.6, 1.3] |
| Shakespeare | 43.55 | 0.0% [−0.1, 0.1] | −0.3% [−0.5, −0.1] |
| WikiText-2, 512 tokens | 11.09 | 0.7% [0.4, 1.0] | 0.8% [0.3, 1.3] |

**Reading.** The route's gain is real at every budget but shrinks as the student improves: roughly 23% → 17% → 14% of perplexity for the labels fit as the student goes from 133 to 64, and the teacher-KL benefit falls by half. It holds for both recipes; at matched updates the gain tracks the student's perplexity, not the recipe. On a pretrained 1.5B model it is under 1% and absent out of domain. The study's 22% headline measures a student far from convergence. The route is a repair for weak students, not a capacity gain that persists. Whether a 1B+ student *compressed with Substill* behaves like the weak or the strong case remains open.

**C. A 1B+ grouped-query student compressed with LRD.** `h2oai/h2o-danube3-4b-base` (Llama architecture, 32 query and 8 KV heads, Apache-2.0) compressed by LRD at width ratio 0.5 to a 1.05B-parameter student with 4 KV heads. This first ran out of memory on a 44.5 GB L40S. After the restriction memory fix in section 5, and with LRD given a CPU-resident teacher, training peaks at 33.0 GiB. After 2,048 updates of 2 × 128 tokens the student is far from converged: WikiText-2 perplexity 451 against the teacher's 12.3. The route cuts that by 36%, the weak-student pattern again. A converged 1B student needs orders of magnitude more tokens than were spent here.

LRD in this table runs at its old default learning rate, 1e-3, which turned out to be too high ([section 5](#5-round-two-improvements-made-and-validated)). At 2e-4 it beats the lab recipe at matched updates and tokens: 83.2 against 86.5 at 2,048 updates and 61.1 against 63.6 at 8,192, three seeds each. It takes about 1.7–1.8× the wall time per update.

**A failure in the lab recipe at long budgets, and its cause.** At 8,192 updates the lab recipe stopped with a non-finite gradient norm in seeds 0 and 2, at updates 5,580 and 4,746, as the lab's own `clip_grad_norm_(..., error_if_nonfinite=True)` would. Losses before the failure were ordinary (0.6–0.8), with gradient norms near 2, and the forward loss on the failing batch matches between GPU and CPU. Diagnosis on the failing step, before clipping:

- The whole gradient sits in one embedding row: token 1 (BOS), norm about 1e34 on both GPU and CPU. Every other parameter's gradient is near 1, and the float32 total norm overflows.
- That row is exactly zero, in the student and in the teacher checkpoint `JackFram/llama-160m` itself. Restricted students inherit it.
- BOS occurs once in the training stream, at position 0 of the first row. A zero hidden state makes the forward pass harmless (uniform logits) but puts every RMSNorm at its singular point, where the Jacobian is 1/√eps ≈ 1000. Over 12 residual layers that compounds to about 1e34.
- The failure is triggered only when that row is drawn, which is why seed 1 and all shorter budgets never hit it, and why the lab's own 256-update run, on rows 80–592, did not. Eager attention fails at the same update, so the fused attention kernel is not involved.

The two failed cells were rerun with that single row removed and every other row in the same order (marked `no-bos-row` in the results). Both then trained to the end, which confirms the cause. LRD survived the same row in all three seeds. Any llama-160m student restricted this way and trained on BOS-initial rows can hit the same overflow. Excluding BOS-initial rows, or keeping zero embedding rows fixed, avoids it. Substill now does the latter by default ([section 5](#a-guard-for-zero-embedding-rows)).

### Item 5: meaningful compression (`latency.py`)

Batch-one CPU latency on the 32-vCPU node, 20 interleaved runs, ten-step sampler from a cached prefix:

| Threads | Prefix (all variants) | Teacher, 15 heads | Inherited, 10 heads | Routes, rank 69 |
|---:|---:|---:|---:|---:|
| 1 | 3.665 s | 1.300 s | 1.247 s | 1.255 s |
| 4 | 1.256 s | 0.816 s | 0.748 s | 0.844 s |

The rank-69 route is 3.5% faster than the teacher at one thread and 3.4% slower at four, and slower than the 10-head student at both. With the unchanged prefix included, the difference is about 1% of a control step. Parameter counts reproduce the study: 445,443,936 against the teacher's 450,046,176, a 1.02% reduction.

The plan's milestone, at least 25% fewer total parameters or measured runtime, is out of reach for the route. The cross-attention blocks hold 12.7M of 450M parameters, so no change confined to them can reach it. [Section 5](#smolvla-39-smaller) reaches it instead by narrowing the MLPs of the vision-language backbone, the vision encoder and the expert.

## 5. Round two: improvements made and validated

Section 4 tested the study's plan. This section reports what changed in the library as a result, and the experiments that validate each change. Result summaries are in `docs/results/capacity_2026-12-22.json`.

### LRD's default learning rate was too high

LRD and its frozen-basis control (the same code with the basis rotation off, `v_lr=1e-12`) at three learning rates: llama-160m to a 52.9M student, 2,000 updates of 4 × 128 tokens, three seeds, perplexity on 256 held-out WikiText-2 rows.

| Learning rate | LRD | Frozen basis | LRD's margin, 95% interval |
|---:|---:|---:|---:|
| 1e-3 (old default) | 78.1 | 79.5 | 1.8% [1.4, 2.1] |
| **3e-4 (new default)** | **70.1** | 72.1 | 2.7% [2.4, 3.1] |
| 1e-4 | 75.0 | 79.6 | 5.7% [5.3, 6.2] |

Intervals are paired row bootstraps (20,000 draws), averaged over seeds. LRD beats its control in all nine seed and learning-rate pairs. At 3e-4 both arms improve by about 10%, so `LRDConfig.lr` now defaults to 3e-4: 10.2% [9.7, 10.8] lower perplexity than the old default. The runs, with per-row losses, are in `docs/results/capacity_lr_sweep_2026-12-22.json`.

Two cautions. The rate was chosen on the same rows it is reported on; both arms had the same choice, so the comparison between them is fair, but the absolute numbers are slightly optimistic. And the repository's published margin, 5.0% against AIR-style frozen bases at n = 6 (`docs/benchmarks.md`), was measured at the old default, against frozen arms that trained with plain KD rather than LRD's code path. Under this control the old default gives 1.8%, so the move from 5.0% to 2.7% comes from changing the control, not the learning rate. These runs also used `v_every=1`.

**Update, 29 December 2026.** Part `i` of `permanence.py` repeats this comparison at today's defaults (`v_every=4`, `v_lr` 0.004), with the rule fixed before the runs: each arm takes the rate in {1e-3, 3e-4, 1e-4} with the lowest validation perplexity (held-out rows 2048–2303, averaged over seeds) and is reported on the test rows (2304–2559). Both arms chose 3e-4. LRD reached 70.20 against 71.89 for the frozen basis, 2.35% lower [2.04, 2.66], better on every seed (171–195 of 256 rows each), in the same wall time. Results: `docs/results/lrd_v_vs_frozen_2026-12-29.json`; this is the number the README now states.

### LRD against the lab's prune-and-distill recipe

The study's recipe (energy-selected initialization, forward KL, lr 2e-4, cosine schedule) against LRD in the section 4 protocol: 2 × 128 tokens per update, the study's WikiText-2 test rows. LRD runs at lr 2e-4 to match. The only other rate tried, 5e-4 on seed 0, was worse (89.1).

| Updates | Lab recipe (3 seeds) | LRD at lr 1e-3 | LRD at lr 2e-4 (3 seeds) |
|---:|---:|---:|---:|
| 2,048 | 87.6 / 86.1 / 85.8 | 100.8 | **84.2 / 82.8 / 82.6** |
| 8,192 | 63.8 / 63.3 / 63.7 | 70.4 | **61.1 / 61.4 / 60.8** |

```{image} assets/results_llm.png
:class: only-light
:alt: Perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three seeds each
```

```{image} assets/results_llm-dark.png
:class: only-dark
:alt: Perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three seeds each
```

Lab-recipe seeds 0 and 2 at 8,192 updates are the reruns from section 4: seed 0 with the zero-row guard below, seed 2 without the BOS row. At matched updates and tokens, every LRD seed beats every lab-recipe seed: 3.8% lower perplexity at 2,048 updates, 3.9% at 8,192. LRD costs about 1.8 times the wall time per update (about 715 s against 400 s at 8,192 updates on an L4), so at matched wall time the lab recipe is still ahead with `v_every=1`. At the `v_every=4` default adopted later, LRD won all nine equal-time runs on three larger teachers ([benchmarks](benchmarks.md)). The prefix route still helps this better student, by less: at 8,192 updates it cuts perplexity 7.1% with the teacher fit and 12.6% with the labels fit, against 8.7% and 14.0% for the lab recipe.

### A guard for zero embedding rows

`substill.freeze_zero_embedding_rows` finds embedding rows that are exactly zero, warns, and zeroes their gradient so they stay at zero, which the teacher was trained with. `distill` calls it, and LRD freezes the matching rows of its residual. With the guard on, the lab recipe's failing seed 0 trains through all 8,192 updates on the original rows, BOS row included: perplexity 63.83, against 63.84 with the row removed, and the same route gain (8.8%). Tests cover the explosion without the guard and its absence with it.

### Restriction memory, and a 1B student

LRD's restriction upcast each bf16 teacher weight slice to float32 and autograd kept every upcast copy for the backward pass. A custom autograd function (`_Restrict`) now saves the bf16 weight and row indices and recomputes the slice in the backward pass. The gains computation no longer builds a full-size intermediate. A test checks that the saved tensors shrink by at least the slice copies. The danube3-4b to 1.05B run in section 4 C ran out of memory on a 44.5 GB L40S before. With these changes and the teacher kept on the CPU, it peaks at 33.0 GiB.

### MLP narrowing with a refitted writer

`substill.compression.mlp_width`, exported at the top level:

- `GramRecorder` collects the Gram matrix of each down-projection's input on calibration data.
- `energy_units` keeps the units that write the most output energy.
- `refit_writer` refits the down-projection by ridge least squares toward the kept columns.
- `narrow_mlp` applies the result to a gated or plain MLP in place.

Tests check the Gram matrix exactly, check the refit against `lstsq` at zero ridge, and check that the refit beats column slicing on calibration data.

### SmolVLA 39% smaller

The plan's milestone was at least 25% fewer parameters. `scripts/capacity/vla_compress.py` compresses the study's SmolVLA policy (SO-100 pick-and-place) in three steps:

1. **Remove dead weight.** The policy reads only the vision-language model's key/value cache, so the language-model head and the last text layer's MLP never affect an action. Removing them (54.7M parameters) leaves every sampled action unchanged, exactly.
2. **Halve every MLP** in the text layers, the vision encoder and the action expert, using `mlp_width`, calibrated on 384 frames from the 12 training episodes (every other training frame).
3. **Recover in two stages:**
   - First the vision-language model alone, trained to match the teacher's prefix keys and values (600 updates, lr 5e-6).
   - Then the action expert alone, trained to the teacher's velocity at the teacher's own denoising states (1,000 updates, lr 5e-6), with four antithetic noise draws per frame (plan item 2).

The stages were designed on 32 development frames from episodes 20–27. A first attempt that trained everything jointly at lr 2e-5 made development error worse: from 0.10–0.12 at the start to 0.3–0.5. In a diagnostic run, cache matching alone brought it to 0.057, and the expert stage after it to 0.038.

Every arm was scored against the full policy with matched noise on the study's 30 held-out test episodes, at the study's test frames and its later frames.

| Variant | Parameters | MSE to teacher, test frames | Later frames |
|---|---:|---:|---:|
| Teacher | 450.0M | | |
| Dead weight removed | 395.4M | 0 (exact) | 0 (exact) |
| Halved, columns kept, no refit | 276.3M | 0.409 | 0.212 |
| Halved, energy selection and refit | 276.3M | 0.032 | 0.023 |
| Recovered, one draw per frame | 276.3M | 0.022 | 0.009 |
| **Recovered, four draws per frame** | **276.3M** | **0.019** | **0.008** |
| Random selection, no refit, then the same recovery | 276.3M | 0.065 | 0.029 |

```{image} assets/results_vla.png
:class: only-light
:alt: SmolVLA parameters down 38.6%, CPU latency down 25.5%, GPU latency down 5.0%; action error to the full policy 0.409 cut only, 0.032 with refit, 0.065 random cut and distill, 0.019 substill
```

```{image} assets/results_vla-dark.png
:class: only-dark
:alt: SmolVLA parameters down 38.6%, CPU latency down 25.5%, GPU latency down 5.0%; action error to the full policy 0.409 cut only, 0.032 with refit, 0.065 random cut and distill, 0.019 substill
```

The final policy is 38.6% smaller than the teacher, and 26.4 of those percentage points come from lossy compression rather than dead weight. Paired episode bootstraps for the final policy:

| Comparison | Test frames | Later frames |
|---|---:|---:|
| Refit against no refit, before training | 92.3% lower [89.9, 94.6], 30/30 | 89.1% lower [81.8, 93.7] |
| Recovery against its start | 39.3% lower [19.2, 55.4] | 65.6% lower [45.5, 77.3] |
| Four draws against one | 13.4% lower [7.8, 17.6] | 13.8% lower [−2.2, 27.1] |
| Four draws against one, first action | 22.3% lower [10.5, 31.7] | 24.5% lower [12.6, 29.3] |
| Energy selection and refit against random selection without refit, same recovery | 70.3% lower [57.0, 80.4] | 72.6% lower [58.5, 81.8] |

Batch-one latency for the full policy (prefix and ten denoising steps): 2.89 s against 2.15 s on 8 CPU threads (25.5% faster), and 0.280 s against 0.266 s on an L4 (5% faster).

Against the recorded demonstrations, the compressed policy's error is 2.09 on the test frames and 0.719 on the later frames, against the teacher's 2.04 and 0.715. Those numbers say little: the error to the teacher (0.019) is about 1% of the teacher's own error to the demonstrations, and the unrecovered refit policy scores *below* the teacher on the test frames (2.04). The demonstration comparison has the proxy problems of section 3, item 5.

What this does not show: task success in closed loop, which needs a robot or simulator; other tasks or embodiments; and variation across recovery seeds, since each arm was trained once. Four antithetic draws, the one robot follow-up kept from section 4, help here too, on test frames and on the first action in both frame sets.

## Reproduce

```bash
export KIT=/path/to/Substill-Capacity-Lab   # the unpacked lab kit; its SHA256SUMS is checked
bash scripts/capacity/submit.sh base m7i.8xlarge setup tests base report compare save emit
bash scripts/capacity/submit.sh protect m7i.8xlarge load=base protect latency emit
bash scripts/capacity/submit.sh language m7i.8xlarge load=base language emit
export IMAGE=anyscale/ray:2.61.0-py312-cu128   # GPU jobs, one per seed; seed 0 also runs the Qwen pair
bash scripts/capacity/submit.sh perm-s0 g6.2xlarge load=base gpuenv permanence:0:a,b:--lrd-lr,1e-3 emit
bash scripts/capacity/submit.sh perm-s1 g6.2xlarge load=base gpuenv permanence:1:a:--lrd-lr,1e-3 emit
bash scripts/capacity/submit.sh perm-s2 g6.2xlarge load=base gpuenv permanence:2:a:--lrd-lr,1e-3 emit
# the cells that hit the BOS row, rerun without it
bash scripts/capacity/submit.sh perm-s0-nobos g6.2xlarge load=base gpuenv \
  permanence:0:a:--budgets,8192,--recipes,energy,--drop-bos-row emit
# round two: the learning-rate sweep (one job per seed), LRD at the lab's rate, the guard, a 1B student
bash scripts/capacity/submit.sh lrsweep-s0 g6.2xlarge load=base gpuenv permanence:0:d emit
# training V against a frozen V at today's defaults, rate chosen on held-out rows (one job per seed)
bash scripts/capacity/submit.sh vvf-s0 g6.2xlarge load=base gpuenv permanence:0:i emit
bash scripts/capacity/submit.sh lrdlr-s0 g6.2xlarge load=base gpuenv \
  permanence:0:a:--budgets,2048,8192,--recipes,lrd,--lrd-lr,2e-4 emit
bash scripts/capacity/submit.sh guard g6.2xlarge load=base gpuenv \
  permanence:0:a:--budgets,8192,--recipes,energy,--guard-zero-rows emit
bash scripts/capacity/submit.sh danube g6e.4xlarge load=base gpuenv permanence:0:c:--budgets,256,2048 emit
# SmolVLA, one job per arm, then merge and compare
bash scripts/capacity/submit.sh vla-base g6.2xlarge load=base vlaenv vla:base emit
bash scripts/capacity/submit.sh vla-multi g6.2xlarge load=base vlaenv vla:multi emit   # also single, random
anyscale job logs --id <job> > job.log
python scripts/capacity/fetch.py job.log <tag> <destination>
python scripts/capacity/vla_compare.py "$KIT" vla.json vla-base/next/vla.json vla-multi/next/vla.json ...
```

The baseline job takes about 25 minutes on a 32-vCPU node; the CPU follow-ups 15–20 minutes; each permanence seed about 45 minutes on one L4. Follow-up jobs restore the baseline's work directory from artifact storage.
