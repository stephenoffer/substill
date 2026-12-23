# Benchmarks

Every number here is multi-seed (mean ± standard deviation). Unless a section says
otherwise, the arms are compared at matched steps on identical data. The scripts behind them:

- the corrected n=6 headline and the corrected SVD-method chart:
  `scripts/analysis/lrd_validate.py`, with the statistics from `scripts/analysis/lrd_stats.py`;
- the prune-then-distill chart: `scripts/capacity/permanence.py`
  ([capacity audit, section 5](capacity_audit.md));
- the pre-audit tables (pooled covariance, including the scale and compression-ratio tables):
  `scripts/analysis/lrb.py` and `scripts/analysis/llama_basis.py`;
- the vision table: `scripts/vision/resnet_kd_select.py`.

The full study, with every control and ablation, is the
[LRD write-up](learned_restriction.md); the honesty audit behind the "best prior" column is
[init_findings](init_findings.md).

> **Read [§9 of the LRD write-up](learned_restriction.md) alongside this page.** A soundness
> audit of the restriction map found two bugs that silently produced a student that was *not*
> a restriction of its teacher — on **tied-embedding** models (Llama-3.2) and on **every GQA**
> model (Llama-3, Mistral). Neither is visible in any number on this page, because every
> teacher benchmarked here is MHA with untied embeddings. Both are fixed and pinned by test.
> The numbers below **reproduce** on a fresh harness and are unaffected by those two fixes.
> Two separate bugs in the shared initialization did change the 160M result; see the
> pre-audit note below. The audit also withdraws one false theoretical claim and restates the
> statistics for the small `n` they actually have.

Perplexity (PPL) is on WikiText-2, where **lower is better**. "Best prior" means the
strongest frozen-basis baseline. On the corrected covariance, the frozen bases behind the
2026 SVD-compression methods listed below tie with each other (activation SVD 74.96, AIR
75.00, SVD-LLM 74.97), so the comparison does not depend on which one stands in.

## The controlled result

On `JackFram/llama-160m` compressed 3.07×, training the projection `V` beats freezing it,
with everything else held identical: student geometry, FFN selection, whole heads, data
order, seed and optimizer. All arms run 2000 steps, n=6.

**On the corrected restriction map** (post-audit — this is the number to quote):

| arm | what trains | final PPL (n=6) |
|---|---|---:|
| `pca` — activation SVD | weights, frozen basis | 74.96 ± 1.13 |
| `gn` — AIR (**strongest** frozen principle) | weights, frozen basis | 75.00 ± 1.07 |
| **`substill` / LRD** | weights `D` **+ `V` trained** | **71.25 ± 1.12** |

**−3.75 PPL (−5.0%)** against the strongest frozen basis, 95% CI [−5.16, −2.34] (Welch, dof 10),
**p < 0.001**, and all six LRD seeds beat all six baseline seeds.

> **Update, December 2026: learning rate.** Both arms above ran at LRD's old default learning
> rate, 1e-3, which was too high. A sweep on a different held-out slice (3 seeds, same student
> and step budget) found 3e-4 best for both arms: LRD 70.1, frozen basis 72.1, a margin of
> 2.7% [2.4, 3.1]. LRD's default is now 3e-4. The table above has not been rerun at the new
> rate. Details: [capacity audit, section 5](capacity_audit.md).

Against a different baseline, prune-then-distill (energy-selected channels, then KD), at the
same student size and data and at matched updates and tokens, LRD (at lr 2e-4) wins on every
seed:

```{image} assets/results_llm.png
:class: only-light
:alt: Perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three seeds each
```

```{image} assets/results_llm-dark.png
:class: only-dark
:alt: Perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three seeds each
```

That comparison is per update, not per unit of compute. An LRD update costs about 1.8 times
the wall time of a prune-then-distill update (about 715 s against 400 s for 8,192 updates on
an L4), so **at matched wall time prune-then-distill is still ahead**
([capacity audit, section 5](capacity_audit.md)).

**Pre-audit numbers, for the record** (pooled covariance, before the initialization fixes;
superseded by the corrected n=6 result above):

| arm | what trains | final PPL |
|---|---|---:|
| `pca` | weights, frozen PCA basis | 80.94 ± 0.90 |
| `pca_reparam` (control) | weights `D`, **`V` frozen** | 81.25 ± 1.06 |
| LRD | weights `D` **+ `V` trained** | **75.45 ± 0.79** |

These reported a −6.8% margin. The audit found **two** bugs in the initialization that both arms
share: a mis-scaled RMS gain (39% too large at layer 0), and a residual covariance dominated by
the highest-norm deep layers. Correcting them improves the **baseline** by 5.9 PPL and LRD by
only 2.5, because a trained projection can compensate for a bad start and a frozen basis cannot.
Roughly half the published margin was measured against a handicapped baseline. See
[§10–§11](learned_restriction.md).

In this pre-audit run, `pca_reparam` is the control: it runs LRD's exact code path with the
Stiefel learning rate set to zero, and it reproduces the PCA baseline, so turning on the `V`
coordinate, and nothing else, is what dropped the PPL. The same pre-audit study also compared
LRD with the frozen PCA basis at matched wall-clock ([§3](learned_restriction.md)), giving the
baseline 1.31× the steps to cover LRD's per-step overhead. At about 150 s the two tied
(75.45 ± 0.79 against 75.16 ± 1.06); at about 226 s and 302 s LRD led by 1.12 and 0.82 PPL.
That wall-clock comparison has not been repeated on the corrected map, and it was against the
frozen basis, not prune-then-distill.

## Does it scale? Not established — and the old claim is withdrawn

> The rows below were reported at n=2/n=3. At 1.3B the frozen baseline swings **±68 PPL between
> two seeds**, and the published 2.7B row's own baseline sd (±113) **exceeds its claimed effect**
> (107 PPL). Re-measured at n=4 on the corrected map, 1.3B trends −7.9% with **p = 0.35** — the
> mechanism transfers, the margin is unmeasured. See [§11g](learned_restriction.md).

Repeated on larger Sheared-LLaMA teachers (RMSNorm, untied embeddings):

| teacher | d | compression | best prior | **substill (LRD)** | gain | n |
|---|---:|---:|---:|---:|---:|---:|
| Llama-160M | 768 | 3.07× | 75.00 ± 1.07 | **71.25 ± 1.12** | **−5.0%** | 6 |
| Sheared-LLaMA-1.3B | 2048 | 3.64× | 366.70 ± 0.75 | **341.99 ± 7.15** | **−6.7%** | 2 |
| Sheared-LLaMA-2.7B | 2560 | 9.8× | 635.57 ± 112.87 | **528.66 ± 36.06** | **−16.8%** | 3 |

Only the 160M row is post-audit. The 1.3B and 2.7B rows are pre-audit (pooled covariance)
and were once read as "the win grows with scale". **That claim is withdrawn**
([§11g](learned_restriction.md)): the 2.7B baseline's sd (±113) exceeds the row's claimed
effect, and the corrected 1.3B re-measurement (n=4) gives −7.9% with p = 0.35. The 2.7B
row's tight LRD spread (±36 against ±113) is three seeds and does not establish that
training `V` stabilizes runs at that scale.

## Compression ratio (pre-audit)

> Every row here is pre-audit (pooled covariance, before the initialization fixes). At
> 3.07× it is superseded by the corrected n=6 result above (75.00 against 71.25, −5.0%).
> The two tighter ratios have not been re-measured on the corrected map.

Same `llama-160m` teacher, student width swept down, matched steps:

| student hidden | compression | best prior | **substill (LRD)** | gain |
|---:|---:|---:|---:|---:|
| 384 | 3.07× | 80.94 ± 0.90 | **75.45 ± 0.79** | **−6.8%** |
| 256 | ~5.6× | 92.98 ± 0.34 | **89.02 ± 0.42** | **−4.3%** |
| 192 | ~8.4× | 101.10 ± 1.22 | **97.03 ± 1.40** | **−4.0%** |

In these pre-audit runs the margin was largest at moderate compression and narrowed as the
student got tighter.

## Versus the 2026 SVD-compression wave

Surveying the recent methods (AIR, LASER, Swift-SVD, SVD-LLM v2, IO-SVD, SigmaScale,
COMPOT, SAES-SVD), every one picks its subspace by a *frozen surrogate* (activation,
influence, reconstruction), and not one of them distills through the network.

On the corrected covariance (n=6; [§11b](learned_restriction.md)), all the frozen principles
tie and LRD beats every one:

```{image} assets/results_svd.png
:class: only-light
:alt: Perplexity after distillation: activation SVD 74.96, AIR 75.00, SVD-LLM 74.97, substill 71.25
```

```{image} assets/results_svd-dark.png
:class: only-dark
:alt: Perplexity after distillation: activation SVD 74.96, AIR 75.00, SVD-LLM 74.97, substill 71.25
```

On the earlier, pooled covariance, the same contest read as follows. Reproducing each principle as the frozen basis and distilling identically (llama-160m,
3.07×, n=3), LRD beats the **best** of them, AIR's activation+influence basis at 79.98
PPL, by **5.7% (≈5σ)**.

One detail is worth dwelling on: the surrogate that *minimizes* logit error lands
near-worst on final PPL. The proxy these methods climb does not predict distilled quality.
That is the whole argument for training the basis instead of choosing it.

Rank-allocation methods (UniRank, ARA, LLRC) sit on an orthogonal axis that `substill`'s
differentiable-rank option composes with rather than competes against.

## Vision: the principle transfers, and it locates the win

On ResNet-50 / CIFAR-10 (top-1 accuracy, **higher is better**). A ReLU CNN has no
rotation-equivariant stream, so only channel *selection* is legal here:

| method | top-1 |
|---|---:|
| random init + distill | 0.735 |
| variance-selected restriction | **0.820** |
| KD-selected restriction | 0.813 |

Both restriction variants beat random init by roughly 8 points, so the restriction
*principle* transfers. But they tie each other, because the *learned rotation* that
produces the transformer win is not available under ReLU.

That tie is the point. It is a clean cross-check that the transformer win comes from
*rotating* the subspace, not merely from *selecting* it.
