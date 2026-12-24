# Testing capacity after distillation

These experimental PyTorch functions live in `substill.experimental` and are opt-in; they may change in any release. They change the student computation. A learned initialization alone cannot enlarge the set of functions a fixed student can represent. Neither experiment changes the default compression pipeline.

## Causal language models

For an unpadded batch of independent documents, pair the final student state at position i with logits predicting token i+1. Do not include the next token in that position's prefix. The following example fits one small calibration batch. For multiple batches, concatenate fixed-length features and probabilities along dimension zero before fitting.

```python
import torch
from substill.experimental import fit_prefix, prefix_design, prefix_step

# ids [B,T], hidden [B,T,D], student_logits and teacher_logits [B,T,V].
# Both models must be causal and must use the same vocabulary and prefix.
with torch.no_grad():
    d = prefix_design(ids, hidden, student_logits)
    q = d.log_base.exp() * d.mask
    p = teacher_logits.float().softmax(-1).gather(-1, d.ids) * d.mask
    protect = False
    theta = fit_prefix(d.features, q, p, preserve_mass=protect)

# On a new batch, use only the student.
d2 = prefix_design(ids2, hidden2, logits2)
corrected = d2.apply(logits2, theta, preserve_mass=protect)

# At generation time, retain each observed payload's log probability under
# the unmodified model, not the sampled probability after the correction.
observed = logits2[:, :-1].float().log_softmax(-1).gather(
    -1, ids2[:, 1:, None]
).squeeze(-1)
last = prefix_step(ids2, hidden2, logits2[:, -1], observed, theta,
                   preserve_mass=protect)
```

The method shifts logits for distinct token IDs in the current prefix. It uses prefix frequency, recency, current ID, suffix matches of orders 1–4, base surprisal, maximum positive predecessor cosine, prior surprise and interactions. A payload j is paired with state j−1. Each matching suffix ends before the payload. ID slots get one shift regardless of multiplicity. Hidden states must be causal. Reset the prefix at document boundaries and remove padding. Use FP32 logits when checking numerical invariants.

For an active set A and shift b, the exact improvement in teacher KL is

$$
p_A^\top b-\log(1-q(A)+\sum_{j\in A} q_j e^{b_j}).
$$

The design is frozen for the convex fit. A strictly positive ridge makes its minimizer unique. The Newton iteration is capped and backtracked. With `preserve_mass=True` the method subtracts the change in the subset log normalizer from all shifts on A. Only the conditional distribution within A can change. The conditional objective is weighted by p(A) for each row. Reuse the same flag at inference. For other uses `sparse_gain` expects probabilities on distinct active coordinates with zero padding.

`set_prefix_mass(log_base, mask, shift, logit_mass)` generalizes the protected mode. It keeps the within-prefix redistribution `q * exp(shift)` and sets the prefix's total probability to `sigmoid(logit_mass)` per row, scaling every outside probability by one common factor. By the chain rule for KL, the total-mass choice and the within-prefix choice contribute separately to the loss, so the two can be fitted to different targets, for example the mass from observed labels and the redistribution from the teacher.

The reference batch implementation allocates O(B T² F) auxiliary memory for F features and still uses the base vocabulary projection. The single-step implementation uses one sort per row plus a scan of cached states and base log probabilities. It does not implement beam reordering, document packing, KV eviction or a fused sampling kernel. A custom generator must keep those states aligned.

## Attention and action experts

Keep the teacher's GQA groups, head dimension, attention mask, positional encoding and output shape. Fund more query routes by replacing Q with two linear maps before rotary embedding. For a linear layer with a bias-free query and no output bias, collect X at the input to Q on calibration trajectories.

```python
from substill.experimental import route_budget, synthesize_routes

plan = route_budget(720, 64, 10, 15, key_length=177)
X = hidden_before_q.flatten(0, -2).float()
moment = X.T @ X / len(X)
attention.q_proj = synthesize_routes(attention.q_proj.weight, moment, plan.rank)
```

Call this on the full 15-head teacher block. The 10-head count sets the reference budget. Keep K, V and O at their original shapes. Refit O if desired using the actual post-softmax design Z, original output Y and prior W = Oᵀ. Solve `(Z.T @ Z + λI) W_new = Z.T @ Y + λW` in FP64. Use a fresh optimizer after changing modules. Save the two query factors and recreate the module before loading a state dict. `SharedQuery.weight` is the first factor, not an expanded linear map. Code that accesses raw weights for a fused projection requires an adapter.

To weight query errors by their effect on a sampler's final output, accumulate `G` with `euler_adjoint_metric(step, states, probe, modules, dt=-0.1)`. Record the Euler states of one rollout without gradients, pass a probe shaped like the final state and the query modules. The function replays the steps in reverse one at a time and returns `sum g gᵀ` per module, where `g` is the probe's sensitivity at that module's output. Rademacher probes give an unbiased estimate of `JᵀJ`. Scaling a probe by `W^(1/2)` estimates `JᵀWJ`, for example to weight the first executed actions more heavily.

`route_spectrum(W,C,output_metric=G)` also supports a positive definite metric on query coordinates. The retained energies are the squared singular values of G^(1/2) W C^(1/2), with a relative ridge added to C. The unweighted metric is identity. The spectrum can produce factors at any rank with `.factor(rank)`. For equally priced ranks across layers, `allocate_ranks(spectra, budget, floor=...)` is exact for the sum of these separable losses. Capacity retained at one layer does not automatically imply better final actions. A finite-step denoiser still needs evaluation using the complete sampler.

The budget counts Q, O, QK and AV multiply-accumulates. It excludes unchanged K/V, softmax, normalization, rotary operations, activation traffic and launch overhead. It is not a latency bound. Always re-evaluate at deployment context lengths. The solver rejects an infeasible budget.

## Checks

```bash
python -m pytest tests/compression/test_capacity.py
```

The tests cover prefix causality, mass control, duplicate IDs, full vs sparse probabilities, protected mass, Newton stationarity, incremental decoding, local capacity witnesses, spectra, rank allocation and reverse Euler metric accumulation against full autograd. The separate experiment kit exercises the actual Llama and SmolVLA checkpoints.
