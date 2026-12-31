# User guide

`substill` offers five entry points. Use **LRD** for Llama-family decoders; it is the
verified method and the one to reach for by default. Use **MLP narrowing** to shrink the MLPs
of any other transformer, such as a vision-language-action policy. Use **`substill.prune`**
and **`substill.prune_while_distilling`** to zero weights in any network. Use
**`substill.vision`** for ResNet classifiers. The older **FSD/CPSD pipeline** is still here for reference, but its headline
numbers did not survive re-measurement, so don't build on it without reading the
[audit](init_findings.md) first.

## Learned Restriction Distillation (LRD)

LRD runs in three phases, exposed both as a one-call function and as an object you can
drive yourself.

### One call

```python
import substill

config = substill.LRDConfig.for_ratio(teacher, width_ratio=0.5, steps=2000)
result = substill.learned_restriction_distill(teacher, train_loader, config=config)
student = result.student            # folded, plain model of the teacher's class
```

`result` is an {class}`~substill.LRDResult`. It carries the trained `student`, the
per-step `history`, the `final_kd` loss, and `max_principal_angle`, which tells you how
far `V` rotated away from its PCA initialization.

Batches can be dicts or the `BatchEncoding` a Hugging Face tokenizer returns, `(input_ids,
attention_mask)` tuples, or plain tensors of token ids.

To watch training, set `log_every` in the config and turn on the `substill` logger, which is
quiet by default:

```python
import logging

logging.basicConfig()
logging.getLogger("substill").setLevel(logging.INFO)
```

### Phase by phase

Drive the phases yourself when you want to inspect or checkpoint between them:

```python
lrd = substill.LearnedRestriction(teacher, config)
lrd.prepare(calib_loader)   # gamma-fold the teacher, profile the residual stream, build V0
lrd.fit(train_loader)       # descend the KD loss in the (V, D) coordinates
student = lrd.fold()        # collapse (V, D) into a plain model of the teacher's class
```

`prepare` folds the teacher's RMSNorm gains into the consuming linears, which preserves
the function exactly. It then measures the residual second moment, selects the FFN neurons
and the `V0` basis, and builds a trainable
{class}`~substill.compression.restricted.RestrictedLlama`.

`fit` trains `V` on the Stiefel manifold and, with `free_core=True` (the default and the
winning arm), a zero-initialized Euclidean residual `D` alongside it. Training starts at
the absorbed-init student, so the same run with `V` frozen (`v_lr` near zero) is the control
that differs only in whether `V` turns.

`fold` returns a plain model of the teacher's class (a Mistral teacher gives a
`MistralForCausalLM`) whose weights are `Vᵀ W_T V (+ D)`. It is
function-identical to the trained module and carries zero inference overhead.

### Configuration

{class}`~substill.LRDConfig` fields (the API reference has the full list):

| field | default | meaning |
|---|---|---|
| `hidden`, `intermediate`, `n_head`, `n_kv` | — | student geometry (use `for_ratio` to derive) |
| `steps` | `2000` | training steps |
| `lr` | `3e-4` | AdamW LR for the Euclidean residual `D` (was `1e-3` before 0.5; 3e-4 gives about 10% lower perplexity) |
| `v_lr` | `0.0` | Stiefel step for `V`, in **radians of subspace rotation per update of `V`** (every `v_every` steps), an upper bound on the rotation; `0` selects the default, `0.002·√v_every` (0.004 at `v_every=4`). It transfers between teachers better than a per-width rule but is still a hyperparameter (see `learned_restriction.md` §9c) |
| `v_every` | `4` | update `V` once every this many steps, caching the student weights in between; every step's gradient still reaches `V`. Runs take 14–23% less time. Was every step before 0.5; `1` reproduces earlier results |
| `kd` | `"forward_kl"` | KD objective: `forward_kl` / `reverse_kl` / `distillm_skl` / `distillm_srkl` (DistiLLM's skew KL and skew reverse KL); `skew_kl` is `KL(p_s ‖ 0.1·p_t + 0.9·p_s)`, a weak signal bounded by 0.105 nats per token, kept for older results |
| `basis` | `"pca"` | `V0` initializer: `pca` / `identity` / `gn` |
| `free_core` | `True` | train `V` **and** `D` jointly (the verified winner) |

Rather than hand-specifying the geometry, size the student from a compression ratio:

```python
config = substill.LRDConfig.for_ratio(teacher, width_ratio=0.5, steps=2000, kd="distillm_skl")
geom = substill.plan_restricted_geometry(teacher, width_ratio=0.5)   # inspect the choice
```

**Scope.** LRD supports bias-free RMSNorm decoders of the Llama family (Llama, Mistral).
{func}`~substill.learned_restriction_distill` validates the teacher and raises a clear
`NotImplementedError` on an unsupported architecture, so you will not get a silently wrong
student.

## MLP narrowing (any transformer)

When LRD does not apply, for example to a vision-language-action policy, you can still shrink
the MLPs, which usually hold most of the parameters. Score each hidden unit by the output
energy it writes on calibration data, keep the top units, and refit the layer's output
weights by ridge least squares so the kept units cover for the dropped ones. Then distill
against the original.

```{image} assets/mlp_narrowing.gif
:class: only-light
:alt: Four steps: score hidden units by output energy, keep the top half, refit the output weights (action error 0.409 to 0.032), recover by distillation (0.019)
```

```{image} assets/mlp_narrowing-dark.gif
:class: only-dark
:alt: Four steps: score hidden units by output energy, keep the top half, refit the output weights (action error 0.409 to 0.032), recover by distillation (0.019)
```

```python
import substill

report = substill.shrink_mlps(model, calibration_batches, keep=0.5)
print(report.kind, report.select)  # language energy, for a causal language model
```

`shrink_mlps` finds every MLP with `gate_proj`/`up_proj`/`down_proj`, `gate_up_proj`/`down_proj`
or `fc1`/`fc2` layers and records each one's Gram on the calibration batches, leaving out
positions an `attention_mask` marks as padding. It keeps `keep` of each MLP's units, in
multiples of 32, refits the down-projection and narrows the MLP in place. A Hugging Face
model's `config.intermediate_size` follows, so `save_pretrained` output reloads. A dict batch
is passed by name, `model(**batch)`; a LeRobot policy takes its batch whole, so pass
`forward=lambda policy, batch: policy(batch)`.

**Settings by model kind.** How it picks the units depends on what `substill.model_kind(model)`
says the model is. What you pass wins: `select="energy"`, `"obs"` or `"swaps"` to choose the
method, or `kind=` when the guess is wrong. `report.kind` and `report.select` say what was used.

| Kind | Recognized by | Units chosen by |
|---|---|---|
| `"policy"` | a LeRobot policy, or a class name with `Policy`, `VLA` or `ActionPrediction` | the error after the refit |
| `"vision"` | a timm or torchvision model, or a Hugging Face config with `num_channels` and no `vocab_size` | the error after the refit (`exchange_units`, below) |
| `"language"` | a class name with `ForCausalLM` or `LMHeadModel` | output energy (`energy_units`, `refit_writer`) |
| `None` | a model with both a text and a vision tower (CLIP, LLaVA), or any other Hugging Face model with a `vocab_size`, such as an encoder classifier | output energy |

The checks run in that order, except that a model with both towers is `None` before the vision
check. When none of them applies, the first convolution or embedding in `model.modules()`
decides: an `nn.Conv2d` or `nn.Conv3d` means `"vision"`, and an `nn.Embedding` means
`"language"` when the last `nn.Linear` predicts that embedding's vocabulary. Anything else is
`None`.

`shrink_mlps` finds MLPs by their layer names, so it needs a model that uses them. timm's ViT,
DeiT, Swin and ConvNeXt name theirs `fc1`/`fc2`; torchvision's ViT, Swin and ConvNeXt number
their MLP layers instead, and `shrink_mlps` raises `ValueError` on them. The vision results
below are on timm models.

The same steps by hand:

```python
mlps = [layer.mlp for layer in model.model.layers]
with substill.GramRecorder([m.down_proj for m in mlps]) as rec:
    for batch in calibration_batches:
        model(**batch)

for m, gram in zip(mlps, rec.gram):
    keep = substill.energy_units(gram, m.down_proj.weight, keep=m.down_proj.in_features // 2)
    weight = substill.refit_writer(gram, m.down_proj.weight, keep)
    substill.narrow_mlp(m, keep, writer_weight=weight)

model.config.intermediate_size = mlps[0].down_proj.in_features  # save_pretrained now reloads
```

`narrow_mlp` handles gated (`gate_proj`/`up_proj`/`down_proj`) and plain (`fc1`/`fc2`)
layouts. `GramRecorder` takes an optional `select(module, x)` to drop rows that should not
count, such as padded positions. `refit_writer`'s `ridge` (default 0.01, relative to the mean
diagonal of the kept units' Gram block) pulls the refit toward the kept columns.

On SmolVLA, halving every MLP this way and then distilling in two stages (the
vision-language model on the teacher's key/value cache, then the action expert on the
teacher's denoising velocity) gave a policy 39% smaller whose actions stay close to the
original's. The recipe is `scripts/capacity/vla_compress.py`; the numbers are in the
[capacity audit](capacity_audit.md).

### Choosing units by the error after the refit (vision models, robot policies)

The energy ranking scores each unit alone, so it can keep two units that write the same thing,
and the refit cannot bring back a direction no kept unit carries. `exchange_units` instead
scores each unit by what deleting it costs while the others are free to compensate. It drops
units in 64 blocks, rescoring the rest after each block so two units that back each other up are
not dropped together. It then proposes up to 64 disjoint one-for-one swaps at a time and keeps
the batch if the refitted error falls, halving the batch when it doesn't; swaps within an
accepted batch are not checked one by one. It returns the units and the refitted down-projection together:

```python
for m, gram in zip(mlps, rec.gram):
    fit = substill.exchange_units(gram, m.down_proj.weight, keep=m.down_proj.in_features // 2)
    substill.narrow_mlp(m, fit.units, writer_weight=fit.writer)
```

Halving every MLP of SmolVLA this way, with no training, leaves its actions 41% closer to the
full policy's than the energy refit does on the 30 held-out test frames (mean squared
difference 0.019 against 0.032), and 43% closer on the 30 later frames. Calibrated on the
other half of the training frames, the gains are 32% and 45%. On five timm vision models
(ViT-B/16, DeiT-B, CLIP ViT-B/16, Swin-B and ConvNeXt-B) at 75% and 50% of each MLP, it keeps
more ImageNetV2 top-1 in 9 of the 10 cases, by 0.8 points on average and up to 2.2 (ConvNeXt-B
at half width). The gain is in the start: after SmolVLA's two-stage distillation, a start chosen
with one-shot ranking and swaps ended level with the energy start (0.018 against 0.019 on the
test frames, 0.0081 against 0.0079 on the later ones), so it matters most when the shrunk model
is used without training. For language models, keep `energy_units` and
`refit_writer`, which is what `shrink_mlps` does for them.

It solves dense float64 systems, slower than the energy refit: 30 seconds for all of SmolVLA's
MLPs on one L4 GPU, against 2. The defaults are the measured setting (`initial="greedy"`,
`damping="shrinkage"`, `ridge=0.01`, `rounds=3`); `rounds=0` skips the swaps. The experiment
and every arm's numbers are in
[`experiments/exchange`](https://github.com/stephenoffer/substill/tree/main/experiments/exchange).

### Refitting on the narrowed network (language models)

The energy refit fits each down-projection on the original model's activations, one layer at a
time. Once earlier layers are narrowed, a kept unit sees different inputs. `refit="paired"`
keeps the same units but refits each block's down-projection in turn on the narrowed network's
own activations, toward mostly what the original MLP would write there, plus some of what it
wrote on the original inputs and some of the drift the block receives:

```python
report = substill.shrink_mlps(model, calibration_batches, keep=0.5, refit="paired")
```

With every MLP of Qwen2.5-0.5B, Llama-3.2-1B, Qwen2.5-1.5B and SmolLM2-1.7B at 75% or 50% of
its units, and no training, it gave lower WikiText-2 perplexity than the energy refit in 7 of
the 8 cases (the eighth level) and 3.5% lower on geometric mean. The gain grows with the cut:
1.7–1.8% at 75%, and 5.5–8.3% at half width on three of the four models. One run per case,
calibrated on 128 C4 windows of 2,048 tokens; the experiment is in
[`experiments/paired`](https://github.com/stephenoffer/substill/tree/main/experiments/paired).

It works on decoders whose blocks add the MLP's write to the residual stream unscaled (Llama,
Qwen2, SmolLM2), with `select="energy"`; it checks both, and that replaying the blocks
reproduces the model's forward pass, before changing anything. It holds every calibration
batch's hidden states twice, and took 9–52 seconds on one L40S for these models. The gain is in
the start: with a third of Llama-3.2-1B and Qwen2.5-1.5B removed and the same 6,000 steps of
distillation from each start, the two ended level. Use it when the shrunk model runs without
training; the default stays the energy refit.
`substill.refit_paired_writer` is the solver, for other block layouts.


## Any network: prune, then prune while distilling

`substill.prune` zeros weights in place, in one shot. `substill.prune_while_distilling` returns
a pruned copy, trained to match the original while the last weights are cut. Both take the
model and a list (or `DataLoader`) of calibration batches, and run the same three steps:

1. **A share per layer.** With a `loss`, one backward pass through the original per calibration
   batch (every batch, unless `budget_batches` sets how many) ranks the weights by an estimate
   of what zeroing each would cost, and one threshold over the whole model gives each layer its
   share, within `spread` (0.1) of the target. Only the ranking is used: the estimate is scaled
   by the batch's length. Without a loss, every layer gets the same share.
2. **A refitted cut.** Layers are pruned in the order the forward pass reaches them, each on
   inputs that have come through the layers already pruned; when blocks nest (a Swin stage),
   each innermost block counts on its own. Each row keeps the weights that write the most
   signal, and the rest are corrected to keep its output, with SparseGPT's block-by-block
   approximation of the least-squares refit.
3. **The rest during training** (`prune_while_distilling` only). The copy is cut to
   `start_gap` below each layer's target, then trained to match the original while
   `GradualPruner` removes the rest over the first `ramp` (60%) of the steps.

The copy trains every parameter, including any frozen in the original, which is left as it
was. A model held in bfloat16 or float16 is copied to float32, since AdamW's small steps round
away in half precision, so the student comes back in float32; a bfloat16 model's copy runs
under bfloat16 autocast, as in the measured runs. Positions the batch's `attention_mask` marks
as padding are left out of the default distillation loss, and of the statistics behind the
budget, the refit and the cuts made during training, for every layer whose rows line up with
the mask's positions (recurrent layers, `nn.MultiheadAttention` projections and routed experts
still count them).

```python
import torch.nn.functional as F
import substill

report = substill.prune(model, calib, sparsity=0.5)  # in place
print(f"{report.overall:.0%} zeroed; dense: {report.dense}; not reached: {report.unseen}")

# or, starting from the unpruned model:
result = substill.prune_while_distilling(
    model, calib, train_loader, sparsity=0.7, steps=3000,  # lr and start_gap: by model kind
    loss=lambda m, batch: F.cross_entropy(m(batch[0]), batch[1]),  # optional: a share per layer
)
student = result.student  # the original model is unchanged
```

**Settings by model kind.** `prune_while_distilling` takes its learning rate and starting gap
from the runs measured on the model's kind, as `substill.model_kind(model)` guesses it (see
[MLP narrowing](#mlp-narrowing-any-transformer) for how). Anything you pass wins, and `kind=` corrects
a wrong guess. `result.kind`, `result.lr` and `result.start_gap` say what was used.

| Kind | `lr` | `start_gap` |
|---|---|---|
| `"language"` | `1e-5` | `0.2`: the last 20 points are cut during training |
| `"vision"` | `1e-4` | `0`: cut once to the target, then distill, which kept more of ViT-B/16 and ResNet-50 at 70% (one run each, by 0.7 and 1.2 points) |
| `"policy"`, or no kind | pass `lr` | `0.2` |

A batch can be a dict (passed by name), a tensor, or a tuple such as `(images, labels)` or
`(input_ids, attention_mask)`; for anything else, pass `forward=lambda model, batch: ...`. The
default distillation loss is forward KL between the two models' logits, which fits classifiers
and language models. For other outputs, such as a segmentation map or an embedding, pass
`kd=lambda student_out, teacher_out, batch: ...`.

**What it prunes.** Every weight matrix that the forward pass reaches through one of these
layers:

| Layer | One matrix is | It multiplies |
|---|---|---|
| `nn.Linear`, Hugging Face `Conv1D` | `out × in` | the input |
| `nn.Conv1d`, `Conv2d`, `Conv3d` | `out/groups × (in/groups · kernel)`, one per group | each input patch |
| `nn.ConvTranspose1d`, `2d`, `3d` | `(out/groups · kernel) × in/groups`, one per group | each input position |
| `nn.MultiheadAttention` | query, key, value and output projections | their inputs |
| `nn.RNN`, `nn.LSTM`, `nn.GRU` and cells | each layer's and direction's input and hidden weights | each step's input and previous state |
| a 3-D parameter of any other module, such as fused experts | `out × in`, one per expert | what `F.linear` multiplies by that expert |

The output head (the last matrix reached) and a convolutional input stem (the first, if it is a
convolution) stay dense unless you pass `layers`. The report names the matrices the calibration
data never reached, which are left alone, and in `uncovered` the parameters no supported layer
holds, including weight-normed layers, whose weight is recomputed on every call and so is
left alone. A custom module that sends its weights through `torch.nn.functional.linear` can be added
with `substill.compression.matrices.register`. A module that uses a layer's weight directly,
as Hugging Face's Mamba does with `conv1d.weight` and `dt_proj.weight` in its plain PyTorch
path, leaves that layer unreached. Hugging Face
mixture-of-experts models are switched to their one-expert-at-a-time path while substill runs,
so each expert is pruned on the tokens routed to it.

**How much calibration data.** A layer's refit is only as good as its view of the layer's inputs.
Give it more input vectors than the layer has inputs (tokens, or image positions for a
convolution): a 4,864-wide down-projection needs more than 4,864 calibration tokens. With
fewer, the refit fits the calibration data and loses part of its advantage on new data.

**Measured on.** With the defaults and no training, `substill.prune` keeps more quality than
magnitude pruning of the same matrices on every network below, both at half of every matrix
and in the 2:4 pattern. Quality is top-1 accuracy on 8,000 held-out ImageNetV2 images for the
vision models, accuracy above chance on SST-2 validation for DistilBERT, and accuracy above
chance on ARC-Easy and HellaSwag for OLMoE and Mamba, each as a share of the original's. The runs and
their rules are in [`experiments/anynet`](https://github.com/stephenoffer/substill/tree/main/experiments/anynet).

| Network | Matrices pruned | Half: substill | Half: magnitude | 2:4: substill | 2:4: magnitude |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 52 | 96.1% | 55.4% | 84.7% | 19.0% |
| MobileNetV3-Large | 62 | 47.5% | 0.1% | | |
| EfficientNet-B0 | 80 | 67.7% | 0.5% | | |
| ConvNeXt-T | 57 | 97.3% | 95.2% | | |
| ViT-B/16 | 48 | 99.5% | 95.2% | 97.7% | 85.1% |
| Swin-T | 51 | 94.4% | 88.2% | 80.9% | 60.2% |
| DistilBERT, SST-2 | 37 | 98.3% | 96.1% | 100.6% | 86.3% |
| OLMoE-1B-7B | 96 | 90.8% | 87.2% | 78.1% | 71.9% |
| Mamba-790m | 144 | 81.8% | 24.2% | 70.6% | 19.0% |

The blank 2:4 cells are networks with depthwise convolutions, whose rows of 9, 25 or 49 weights
four does not divide.

## Single weights (any linear layer)

Language models use nearly all of their MLP units, but not all of their weights. Each weight
writes output energy `W_ij² · E[x_j²]`. The default rule zeroes the weights that cost least to
remove once the rest of the row has absorbed their error through the inverse Gram matrix. It
scores each by `W_ij² / [A⁻¹]_jj`, with `A = E[x xᵀ]` plus damping of 1% of its mean diagonal,
which equals the energy when inputs are uncorrelated (the Optimal Brain Surgeon correction).
As in SparseGPT, the inverse diagonal is the sequential one from a Cholesky factor, so after
the first column it is `[(A_{j:,j:})⁻¹]_{00}`, which depends on column order, and the
correction is SparseGPT's block-by-block approximation of the least-squares refit. Unlike
SparseGPT, which thresholds each 128-column block across all rows, every row loses the same
number of weights in each block. Prune one
decoder layer at a time, recording each layer's Grams on
the outputs of the layers already pruned, then distill with the zeroed weights held at zero.

```python
import torch
from substill import GramRecorder
from substill.compression.weight_prune import prune_weights

for layer in model.model.layers:
    linears = [m for m in layer.modules() if isinstance(m, torch.nn.Linear)]
    with GramRecorder(linears) as rec:
        for batch in calibration_batches:  # inputs to this layer, already through the pruned ones
            layer(batch, **layer_kwargs)
    for lin, gram in zip(linears, rec.gram):
        lin.weight.data = prune_weights(lin.weight.data, gram, sparsity=0.5)  # or n=2, m=4
```

`how` picks the rule: `"refit"` (default, above), `"energy"` (rank by `W_ij² · E[x_j²]`, no
refit), `"magnitude"` or `"random"`. `n=2, m=4` gives the 2:4 pattern GPUs accelerate in linear layers (in a convolution the groups
of four run along its flattened channel-and-kernel order). Zeroed
weights save memory and time only with sparse storage or kernels. `scripts/junk/llm_weights.py` has the full layer-by-layer
loop; on fourteen LLMs, two of them mixture-of-experts, it removes 8–34% of all parameters with quality within 1% and no training
([results](junk.md#single-weights)).

### Removing more: a budget per layer, cut during training

To go further than the free 8–34%, two changes beat pruning once and then distilling.

- **Give each layer its own share.** Layers differ in how much the loss depends on them.
  `OutputSensitivity` records the loss gradient at every output of every layer over a few
  backward passes of the original model, `loss_saliency` turns it into the estimated cost of
  zeroing each weight, and `layer_sparsities` sets one threshold for the whole model, keeping
  every layer within 0.1 of the overall target.
- **Cut while you distill.** Prune 20 points short of each layer's target, then let
  `GradualPruner` take the rest during training, a little at a time on a cubic schedule, by
  the signal each weight carries on the training batches. Cut weights stay at zero.

```python
import torch
from substill.compression.allocation import OutputSensitivity, layer_sparsities, loss_saliency
from substill.compression.gradual import GradualPruner

linears = [m for layer in model.model.layers for m in layer.modules()
           if isinstance(m, torch.nn.Linear)]
model.requires_grad_(False)  # gradients reach the outputs through the input embeddings
model.get_input_embeddings().register_forward_hook(lambda m, a, out: out.requires_grad_())
with OutputSensitivity(linears) as rec:
    for ids in calibration_sequences[:32]:  # one sequence per backward pass
        model(ids[None], labels=ids[None]).loss.backward()
saliency = [loss_saliency(lin.weight, rec.sensitivity(i), rec.input_energy(i))
            for i, lin in enumerate(linears)]
targets = layer_sparsities(saliency, target=0.7)

# prune each layer to target - 0.2 with prune_weights (the loop above), then distill:
pruner = GradualPruner(linears, targets, steps=3000, start=[t - 0.2 for t in targets])
for batch in train_batches:
    distillation_loss(teacher, model, batch).backward()
    optimizer.step()
    optimizer.zero_grad()
    pruner.step(optimizer)
pruner.remove()
```

At 70% of every decoder linear layer's weights removed, with 3,000 steps of distillation (4 ×
1,024 C4 tokens, forward KL) and quality measured as the share of the original's above-chance
accuracy on ARC-Easy and HellaSwag:

| Recipe | Qwen2.5-0.5B | Llama-3.2-1B |
|---|---:|---:|
| Prune to 70% once, then distill | 58.6% | 56.2% |
| Prune while distilling, every layer 70% | 64.9% | 58.1% |
| Prune while distilling, a budget per layer | **67.0%** | **60.8%** |

Each figure is a mean over runs: two, ten and three on Qwen (58.1–59.1%, 62.3–67.2%,
66.2–68.4%), two, seven and three on Llama (56.1–56.2%, 57.4–58.9%, 59.4–62.4%); the last row's
three runs use different orders of the training data. WikiText-2 perplexity falls with every
row, and no two rows' ranges overlap (Qwen 29.1, 26.6–27.6, 24.3–24.5; Llama 26.4,
25.2–25.4, 23.6–23.7). At 50% and 60% removed, the budget per layer also beat equal cuts in each of
four single runs on these two models, by 2.7 to 5.4 points, with lower perplexity in each. On
Gemma-3-1B at 70% removed, with gradient accumulation over two batches, the budget per layer
keeps 62.4% against 59.2% for equal cuts on average over three orders of the training data
(+2.7 to +3.7 points in each), with lower perplexity in every run (20.6–20.8 against 21.3).

The numbers above come from `experiments/refine`, which assembles the recipe by hand from these
building blocks. `substill.prune_while_distilling` runs the same steps in one call (see
[Any network](#any-network-prune-then-prune-while-distilling)). Run on Qwen2.5-0.5B over the
same three orders of the training data, it kept 65.1% of its quality on average (62.5% to
67.2%) against the recipe's 67.0%, within the two points set before the runs, with the same
perplexity (24.3); its per-matrix shares and cut schedule match the recipe's exactly.

## Vision (ResNet)

`substill.vision` applies the same activation-subspace idea to convolutional classifiers.
Rank a ResNet's channels, narrow each bottleneck, absorb the teacher's conv weights, and
distill on class logits.

```python
from substill.vision import channel_variance_scores, build_resnet_student, distill_classifier

scores = channel_variance_scores(teacher, calib_loader)
student, info = build_resnet_student(teacher, scores, width_ratio=0.5)
distill_classifier(teacher, student, train_loader, val_loader=val_loader)
```

Note that a ReLU CNN has no rotation-equivariant residual stream, so the learned rotation
that drives the LRD win is not available here. Channel *selection* is, and it still beats
random init by about 2 points on ResNet-50 / CIFAR-10. See [concepts](concepts.md) for why.

## FSD/CPSD pipeline (earlier method)

`substill.FSDPipeline` is the earlier, more general activation-subspace pipeline. Its
headline numbers were **not** reproduced under compute matching (see the
[audit](init_findings.md)), so it is kept for reference and for the profiling and loss
machinery it exposes.

```python
pipe = substill.FSDPipeline(teacher, config=substill.FSDConfig(arch_multiplier=0.5))
result = pipe.run(calib_loader, train_loader)
student = pipe.student
```

To profile a model family autodetection doesn't recognize, pass the branches yourself with
`substill.profile(model, loader, branches=[substill.BranchSpec(...)])`, or register a detector
with {func}`~substill.register_detector`.

The lower-level stages remain public for custom pipelines: {func}`~substill.profile`,
{func}`~substill.build_student`, {func}`~substill.distill`, and the basis-invariant
{class}`~substill.F_ASDLoss`.
