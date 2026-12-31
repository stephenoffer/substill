# How much of a popular model is junk?

We took 23 popular open models (fourteen LLMs from 0.5B to 14B parameters, two of them
mixture-of-experts models; seven ImageNet classifiers; two robot policies) and asked one
question: how much of each model can you delete before it notices? Every number on this page comes from a JSON file in
[`docs/results/junk/`](https://github.com/stephenoffer/substill/tree/main/docs/results/junk).

## What we found

```{image} assets/junk_weights.gif
:class: only-light
:alt: Animation: quality kept as substill zeroes single weights in fourteen LLMs with no training. Every model keeps its quality through its first 8 to 34 percent, and magnitude pruning at the same 50 percent cut lands far below most of the curves
```

```{image} assets/junk_weights-dark.gif
:class: only-dark
:alt: Animation: quality kept as substill zeroes single weights in fourteen LLMs with no training. Every model keeps its quality through its first 8 to 34 percent, and magnitude pruning at the same 50 percent cut lands far below most of the curves
```

- **Substill beats magnitude pruning on all fourteen LLMs.** Zero half of every decoder weight
  with no training: substill's choice keeps 77–95% of quality, the usual magnitude rule
  30–88%. On Qwen2.5-7B that is 95% against 30%; on Qwen1.5-MoE, 85% against 49%.
- **A third of ViT-L/16 is removable.** Delete 33% of its parameters and distill for 29
  minutes on one GPU, on about 100,000 unlabeled images: it keeps 98% of its ImageNetV2
  accuracy (75.1% against 76.6%). With no training at all, 13% of it goes for free (76.4%).
- **ConvNeXt-B at half size keeps 95%.** 47% of its parameters deleted, 18 minutes of
  distillation: 72.5% top-1 against the original's 76.4%.
- **More than a fifth of SmolVLA is free.** With no training, deleting 23% of the robot policy's
  parameters moves its actions by less than 1% of the policy's own error against the human
  demonstrations. Twelve points of that are weights no action ever reads (the language-model
  head and the last text layer's MLP). With recovery training it gets
  [39% smaller](capacity_audit.md).
- **The junk is specific weights, not slack.** Delete the same number of *random* units (with no
  refit) and the models collapse. At a third of its parameters gone, ViT-B keeps 89% of its
  accuracy with substill's choice and 9% with random units; Llama-3.1-8B's perplexity goes to 21
  with substill's choice and to 17,214 with random units.
- **The refit is what makes deletion survivable in vision.** Without it, ConvNeXt-B at 47%
  deleted keeps 4% of its accuracy; with it, 83%.
- **The bigger ViT carries more junk.** The weakest half of ViT-L's MLP units write 10% of its
  MLP output energy, against ViT-B's 15%. Delete 46–47% of each and distill: ViT-L keeps 95% of its
  accuracy, ViT-B 89%.
- **In LLMs the junk is in single weights, not whole units.** Deleting whole MLP units, heads
  or layers costs every LLM we tested, but scoring *individual weights* by the signal they carry
  finds 8–34% of every one removable with no training and quality within 1%: 34% of Qwen3-8B,
  29% of Mistral-7B, 25% of Phi-4-mini, 18% of Gemma-2-9B, and 9% of both mixture-of-experts
  models, experts included.
- **A third of Llama-3.2-1B comes back to 96%.** Zero 33% of its parameters weight by weight
  and distill for 6,000 steps: it keeps 95.9% of its benchmark quality (perplexity 11.31 against
  9.50). Cutting the same share from MLP width and training identically reaches 67%.
- **Up to 15% of an LLM is vocabulary English never uses.** Tokens absent from 46M tokens of
  C4 are 35% of Llama 3's vocabulary, 47% of Qwen's and 49% of Gemma 3's. Trimming them removes
  4.5% of Llama-3.1-8B, 13% of Qwen2.5-0.5B and 14.7% of Gemma-3-1B at 99.7–100.3% of
  benchmark quality.
- **OpenVLA**, a robot policy built on Llama-2-7B, uses its MLP units the way the LLMs do:
  deleting 6% of it changes most of its action tokens.

## How we measured it

Each model's MLPs hold most of its parameters: 59–78% in the LLMs, 64–66% in the vision
transformers, 95% in
ConvNeXt-B, 92% in ResNet-50's bottlenecks. For every MLP we ran the model on calibration data,
ranked the MLP's hidden units by the output energy each one writes (`E[a_j²]·‖W_down[:, j]‖²`),
deleted the weakest ones, and refitted the layer's output weights by least squares so the kept
units cover for the deleted ones. These are substill's [`GramRecorder`, `energy_units`,
`refit_writer` and `narrow_mlp`](guide.md#mlp-narrowing-any-transformer). In ResNet-50 the
"units" are the two inner channel sets of each bottleneck. Attention, embeddings and norms were
left alone, so every percentage below is a share of the *whole* model's parameters.

Two allocations: `uniform` keeps the same fraction of every layer, which gives an ordinary model
of the original class; `global` lets layers compete on their share of their own layer's energy.
Uniform was the better default (see below), and it is what this page reports unless it says
otherwise.

Two controls, at 80% and 50% of units kept: the same ranking without the refit, and random units
without the refit. They separate "this model tolerates deletion" from "these weights are junk".

| | Calibration | Evaluation |
|---|---|---|
| LLMs | 128 windows of 2,048 tokens from C4 | WikiText-2 test perplexity (64 windows of 2,048), and the first 1,000 items of ARC-Easy and of HellaSwag, length-normalized log-likelihood |
| Vision | 2,000 ImageNetV2 images | the other 8,000 ImageNetV2 images, top-1 |
| SmolVLA | 384 frames from the 12 training episodes | 30 held-out episodes at two frame sets, MSE to the full policy's actions with matched noise |
| OpenVLA | 384 Bridge frames from episodes 0–47, teacher-forced on the full policy's action tokens | 192 Bridge frames from episodes 2000–2095, greedy action tokens |

"Within 1%" means: top-1 at least 99% of the original's (vision); mean ARC-Easy and HellaSwag
accuracy *above chance* at least 99% of the original's (LLMs); added action error at most 1% of
the full policy's own error to the human demonstrations, on both frame sets (SmolVLA); at least
99% of action tokens unchanged (OpenVLA).

## Deletion with no training

```{image} assets/junk_oneshot.png
:class: only-light
:alt: Quality kept with half of every MLP deleted and no retraining: ViT-L 95%, ViT-B 89%, CLIP ViT-B 85%, Swin-B 84%, ConvNeXt-B 83%, DeiT-B 81%, OLMo-2-7B 67%, the other LLMs 46-61%, ResNet-50 26%
```

```{image} assets/junk_oneshot-dark.png
:class: only-dark
:alt: Quality kept with half of every MLP deleted and no retraining: ViT-L 95%, ViT-B 89%, CLIP ViT-B 85%, Swin-B 84%, ConvNeXt-B 83%, DeiT-B 81%, OLMo-2-7B 67%, the other LLMs 46-61%, ResNet-50 26%
```

| Model | Parameters | Deletable within 1% | Half of every MLP deleted: parameters gone, quality kept | Energy written by the weakest half of MLP units |
|---|---:|---:|---:|---:|
| Llama-3.1-8B | 8,030M | 0% | 35%, 52% | 27% |
| Mistral-7B | 7,242M | 0% | 39%, 53% | 28% |
| Qwen2.5-7B | 7,616M | 0% | 37%, 53% | 22% |
| Qwen3-8B | 8,191M | 0% | 33%, 54% | 21% |
| OLMo-2-7B | 7,299M | 0% | 30%, 67% | 26% |
| SmolLM2-1.7B | 1,711M | 0% | 35%, 56% | 26% |
| Qwen2.5-1.5B | 1,544M | 0% | 37%, 47% | 24% |
| Llama-3.2-1B | 1,236M | 0% | 33%, 55% | 23% |
| Qwen2.5-0.5B | 494M | 6% | 32%, 55% | 23% |
| Gemma-2-9B | 9,242M | 0% | 35%, 59% | 22% |
| Phi-4-mini | 3,836M | 0% | 31%, 61% | 26% |
| Gemma-3-1B | 1,000M | 0% | 31%, 46% | 19% |
| ViT-L/16 | 304M | 13% | 33%, 95% | 10% |
| ViT-B/16 | 87M | 7% | 33%, 89% | 15% |
| ConvNeXt-B | 89M | 12% | 47%, 83% | 22% |
| ResNet-50 | 26M | 0% | 52%, 26% | 25% |
| Swin-B | 88M | 6% | 32%, 84% | 19% |
| DeiT-B | 87M | 7% | 33%, 81% | 14% |
| CLIP ViT-B/16 | 87M | 7% | 33%, 85% | 20% |
| OpenVLA-7B | 7,541M | 0% | 32%, 15% | 18% |
| SmolVLA | 450M | 23% | | |

The last column is a property of the model alone, measured before anything is deleted: the share
of an MLP's output energy written by its weaker half of units, averaged over layers. A low value
means a few units do most of the writing and the rest are close to idle. It picks out the two
ViTs, which take deletion best, but it does not rank the rest: Qwen2.5-7B and ConvNeXt-B both
score 22% and fare very differently.

The two mixture-of-experts models are not in this sweep: `narrow_mlp` narrows dense MLPs, not
expert banks. They are in the single-weight study below.

Compared at a matched share of parameters deleted (the `uniform` curve interpolated to each
`global` run's share), the `global` allocation, which lets redundant layers give up more, lost
to `uniform` on half the models: by up to 12 points of quality on ViT-L, ViT-B and CLIP ViT-B,
and by up to 48 on Llama, Mistral, SmolLM2, Phi-4-mini and the small Qwens. It won at every
share on both Gemmas (+1 to +8 points) and on DeiT-B (+1 to +4), and in places elsewhere:
ConvNeXt-B past half deleted (+15 points at 62%), Qwen3-8B at 13–20% (+7 to +8), and OpenVLA at
9% (+5). The rest were mixed. Energy share is not
comparable across layers in most of these models, so a uniform cut is the safer default.

### Controls

Quality kept with half of every MLP's units deleted, no training:

| Model | Energy ranking + refit | Energy ranking, no refit | Random units, no refit |
|---|---:|---:|---:|
| Llama-3.1-8B | 52% | 52% | 9% |
| Mistral-7B | 53% | 56% | 22% |
| Qwen2.5-7B | 53% | 54% | 39% |
| Qwen3-8B | 54% | 50% | 14% |
| OLMo-2-7B | 67% | 68% | 13% |
| SmolLM2-1.7B | 56% | 50% | 4% |
| Qwen2.5-1.5B | 47% | 47% | 26% |
| Llama-3.2-1B | 55% | 49% | 17% |
| Qwen2.5-0.5B | 55% | 49% | 21% |
| Gemma-2-9B | 59% | 60% | 27% |
| Phi-4-mini | 61% | 55% | 20% |
| Gemma-3-1B | 46% | 39% | 24% |
| ViT-L/16 | 95% | 72% | 46% |
| ViT-B/16 | 89% | 41% | 9% |
| ConvNeXt-B | 83% | 4% | 0% |
| ResNet-50 | 26% | 0% | 0% |
| Swin-B | 84% | 51% | 51% |
| DeiT-B | 81% | 59% | 29% |
| CLIP ViT-B/16 | 85% | 5% | 2% |
| OpenVLA-7B | 15% | 10% | 0% |

In the vision models the refit is the difference between a broken model and a working one: it
adds 22 to 81 points to every one of them. CLIP ViT-B/16 goes from 5% to 85%, ConvNeXt-B from
4% to 83%. The energy ranking matters too: without the refit it beats random units by 26 to 31
points on ViT-L, ViT-B and DeiT-B. In the LLMs, the refit moves accuracy by up to seven points,
in either direction. It does lower perplexity (Llama-3.1-8B at
half: 20.9 with the refit, 23.6 without), but on these benchmarks the ranking does nearly all
the work.

## With a short distillation

```{image} assets/junk_recovery.png
:class: only-light
:alt: Quality kept before and after a short distillation: ViT-L 33% deleted 98%, 47% deleted 95%; ConvNeXt-B 47% deleted 95%, 66% deleted 84%; ViT-B 94% and 89%; ResNet-50 84% and 69%; Llama-3.2-1B at learning rate 1e-5, 13% deleted 92% and 33% deleted 69%, and at 1e-4, 69% and 62%
```

```{image} assets/junk_recovery-dark.png
:class: only-dark
:alt: Quality kept before and after a short distillation: ViT-L 33% deleted 98%, 47% deleted 95%; ConvNeXt-B 47% deleted 95%, 66% deleted 84%; ViT-B 94% and 89%; ResNet-50 84% and 69%; Llama-3.2-1B at learning rate 1e-5, 13% deleted 92% and 33% deleted 69%, and at 1e-4, 69% and 62%
```

The deleted model is trained to copy the original with forward-KL distillation
(`substill.losses.generative_kd.forward_kl`), every weight trainable, AdamW with a short warmup
and cosine decay, one L40S GPU. Vision models train for 4,000 steps of 128 images (96 for ViT-L)
drawn from 104,584 unlabeled ImageNet-train images (about 100 per class), about five passes (3.7 for ViT-L);
labels are never read. Llama-3.2-1B trains for 6,000 steps of 4 × 1,024 tokens of C4 (2 × 1,024
at 13% deleted, which needs more memory), 12M to 25M tokens, none of them from the calibration
shard.

Quality kept, original = 100%:

| Model | Parameters deleted | No training | Distilled | Random units, distilled | Steps × batch, peak learning rate | Training time |
|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt-B | 47% | 83% | 95% | 88% | 4,000 × 128, 5e-5 | 18 min |
| ConvNeXt-B | 66% | 40% | 84% |  | 4,000 × 128, 5e-5 | 17 min |
| Llama-3.2-1B | 33% | 55% | 62% | 59% | 6,000 × 4, 1e-4 | 46 min |
| Llama-3.2-1B | 33% | 55% | 69% | 57% | 6,000 × 4, 1e-5 | 46 min |
| Llama-3.2-1B | 13% | 84% | 92% | 83% | 6,000 × 2, 1e-5 | 35 min |
| Llama-3.2-1B | 13% | 84% | 69% | 67% | 12,000 × 2, 1e-4 | 69 min |
| ResNet-50 | 52% | 26% | 84% | 80% | 4,000 × 128, 3e-4 | 9 min |
| ResNet-50 | 66% | 2% | 69% |  | 4,000 × 128, 3e-4 | 9 min |
| ViT-B/16 | 33% | 89% | 94% | 88% | 4,000 × 128, 5e-5 | 13 min |
| ViT-B/16 | 46% | 71% | 89% |  | 4,000 × 128, 5e-5 | 12 min |
| ViT-L/16 | 33% | 95% | 98% | 93% | 4,000 × 96, 3e-5 | 29 min |
| ViT-L/16 | 47% | 83% | 95% |  | 4,000 × 96, 3e-5 | 27 min |

Top-1 after distillation, against the original: ViT-L 75.1% and 72.6% (76.6%), ConvNeXt-B
72.5% and 64.5% (76.4%), ViT-B 70.9% and 67.0% (75.6%), ResNet-50 53.3% and 43.8% (63.5%).
Llama-3.2-1B, at a peak learning rate of 1e-5: at 13% deleted, WikiText-2 perplexity 13.8
before training and 12.3 after, against the original's 9.5, and ARC-Easy 60.6% against 63.6%.
At 33% deleted, perplexity 27.5 before and 17.9 after, and ARC-Easy 48.4%.

The learning rate matters for the LLM, and our first runs got it wrong. At 1e-4 (the vision runs
used 3e-5 to 3e-4), Llama-3.2-1B's distillation loss rose from 0.46 to 1.08 over the first
3,000 steps, and the 13%-deleted model ended *worse* than it started (69% against 84%). At 1e-5
the same run reaches 92%. We kept both 1e-4 runs in the table rather than drop them.

The "random units" column starts the same training from random units without the refit. It ends
3.9 points of top-1 behind on ViT-L, 4.2 on ViT-B, 5.5 on ConvNeXt-B and 2.3 on ResNet-50, and
9 to 13 points of quality behind on Llama-3.2-1B at 1e-5: a good starting point still pays after
training, though training closes much of the gap. These
budgets are small on purpose. Longer training would raise every row, and we have not measured
how far.

## Language models: where the junk is

The unit sweep above says LLMs use their MLP units. We then asked the same question at every
other granularity substill scores, on all fourteen LLMs, with no training: vocabulary rows,
attention heads, whole layers and single weights.

### Vocabulary, heads and layers

- **Vocabulary.** We counted tokens on 100,000 C4 documents not used anywhere else (45–52M
  tokens), dropped the embedding and output rows of every token that never occurred, and let
  the model predict only kept tokens.
- **Heads.** Each query head is scored by the output energy it writes through the attention
  output projection, the same number are removed from every key-value group, and the output
  projection is refitted. OLMo-2 and OLMoE are skipped, because their query norm spans all
  heads, and so is Phi-4-mini, whose fused query-key-value projection the study does not slice.
- **Layers.** Each layer is scored by one minus the cosine similarity of its input and output
  (ShortGPT's block influence), and the least influential are dropped.

| Model | Vocabulary trimmed: removed, quality | Quarter of heads: removed, quality | Least influential layers: removed, quality |
|---|---:|---:|---:|
| Llama-3.1-8B | 4.5%, 99.9% | 3.3%, 95% | 5.4%, 97% |
| Qwen3-8B | 7.2%, 100.1% | 3.7%, 94% | 4.7%, 91% |
| Mistral-7B | 0.3%, 99.9% | 3.7%, 98% | 6.0%, 95% |
| Qwen2.5-7B | 6.7%, 99.9% | 2.7%, 98% | 6.1%, 91% |
| OLMo-2-7B | 2.8%, 99.7% | skipped | 5.5%, 96% |
| SmolLM2-1.7B | 0.1%, 99.9% | 5.9%, 93% | 7.8%, 82% |
| Qwen2.5-1.5B | 7.1%, 99.9% | 2.9%, 66% | 6.1%, 91% |
| Llama-3.2-1B | 7.4%, 99.9% | 2.7%, 95% | 4.9%, 90% |
| Qwen2.5-0.5B | 13.0%, 100.3% | 2.2%, 97% | 6.0%, 85% |
| Gemma-2-9B | 3.9%, 99.9% | 6.7%, 85%\* | 6.4%, 94% |
| Phi-4-mini | 7.0%, 99.9% | skipped | 5.2%, 93% |
| Gemma-3-1B | 14.7%, 100.3% | 1.5%, 95% | 5.4%, 85% |
| OLMoE-1B-7B | 0.1%, 99.9% | skipped | 6.1%, 94% |
| Qwen1.5-MoE-A2.7B | 2.0%, 99.8% | 0.7%, 99.5% | 8.0%, 90% |

\*Half of the heads: Gemma-2-9B has two query heads per key-value group, so a quarter rounds
to none.

Vocabulary is free; heads and layers are not. Llama 3 and Qwen ship 128k- and 152k-token
vocabularies, and 35% and 47% of those tokens never occur in English web text; Mistral's 32k
and SmolLM2's 49k vocabularies have almost nothing to trim. About 0.55% of held-out tokens fall
outside the kept set (0.01% for Mistral); they count as unpredictable, and perplexity for a
trimmed model is measured over kept targets. The ranking still matters for heads:
with half of Llama-3.1-8B's heads gone, the energy ranking with refit keeps 83%, random heads
17.5%; Gemma-2-9B keeps 85% against 20%.

### Single weights

`substill.compression.weight_prune` measures the output energy each weight writes,
`W_ij² · E[x_j²]`. A large weight on an input that is nearly always zero writes nothing, and
magnitude pruning keeps it anyway. When it zeroes weights it moves their error onto the rest of
the row through the inverse Gram matrix (the Optimal Brain Surgeon correction, applied in
SparseGPT's column order), and it picks them with that correction in view, by
`W_ij² / [A⁻¹]_jj`, with `A = E[x xᵀ]`, which equals the energy when inputs are uncorrelated.
In detail, as in SparseGPT: `A` is damped by 1% of its mean diagonal, the inverse diagonal is
the sequential one from a Cholesky factor, and the correction is applied block by block; unlike
SparseGPT, every row loses the same number of weights in each 128-column block (the
[guide](guide.md#single-weights-any-linear-layer) has the details).
The "score alone" column below ranks by the energy with no correction. Every linear layer in
the decoder is pruned, layer by layer, each from the inputs that the already-pruned layers before it produce, on the same 128 × 2,048 C4
calibration tokens. Embeddings and the output head are left dense, so a sparsity of 50% removes
35–49% of the whole model. In the two mixture-of-experts models every expert is pruned too.

Quality kept (WikiText-2 perplexity in brackets; the original's is under the model name). The
"free" column is the largest share of all parameters removed with quality within 1%:

| Model | Free | 10% of weights | 30% | 50% | 50%, score alone | 50%, magnitude | 50%, random | 2:4 | 2:4, magnitude |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Llama-3.1-8B (6.19) | 17% | 100% (6.2) | 98% (6.7) | 86% (9.3) | 82% (9.6) | 58% (33.1) | 0% | 70% (16.1) | 40% (789) |
| Qwen3-8B (9.35) | 34% | 101% (9.3) | 101% (9.5) | 95% (11.0) | 93% (11.0) | 54% (46.7) | 1% | 81% (14.5) | 23% (277) |
| Mistral-7B (5.22) | 29% | 100% (5.2) | 100% (5.4) | 93% (6.6) | 89% (6.5) | 88% (6.9) | 1% | 78% (10.1) | 75% (13.5) |
| Qwen2.5-7B (6.63) | 8% | 100% (6.6) | 95% (6.9) | 95% (8.1) | 88% (8.3) | 30% (366) | 2% | 88% (10.9) | 22% (2,548) |
| OLMo-2-7B (6.01) | 17% | 100% (6.0) | 97% (6.5) | 90% (8.7) | 93% (7.9) | 82% (14.4) | 4% | 77% (11.9) | 68% (22.7) |
| SmolLM2-1.7B (7.99) | 28% | 101% (8.0) | 99% (8.6) | 84% (12.9) | 81% (13.9) | 57% (343) | 7% | 60% (29.1) | 31% (1,202) |
| Qwen2.5-1.5B (8.92) | 25% | 100% (8.9) | 99% (9.4) | 84% (12.8) | 82% (13.7) | 42% (84.7) | 3% | 62% (20.6) | 21% (3,463) |
| Llama-3.2-1B (9.51) | 15% | 101% (9.6) | 97% (10.5) | 77% (17.2) | 68% (22.4) | 32% (166) | 1% | 54% (32.1) | 18% (3,311) |
| Qwen2.5-0.5B (12.54) | 22% | 101% (12.6) | 105% (13.4) | 89% (19.3) | 85% (23.7) | 39% (382) | 7% | 65% (34.2) | 20% (5,317) |
| Gemma-2-9B (6.70) | 18% | 100% (6.7) | 99% (7.0) | 90% (8.5) | 91% (8.3) | 81% (13.2) | 4% | 79% (11.5) | 66% (25.9) |
| Phi-4-mini (9.21) | 25% | 101% (9.5) | 101% (10.4) | 87% (15.2) | 88% (18.0) | 64% (73.7) | 5% | 72% (25.4) | 27% (140,220) |
| Gemma-3-1B (10.47) | 14% | 100% (10.5) | 99% (11.1) | 79% (15.2) | 75% (16.1) | 35% (77.9) | 5% | 57% (26.5) | 29% (220) |
| OLMoE-1B-7B (7.78) | 9% | 100% (7.8) | 98% (8.2) | 91% (10.5) | 90% (10.6) | 87% (12.0) | 3% | 77% (16.2) | 72% (24.2) |
| Qwen1.5-MoE-A2.7B (7.19) | 9% | 100% (7.2) | 95% (7.5) | 85% (10.1) | 83% (10.7) | 49% (175) | 3% | 53% (28.3) | 31% (645) |

The signal is what finds the junk: at half the weights, substill's cut beats magnitude on
every one of the fourteen models, by 4 points on Mistral-7B and OLMoE up to 66 on Qwen2.5-7B,
and in the 2:4 pattern by 3 to 66 points. The refit adds 1 to 10 points on eleven of them; on
OLMo-2-7B, Gemma-2-9B and Phi-4-mini the score alone did as well or slightly better. Qwen2.5-7B's free cut is only 8% because it reads 97.6% at 17%,
though it keeps 95% at 43%: benchmark noise of about ±1.5 points decides that column.

### Retraining from each cut

Then we took a third of Llama-3.2-1B away seven ways and distilled each one identically:
6,000 steps of 4 × 1,024 C4 tokens, peak learning rate 1e-5, deleted weights held at zero.

| Where the cut is taken | Parameters removed | No training | Distilled | Perplexity after | Training time |
|---|---:|---:|---:|---:|---:|
| Single weights (substill) | 33% | 91% | **96%** | 11.31 | 71 min |
| Single weights, 2:4 | 39% | 55% | 79% | 16.28 | 71 min |
| Vocabulary + MLP units | 33% | 64% | 78% | 16.03* | 51 min |
| Vocabulary + heads + MLP units | 33% | 52% | 75% | 18.35* | 51 min |
| MLP units | 33% | 54% | 67% | 18.10 | 46 min |
| Heads + MLP units | 33% | 46% | 65% | 20.30 | 46 min |
| Whole layers | 34% | 20% | 54% | 30.50 | 44 min |

\*Over kept targets. The original's perplexity is 9.50.

Cutting where the analysis finds junk decides how much training wins back. Single weights
start at 91% and end at 95.9%, 28 points above the usual MLP-width cut at the same size and
budget. The zeroed weights stay zero through training (402,915,328 before and after). Each row
is one run. The MLP-units row and the 33% Llama-3.2-1B row of the distillation table above
(69%, perplexity 17.9) have the same model, cut size, training settings and evaluation, but
are separate runs from different drivers (`llm_recover.py` here, `recover.py` there). The
two-point gap between them is the difference between those two runs.

## Robot policies

### SmolVLA

SmolVLA (450M parameters) is the robot-arm policy from the [capacity audit](capacity_audit.md),
scored the same way: actions sampled with matched noise on 30 held-out pick-and-place episodes,
compared with the full policy's. Its own error against the human demonstrations is 2.04 (MSE) on
the test frames and 0.715 on the later frames; the table gives the added error as a share of
that. Every row also drops the language-model head and the last text MLP, which never affect an
action (54.7M parameters, exactly no change).

| MLP units kept | Parameters | Smaller by | Added error, test frames | Later frames | Without the refit, test frames |
|---:|---:|---:|---:|---:|---:|
| 90% | 371.6M | 17.4% | 0.26% | 0.22% | 4.6% |
| 80% | 347.8M | 22.7% | 0.50% | 0.69% | 9.1% |
| 70% | 324.0M | 28.0% | 0.76% | 1.04% | 13.9% |
| 60% | 300.2M | 33.3% | 0.95% | 1.85% | 15.2% |
| 50% | 276.3M | 38.6% | 1.55% | 3.22% | 20.0% |
| 30% | 228.7M | 49.2% | 3.60% | 5.41% | 59.5% |

Half of SmolVLA's parameters can go with no training at all, and its actions move by 3.6% of
its own error. The refit is what makes that possible: without it, the same deletion moves them
by 59%.

### OpenVLA

OpenVLA-7B is a Llama-2-7B language model reading two vision encoders, DINOv2 and SigLIP, and it
emits seven discrete action tokens per frame. We deleted MLP units from all three and compared
the deleted policy's greedy action tokens with the full policy's on 192 held-out Bridge frames.
To put the action differences in scale: the full policy's own actions differ from the recorded
ones by 0.163 (mean absolute difference in its normalized units, arm joints only).

| MLP units kept | Smaller by | Action tokens unchanged | Difference from the full policy | From the recorded actions |
|---:|---:|---:|---:|---:|
| 100% (original) | | 100% | 0 | 0.163 |
| 90% | 6.3% | 36% | 0.158 | 0.177 |
| 70% | 19.0% | 20% | 0.203 | 0.214 |
| 50% | 31.8% | 15% | 0.235 | 0.228 |
| 30% | 44.6% | 14% | 0.252 | 0.240 |
| 50%, random units, no refit | 31.8% | 0.3% | 0.443 | 0.436 |

OpenVLA is not junk-heavy in this sense. Deleting 6% of it changes most of its action tokens,
and moves its actions about as far from the full policy's as the full policy is from the human
demonstrations. The gentlest cut we measured (the `global` allocation at 90%, 3.8% of the
model) leaves the policy as close to the recorded actions as before, 0.161 against 0.163, while
44% of its action tokens differ from the original's. Whether
that matters for task success needs a robot or a simulator. The deleted units are still chosen,
not arbitrary: random units at a third of the model put its actions 0.44 from the recorded ones.

One piece of OpenVLA never runs: SigLIP's attention-pooling head, whose MLP alone holds 9.9M
parameters. OpenVLA reads SigLIP's patch features and never calls the head, so it can be
deleted with no effect at all.

## What this does not show

- One seed each. Every number is a single run. ARC-Easy and HellaSwag use 1,000 items each,
  so an LLM accuracy moves by about ±1.5 points on noise alone; the "within 1%" column for LLMs
  should be read with that in mind (Qwen2.5-0.5B's 6% is a 0.1-point loss).
- Phi-4-mini is published only as an instruction-tuned model, and that is the one we measured.
- Gemma needs a start-of-sequence token. Calibration and perplexity windows are cut from long
  text, so we put one at the start of every Gemma window (Gemma-3-1B's perplexity is 30 without
  it and 14 with it). The other models are measured exactly as before.
- ImageNetV2, not ImageNet. Top-1 is on ImageNetV2's matched-frequency set, which is harder:
  the ResNet-50 that scores 76.1% on the ImageNet validation set scores 63.5% here. We compare
  each model only with itself.
- MLPs only, outside the LLM section. For the vision models and the unit sweep, attention,
  embeddings and norms were not touched. The LLM section covers heads, layers, vocabulary and
  every linear layer of the decoder.
- Zeroed weights are not yet faster. A weight-pruned model keeps its dense shape: it saves
  memory and time only with sparse storage or kernels, and the 2:4 pattern is the one GPUs
  accelerate. It also trains slower than a narrowed one (71 minutes against 46 for
  Llama-3.2-1B).
- No speed measurements here. Deleted MLP units make the model smaller and every MLP
  proportionally cheaper, but we did not time these models. SmolVLA's latency is in the
  capacity audit.
- Robot policies offline. SmolVLA and OpenVLA are scored against their own actions on
  recorded frames, not on task success with a robot or simulator.
- Small training budgets. The distillation runs are minutes long. They show what a short run
  recovers, not the best a deleted model can reach.

## Reproduce

```bash
bash scripts/junk/submit.sh llama31-8b g6e.4xlarge llm NousResearch/Meta-Llama-3.1-8B
bash scripts/junk/submit.sh vitl g6e.4xlarge vision vit_large_patch16_224.augreg_in21k_ft_in1k
bash scripts/junk/submit.sh rn50 g6e.4xlarge vision tv_resnet50:ResNet50_Weights.IMAGENET1K_V1
bash scripts/junk/submit.sh openvla g6e.4xlarge openvla
bash scripts/junk/submit.sh vitl-rec g6e.4xlarge recover vision \
  vit_large_patch16_224.augreg_in21k_ft_in1k --keep 0.5 0.3 --lr 3e-5 --batch 96
bash scripts/junk/submit.sh llama32-1b-rec g6e.4xlarge recover llm unsloth/Llama-3.2-1B \
  --keep 0.5 --steps 6000   # LLMs default to --lr 1e-5
bash scripts/junk/submit.sh llama8b-dead g6e.4xlarge dead NousResearch/Meta-Llama-3.1-8B
bash scripts/junk/submit.sh llama8b-w g6e.8xlarge weights NousResearch/Meta-Llama-3.1-8B
bash scripts/junk/submit.sh olmoe-weights g6e.8xlarge weights allenai/OLMoE-1B-7B-0924
bash scripts/junk/submit.sh llama32-1b-rec-sparse g6e.8xlarge dead-recover unsloth/Llama-3.2-1B \
  --arms sparse   # also: mlp layers heads_mlp vocab_mlp vocab_heads_mlp sparse24
# SmolVLA uses the capacity-lab kit (see the capacity audit's Reproduce section)
KIT=/path/to/Substill-Capacity-Lab bash scripts/capacity/submit.sh vla-sweep g6.2xlarge \
  load=base vlaenv vla-sweep emit
python scripts/junk/fetch.py <job id> <tag> docs/results/junk/<tag>.json
python scripts/junk/summarize.py
```

`scripts/junk/sweep.py` is the deletion sweep, `recover.py` the distillation runs and
`openvla.py` the OpenVLA driver. `llm_dead.py` measures vocabulary, heads and layers,
`llm_weights.py` single weights, and `llm_recover.py` the seven Llama-3.2-1B cuts. Llama-3.1-8B comes from the `NousResearch` mirror and
Llama-3.2-1B from the `unsloth` mirror, because Meta's own repositories need an access token.
