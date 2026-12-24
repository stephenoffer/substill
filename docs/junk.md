# How much of a popular model is junk?

We took fifteen popular open models (LLMs from 0.5B to 8B parameters, ImageNet classifiers, and
two robot policies) and asked one question: how much of each model can you delete before it
notices? Every run was an Anyscale job, and every number on this page comes from a JSON file in
[`docs/results/junk/`](https://github.com/stephenoffer/substill/tree/main/docs/results/junk).

## What we found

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
  MLP output energy, against ViT-B's 15%. Delete 47% of each and distill: ViT-L keeps 95% of its
  accuracy, ViT-B 89%.
- **LLMs are the exception, and we say so.** Across the language models we tested, from 0.5B to
  8B parameters, the weakest half of MLP units write 21–28% of the output energy. Deleting just a
  tenth of Llama-3.1-8B's MLP units (7% of the model) costs 4 points of ARC-Easy with no
  retraining. Training wins much of it back at small cuts: Llama-3.2-1B with 13% deleted
  returns to 92% after 35 minutes. At a third deleted, the same budget gets it to 69%.
  Shrinking a modern LLM far takes a real training budget, which is what
  [LRD](learned_restriction.md) is for. OpenVLA, a robot policy built on Llama-2-7B, behaves
  the same way: deleting 6% of it changes most of its action tokens.

## How we measured it

Each model's MLPs hold most of its parameters: 59–78% in the LLMs, 66% in the ViTs, 95% in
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
:alt: Quality kept with half of every MLP deleted and no retraining: ViT-L 95%, ViT-B 89%, ConvNeXt-B 83%, OLMo-2-7B 67%, the other LLMs 47-56%, ResNet-50 26%
```

```{image} assets/junk_oneshot-dark.png
:class: only-dark
:alt: Quality kept with half of every MLP deleted and no retraining: ViT-L 95%, ViT-B 89%, ConvNeXt-B 83%, OLMo-2-7B 67%, the other LLMs 47-56%, ResNet-50 26%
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
| ViT-L/16 | 304M | 13% | 33%, 95% | 10% |
| ViT-B/16 | 87M | 7% | 33%, 89% | 15% |
| ConvNeXt-B | 89M | 12% | 47%, 83% | 22% |
| ResNet-50 | 26M | 0% | 52%, 26% | 25% |
| OpenVLA-7B | 7,541M | 0% | 32%, 15% | 18% |
| SmolVLA | 450M | 23% | | |

The last column is a property of the model alone, measured before anything is deleted: the share
of an MLP's output energy written by its weaker half of units, averaged over layers. A low value
means a few units do most of the writing and the rest are close to idle. It picks out the two
ViTs, which take deletion best, but it does not rank the rest: Qwen2.5-7B and ConvNeXt-B both
score 22% and fare very differently.

Compared at a matched share of parameters deleted, the `global` allocation, which lets
redundant layers give up more, lost to `uniform` on most models: by 2–12 points of quality on
the ViTs, and by 2–48 points on Llama, Mistral, SmolLM2 and the small Qwens. It won in a few
places: ConvNeXt-B past half deleted (+15 points at 62%), Qwen3-8B at 13–20% (+7 to +8), and
OpenVLA at 9% (+5). Elsewhere it was within a few points either way. Energy share is not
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
| ViT-L/16 | 95% | 72% | 46% |
| ViT-B/16 | 89% | 41% | 9% |
| ConvNeXt-B | 83% | 4% | 0% |
| ResNet-50 | 26% | 0% | 0% |
| OpenVLA-7B | 15% | 10% | 0% |

In the vision models, both halves of the method matter: energy ranking picks the right units,
and the refit lets the kept units cover for the deleted ones. In the LLMs, the refit moves
accuracy by up to six points, in either direction. It does lower perplexity (Llama-3.1-8B at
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
drawn from 104,584 unlabeled ImageNet-train images (about 100 per class), four to five passes;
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
9 to 12 points of quality behind on Llama-3.2-1B at 1e-5: a good starting point still pays after
training, though training closes much of the gap. These
budgets are small on purpose. Longer training would raise every row, and we have not measured
how far.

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
- ImageNetV2, not ImageNet. Top-1 is on ImageNetV2's matched-frequency set, which is harder:
  the ResNet-50 that scores 76.1% on the ImageNet validation set scores 63.5% here. We compare
  each model only with itself.
- MLPs only. Attention, embeddings and norms were not touched. They hold 22–41% of the LLMs'
  parameters and about a third of the ViTs'; any junk there is not counted.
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
# SmolVLA uses the capacity-lab kit (see the capacity audit's Reproduce section)
KIT=/path/to/Substill-Capacity-Lab bash scripts/capacity/submit.sh vla-sweep g6.2xlarge \
  load=base vlaenv vla-sweep emit
python scripts/junk/fetch.py <job id> <tag> docs/results/junk/<tag>.json
python scripts/junk/summarize.py
```

`scripts/junk/sweep.py` is the deletion sweep, `recover.py` the distillation runs and
`openvla.py` the OpenVLA driver. Llama-3.1-8B comes from the `NousResearch` mirror and
Llama-3.2-1B from the `unsloth` mirror, because Meta's own repositories need an access token.
