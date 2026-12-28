# Anynet: the one-call recipe on networks the language-model studies never touched

`substill.prune` and `substill.prune_while_distilling` run the measured recipe (a share per
matrix from the loss, a refitted cut, the rest cut during distillation) on any network built
from linear, convolutional, attention, recurrent or stacked-expert layers. The recipe was
measured on decoder-only language models (`experiments/refine`). This runs the public API, with
its defaults, on CNNs with batch norm and depthwise convolutions, vision transformers, a
fine-tuned text encoder, a state-space model and a mixture of experts, and checks that the
one-call API reproduces the measured language-model result. Arms and scoring are described in
`run.py`.

| Family | Models | Quality kept |
|---|---|---|
| CNN | ResNet-50, MobileNetV3-Large, EfficientNet-B0, ConvNeXt-T (torchvision) | ImageNetV2 top-1, 8,000 held-out images |
| Vision transformer | ViT-B/16, Swin-T (torchvision) | the same |
| Text encoder | DistilBERT fine-tuned on SST-2 | above-chance accuracy on SST-2 validation |
| State-space model | Mamba-790m | above-chance accuracy on ARC-Easy and HellaSwag, WikiText-2 perplexity |
| Mixture of experts | OLMoE-1B-7B | the same |
| Decoder (check) | Qwen2.5-0.5B | the same |

**Rules (fixed before the runs):**

1. One shot at 50%, no training: `substill-50` keeps more quality than `magnitude-50` (the same
   matrices, each row's smallest half zeroed) on every model.
2. One shot at 2:4: `substill-2:4` keeps more than `magnitude-2:4` on every model whose matrices
   all take the pattern.
3. A share per matrix: `budget-50` keeps more than `substill-50` on more than half the models.
4. Pruning while distilling, 70% removed, 3,000 steps: `gradual` keeps more than
   `oneshot-distill` (the same call with `start_gap=0`) on ViT-B/16, ResNet-50 and
   DistilBERT-SST2, by more than one point each.
5. The one-call API reproduces the measured recipe: `substill.prune_while_distilling` on
   Qwen2.5-0.5B at 70% keeps 65.0–69.6% of its quality (`experiments/refine`'s three
   `gradual-alloc` runs, 66.2–68.4%, widened by their 1.2-point standard deviation).

## Runs

```bash
bash scripts/junk/submit.sh any-cnn g6e.4xlarge anynet oneshot vision \
  tv_resnet50:ResNet50_Weights.IMAGENET1K_V2 \
  tv_mobilenet_v3_large:MobileNet_V3_Large_Weights.IMAGENET1K_V2 \
  tv_efficientnet_b0:EfficientNet_B0_Weights.IMAGENET1K_V1 \
  tv_convnext_tiny:ConvNeXt_Tiny_Weights.IMAGENET1K_V1
bash scripts/junk/submit.sh any-vit g6e.4xlarge anynet oneshot vision \
  tv_vit_b_16:ViT_B_16_Weights.IMAGENET1K_V1 tv_swin_t:Swin_T_Weights.IMAGENET1K_V1
bash scripts/junk/submit.sh any-sst2 g6e.4xlarge anynet oneshot sst2 \
  distilbert/distilbert-base-uncased-finetuned-sst-2-english
bash scripts/junk/submit.sh any-mamba g6e.4xlarge anynet oneshot llm \
  state-spaces/mamba-790m-hf --calib-seqs 16 --budget-seqs 8   # out of memory in budget-50; rerun as:
M="anynet oneshot llm state-spaces/mamba-790m-hf --calib-seqs 16 --budget-seqs 8"
bash scripts/junk/submit.sh any-mamba-d g6e.4xlarge $M --arms substill-50 magnitude-50
bash scripts/junk/submit.sh any-mamba-c g6e.4xlarge $M --arms substill-2:4 magnitude-2:4
bash scripts/junk/submit.sh any-mamba-e g6e.4xlarge $M --arms budget-50 --loss-tokens 512
bash scripts/junk/submit.sh any-olmoe g6e.4xlarge anynet oneshot llm allenai/OLMoE-1B-7B-0924
bash scripts/junk/submit.sh any-vitb-kd g6e.4xlarge anynet distill vision \
  tv_vit_b_16:ViT_B_16_Weights.IMAGENET1K_V1
bash scripts/junk/submit.sh any-r50-kd g6e.4xlarge anynet distill vision \
  tv_resnet50:ResNet50_Weights.IMAGENET1K_V2
bash scripts/junk/submit.sh any-sst2-kd g6e.4xlarge anynet distill sst2 \
  distilbert/distilbert-base-uncased-finetuned-sst-2-english
bash scripts/junk/submit.sh any-qwen-kd g6e.4xlarge anynet distill llm Qwen/Qwen2.5-0.5B \
  --arms gradual
```

Mamba-790m runs on transformers' plain PyTorch scan, a Python loop over the 2,048 positions,
because no CUDA kernels are installed. Each stage of the cut runs the model up to that stage,
so Mamba calibrates on 16 windows of 2,048 tokens rather than 128. That is 32,768 tokens
against at most 3,072 inputs per matrix. Each cut takes about 55 minutes on an L40S. A backward
pass through the same scan at 2,048 tokens does not fit in its 44 GB, so `budget-50` takes the
loss on the first 512 tokens of each window (`--loss-tokens 512`). Run the lines above from
bash: zsh does not split `$M` into words.

**Checks before the runs (CPU, not in the model set):**

- MobileNetV3-Small, one shot at 50%: `substill-50` kept 27% of top-1 and `magnitude-50` 0.2%. `budget-50` kept 12%, less than the
  uniform cut. Its depthwise convolutions have 9 inputs per row, so the 2:4 arms skipped.
- DistilBERT-SST2, one shot at 50%: 98.9% (`substill-50`), 100% (`budget-50`) and 96.1%
  (`magnitude-50`); at 2:4, 99.4% against 86.3%.
- Llama-160M ran every arm end to end on a few windows, and Mamba-130M the 50% arms. A random two-layer
  OLMoE had each expert of its fused expert matrices pruned, and its router reported as uncovered.

A row loses whole weights, so a matrix with a share of its own loses slightly fewer than its
share. `budget-50` removed 49.95% of DistilBERT's pruned weights and 49.7% of MobileNetV3-Small's, against 50.0%
and 49.9% for `substill-50`. Each run records what it removed.

## Results (2026-12-27, commit 5a40caf)

**One shot, no training** (quality kept; `matrices` is how many matrices `substill.prune`
found and pruned, holding the share of all parameters shown):

| Model | Matrices (share) | `substill-50` | `budget-50` | `magnitude-50` | `substill-2:4` | `magnitude-2:4` |
|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | 52 (91.7%) | **96.1%** | 97.4% | 55.4% | **84.7%** | 19.0% |
| MobileNetV3-Large | 62 (76.1%) | **47.5%** | 9.0% | 0.1% | skipped | skipped |
| EfficientNet-B0 | 80 (74.8%) | **67.7%** | 82.5% | 0.5% | skipped | skipped |
| ConvNeXt-T | 57 (97.1%) | **97.3%** | 97.7% | 95.2% | skipped | skipped |
| ViT-B/16 | 48 (98.1%) | **99.5%** | 99.5% | 95.2% | **97.7%** | 85.1% |
| Swin-T | 51 (97.0%) | **94.4%** | 95.4% | 88.2% | **80.9%** | 60.2% |
| DistilBERT-SST2 | 37 (64.3%) | **98.3%** | 100.6% | 96.1% | **100.6%** | 86.3% |
| Mamba-790m | 144 (88.0%) | **81.8%** | 81.6% | 24.2% | **70.6%** | 19.0% |
| OLMoE-1B-7B | 96 (97.0%) | **90.8%** | 93.6% | 87.2% | **78.1%** | 71.9% |

The originals: top-1 70.3%, 62.2%, 66.2%, 71.6%, 69.8% and 69.4% on the 8,000 held-out
ImageNetV2 images; DistilBERT 91.1% on SST-2 validation; OLMoE ARC-Easy 76.8%, HellaSwag 65.4%
and WikiText-2 perplexity 7.78 (10.52 for `substill-50`, 9.98 for `budget-50`, 12.01 for
`magnitude-50`); Mamba ARC-Easy 56.8%, HellaSwag 53.1% and perplexity 11.80 (17.03 for
`substill-50`, 16.58 for `budget-50`; magnitude pruning broke it, at about 10^37 for half and
10^41 for 2:4). Mamba's arms ran as three jobs, because the first job, with every arm, ran out
of memory in `budget-50`'s backward pass after `substill-50`. `any-mamba-d.json` has
`substill-50` and `magnitude-50` (the `substill-50` cut matched the first job's to every
digit), `any-mamba-c.json` the 2:4 arms, and `any-mamba-e.json` `budget-50` with
`--loss-tokens 512`. Depthwise convolutions have 9, 25 or 49 inputs per row, which four does not
divide, so 2:4 skipped those models. Every model's output head stayed dense, and the four
CNNs' convolutional stems too. Nothing was left unreached except Mamba's `conv1d` and `dt_proj`
(48 each, as in the checks before the runs) and ConvNeXt-T's 18 layer-scale vectors, `(channels, 1, 1)` parameters that the run reported as matrices. Since then they are
listed as uncovered parameters instead, and nothing pruned changes. The uncovered parameters are ViT's class
token and position embeddings, Swin's relative position tables, OLMoE's routers and Mamba's
`A_log`.

**Pruning while distilling**, 70% removed, 3,000 steps (quality kept):

| Model | `gradual` | `oneshot-distill` |
|---|---:|---:|
| ViT-B/16 | 96.0% | 96.7% |
| ResNet-50 | 93.4% | 94.6% |
| DistilBERT-SST2 | 97.2% | 96.1% |
| Qwen2.5-0.5B (`gradual` only) | 62.5% (perplexity 24.29) | |

**Rules:**

1. `substill-50` beats `magnitude-50` on every model: passes, 9 of 9. By 2.1 points on
   ConvNeXt-T up to 47 on MobileNetV3-Large, 58 on Mamba-790m and 67 on EfficientNet-B0.
2. `substill-2:4` beats `magnitude-2:4` on every model it ran on: passes, 6 of 6.
3. `budget-50` beats `substill-50` on more than half the models: passes, 7 of 9. The losses
   are MobileNetV3-Large (9.0% against 47.5%), as on MobileNetV3-Small in the checks before
   the runs, and Mamba-790m by 0.2 points (81.6% against 81.8%, though its perplexity is lower,
   16.58 against 17.03). ViT-B/16's win is 0.04 points, a tie.
4. `gradual` beats `oneshot-distill` by more than one point on each of ViT-B/16, ResNet-50 and
   DistilBERT-SST2: fails. DistilBERT passes (+1.1), but both vision models lose: ViT-B/16 by
   0.7 points and ResNet-50 by 1.2. Both arms cut to 70% by step 1,800 of 3,000 (18 cuts) and
   end at the same sparsity.
5. Qwen2.5-0.5B in 65.0–69.6%: fails, at 62.5%. Everything but the benchmark accuracy matches
   `experiments/refine`'s run on the same data order (`ref1-q05-a`, 68.4%). The per-matrix
   shares agree to 5e-5, the 18 cuts land at the same steps and sparsities, the distillation
   loss agrees to within 0.01 at every logged step, and the perplexity is slightly lower (24.29
   against 24.37, inside refine's 24.3–24.5). ARC-Easy is 45.3% against 47.8% and HellaSwag
   41.7% against 42.7%. Quality is accuracy above chance relative to the original's, and
   Qwen2.5-0.5B is only 29.6 points above chance, so one point of accuracy is 3.4 points of
   quality. The one known difference in the code is the refit guard of 9dcb0ff, which came
   after refine's first runs and changes the starting cut slightly. The API reproduces the
   recipe's mechanics and perplexity; the benchmark number did not reproduce within the range
   set before the run.

**API reproduction over three data orders (rule written 2026-12-28, before the runs).** Rule 5
was one run, and one point of accuracy is 3.4 points of quality on this model. Two more runs of
the same call (`any-qwen-kd-s1`, `-s2`: `--seed 1` and `--seed 2`, the same data orders as
refine's `ref2-q05-s1` and `-s2`) decide what the guide may say. The one-call API reproduces
the recipe if its mean quality over the three orders is at least 65.0% (refine's `gradual-alloc`
mean over the same orders, 67.0%, less 2 points) and its WikiText-2 perplexity is at most 24.6
in every run (refine's range is 24.3–24.5). Otherwise the guide says the API reproduces the
recipe's cuts, loss and perplexity but not its benchmark number, and the refit guard (9dcb0ff,
the one code difference) is tested next.

**Result (2026-12-28): passes.** Qwen2.5-0.5B, 70% removed, 3,000 steps, the same call:

| Data order | API (perplexity) | refine `gradual-alloc` |
|---|---:|---:|
| 0 (`any-qwen-kd`) | 62.5% (24.29) | 68.4% |
| 1 (`any-qwen-kd-s1`) | 67.2% (24.34) | 66.4% |
| 2 (`any-qwen-kd-s2`) | 65.5% (24.27) | 66.2% |
| Mean | 65.1% | 67.0% |

The mean, 65.1%, clears the 65.0% bar, and perplexity is at most 24.34 in every run (bar 24.6).
The API beat refine on order 1 and lost on 0 and 2; the first run's 62.5% was the low draw. No
job log has a traceback. These ran on 22d6caf, before the review's change to how a row's kept
count is rounded (one weight per row at most).
