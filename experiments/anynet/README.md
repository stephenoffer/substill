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
  state-spaces/mamba-790m-hf --calib-seqs 16 --budget-seqs 8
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
against at most 3,072 inputs per matrix.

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

## Results

Pending.
