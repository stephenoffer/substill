# Changelog

## 0.5.0 (unreleased)

### Added

- `substill.compression.allocation`: a pruning budget per layer from the loss. `OutputSensitivity`
  records the loss gradient at every layer output, `loss_saliency` estimates what zeroing each
  weight costs, and `layer_sparsities` sets one threshold for the whole model, each layer within
  0.1 of the target.
- `substill.compression.gradual.GradualPruner`: prune during training on a cubic schedule, by the
  signal each weight carries on the training batches; cut weights stay at zero, optimizer state
  included. With per-layer budgets, at 70% removed after 3,000 distillation steps, Qwen2.5-0.5B
  keeps 67.0% of its quality and Llama-3.2-1B 60.9% on average, against 58.6% and 56.2% for prune
  once, then distill ([guide](docs/guide.md#removing-more-a-budget-per-layer-cut-during-training)).
- `LRDConfig.v_every`: update `V` every few steps and cache the student weights in between, so
  most steps skip rebuilding them. `V` still gets every step's exact gradient.
- A comparison page, [docs/comparison.md](docs/comparison.md).
- `narrow_mlp` narrows fused `gate_up_proj` MLPs (Phi-3 and Phi-4).
- The junk survey covers 23 models: Gemma-2-9B, Gemma-3-1B, Phi-4-mini, the mixture-of-experts
  OLMoE-1B-7B and Qwen1.5-MoE-A2.7B, Swin-B, DeiT-B and CLIP ViT-B/16 join the original 15.
  Single-weight pruning reaches every expert. Gemma windows start with BOS, as Gemma expects.
- MLP narrowing for transformers with gated or `fc1`/`fc2` MLPs: `GramRecorder`, `energy_units`,
  `refit_writer`, `narrow_mlp`.
- `substill.experimental`, for tools that may change in any release: shared-query attention routes
  and a prefix copy route
  ([docs/capacity.md](docs/capacity.md)).
- `freeze_zero_embedding_rows`, applied automatically in training. Llama-160M's BOS row is all
  zero, and training on it could send a 1e34 gradient through RMSNorm.
- The result types `RestrictedGeometry`, `BranchHiddenCapture` and `QuantizationReport` can be imported from `substill`.
- A `vision` extra for torchvision, and a `py.typed` marker.
- Learned Restriction Distillation (LRD) honours `attention_mask` in calibration and training.

### Changed

- `kd="distillm_skl"` and `kd="distillm_srkl"` give DistiLLM's skew KL and skew reverse KL.
  `kd="skew_kl"` stays `KL(p_s || 0.1 p_t + 0.9 p_s)`, which is neither and is bounded by 0.105
  nats per token; the docs had called it DistiLLM's.
- `quantize_student(scheme="awq")` no longer protects channels, and warns. It ranked a profile's
  *output* channels and kept those indices as *input* columns; AWQ needs input-channel
  statistics, which a profile does not record.
- `build_narrow_gpt2` keeps the teacher's head width when `k` is a multiple of it, so absorbed
  heads are whole teacher heads; otherwise it warns. The `whiten` residual basis is gone: it
  returned exactly the `pca` subspace.
- `channel_variance_scores` (ResNet) scores channels after BatchNorm and ReLU, where the next
  conv reads them.
- LRD updates `V` every 4 steps by default (`v_every=4`), and the default `V` step is
  `0.002 * sqrt(v_every)` (0.004). Runs take 14–23% less time. At equal GPU time perplexity is
  better on all four teachers measured (160M to 1.3B, by up to 7%), and LRD now beats
  prune-then-distill at equal GPU time. At equal steps it is within 1% either way. Set
  `v_every=1` to reproduce earlier results. See [docs/benchmarks.md](docs/benchmarks.md).
- LRD's optimizer for the free residual `D` is fused AdamW on CUDA: the same update, about
  14 ms less GPU time per step at Llama-160M on an L4.
- LRD's default learning rate is 3e-4 (was 1e-3), for about 10% lower perplexity.
- A student has its teacher's class and keeps every setting that isn't a size. A Mistral teacher
  gives a `MistralForCausalLM`; it used to give a `LlamaForCausalLM`.
- `device=None` is the default everywhere and means "where the model already is". A model
  dispatched with `device_map` is never moved.
- LRD needs less GPU memory with a bf16 teacher, so students above 1B parameters fit on one GPU.
- LRD raises `NotImplementedError` for teachers it can't restrict correctly: Gemma, Qwen3-style
  q/k norms, and a `head_dim` that doesn't tile `hidden_size`.
- Progress goes to the `substill` logger at `INFO` level instead of being printed, so it is hidden
  until you configure `logging`. The README quickstart shows how.
- Unknown option names and out-of-range values raise `ValueError` up front. Several used to be
  ignored: `basis_pool`, `loss_objective`, `mode`, `search`, `token_weighting`, `depth_policy`,
  `scheme`, `bits` and a zero `temperature`.
- `build_student(depth_policy="contiguous_middle")` raises `NotImplementedError` unless
  `absorbed_init=False`. It used to keep the teacher's first layers, as `"contiguous_tail"` does.
- Requires PyTorch 2.2+ and, for LLMs, transformers 4.46+. The lower versions declared before
  did not work.

### Removed

- `distill()` options that never affected training as intended: `cache_teacher_features`,
  `progressive_stages`, `instability_downweight`, `contrastive_weight`, `contrastive_margin`,
  `reabsorb_template`. Delete them from your calls.
- `substill.arch`. To profile an architecture that isn't detected, pass
  `profile(branches=[...])` or call `register_detector`.
- The `omegaconf` and `tqdm` dependencies. A plain install needs only PyTorch.

### Fixed

- `StiefelAdam` divided its momentum by the fourth root of the second moment instead of the
  square root, so its step grew with the square root of the gradient's scale.
- `SVDAnalyzer(noise_model="mp")` estimated the noise level from the lower half's median over the
  bulk's midpoint, which placed the Gavish-Donoho threshold inside the noise bulk; it now uses
  the median eigenvalue over the Marchenko-Pastur median.
- `RRNorm.calibrate_scale` set `c = rms_t / rms_s`, the inverse of the gain the absorbed weights
  need.
- Behavioral rank averaged per-batch KL means, so small batches weighed as much as large ones;
  it now pools `sum w KL / sum w` over every calibration token.
- Functional scores of sliced branches (GPT-2's fused `c_attn`) were always zero: the gradient
  hook sat on a slice nothing read. Scores no longer shrink with the batch's token count.
- `cka_distance` overflowed float32 for large activations; `FactoredLinear.from_teacher` crashed
  on a biased teacher with fewer output directions; `GatedFactoredLinear.cost` charged
  `d_in + d_out` per column instead of the `k_out` weights a column holds; the semi-orthogonal
  projector fell back to an unconstrained one when it was tall; refreshing a folded branch
  dropped the fold's rotation; `gqa_config_from_model` ignored `config.head_dim`.
- LRD students of Llama-3.x teachers lost the teacher's RoPE scaling.
- LRD failed on PyTorch older than 2.6 (`functional_call() missing 1 required positional
  argument`).
- LRD, `profile()` and `distill()` crashed on the `BatchEncoding` batches that Hugging Face
  tokenizers and collators return.
- LRD given a generator skipped its calibration batches in training, and failed if it held no more
  than that.
- `narrow_mlp` checks `writer_weight` first, so a wrong shape no longer leaves the MLP half
  narrowed.
- The `substill.vision` scoring helpers left the model in eval mode.
- Padding was counted in labels and perplexity, and tuple batches trained with no task loss.
- `distill()` never put the student in train mode.
- `quantize_student` failed on bf16 and fp16 models with biased linear layers.

### Security

- `TeacherProfile` files no longer use pickle, so loading one can't run code. Files saved by
  older versions raise a `ValueError`; run `profile()` again to replace them.

## 0.4.0

- Renamed the package from `fasd` to `substill`. `import fasd` still works, with a
  `DeprecationWarning`.
- Added Learned Restriction Distillation and the documentation site.
