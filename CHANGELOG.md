# Changelog

## 0.5.0 (unreleased)

### Added

- `shrink_mlps(refit="paired")` and `refit_paired_writer`: keep the energy units but refit each
  block's down-projection in turn on the narrowed network's own activations, toward mostly the
  original MLP's write there plus part of the drift the block receives. On Qwen2.5-0.5B,
  Llama-3.2-1B, Qwen2.5-1.5B and SmolLM2-1.7B at 75% and 50% of every MLP, with no training,
  WikiText-2 perplexity was lower than the energy refit's in 7 of 8 cases, 3.5% on geometric
  mean (`experiments/paired`). For decoders that add the MLP's write unscaled (Llama, Qwen2).
  From an outside review. After the same distillation the two starts end level, so the gain is
  in the start and the default stays the energy refit.
- `ShrunkMLPs.skipped` and `ShrunkMLPs.refit`.
- `substill.prune` and `substill.prune_while_distilling`: the per-layer budget, refitted cut and
  gradual pruning in one call each, for any network built from `nn.Linear`, Hugging Face's
  `Conv1D`, `nn.Conv1d/2d/3d` (grouped and depthwise included), `nn.ConvTranspose1d/2d/3d`,
  `nn.MultiheadAttention`, `nn.RNN/LSTM/GRU` and their cells, or stacked expert weights. The
  output head and a convolutional input stem stay dense by default. The report lists the
  matrices the calibration data never reached and the weights no supported layer holds. Tested
  on small MLP, CNN, LSTM, transformer-encoder, ViT, GPT-2, Llama, Mamba, Whisper and Mixtral
  models. On GPU, one shot at 50% with no training, it keeps more quality than magnitude
  pruning of the same matrices on each of nine networks, for example ResNet-50 at 96.1% of
  its top-1 against 55.4% ([experiments/anynet](experiments/anynet/README.md)).
- `substill.compression.matrices`: each layer's weight as `(blocks, out, in)` matrices, and
  `watch` to see what each one multiplies. `register` adds a custom module whose weights go
  through `F.linear`, and `uncovered` lists the parameters nothing covers.
- `GradualPruner` and `OutputSensitivity` take any of those layers, not just `nn.Linear`.
- `substill.compression.allocation`: a pruning budget per layer from the loss. `OutputSensitivity`
  records the loss gradient at every layer output, `loss_saliency` estimates what zeroing each
  weight costs, and `layer_sparsities` sets one threshold for the whole model, each layer within
  0.1 of the target.
- `substill.compression.gradual.GradualPruner`: prune during training on a cubic schedule, by the
  signal each weight carries on the training batches; cut weights stay at zero, optimizer state
  included. With per-layer budgets, at 70% removed after 3,000 distillation steps, Qwen2.5-0.5B
  keeps 67.0% of its quality and Llama-3.2-1B 60.8% on average, against 58.6% and 56.2% for prune
  once, then distill. On Gemma-3-1B, over three orders of the training data, the budget keeps
  62.4% against 59.2% for equal cuts on average ([guide](docs/guide.md#removing-more-a-budget-per-layer-cut-during-training)).
- `LRDConfig.v_every`: update `V` every few steps and cache the student weights in between, so
  most steps skip rebuilding them. `V` still gets every step's exact gradient.
- A comparison page, [docs/comparison.md](docs/comparison.md).
- `narrow_mlp` narrows fused `gate_up_proj` MLPs (Phi-3 and Phi-4).
- The junk survey covers 23 models: Gemma-2-9B, Gemma-3-1B, Phi-4-mini, the mixture-of-experts
  OLMoE-1B-7B and Qwen1.5-MoE-A2.7B, Swin-B, DeiT-B and CLIP ViT-B/16 join the original 15.
  Single-weight pruning reaches every expert. Gemma windows start with BOS, as Gemma expects.
- `shrink_mlps` and `ShrunkMLPs`: record, choose, refit and narrow every MLP of a model in one
  call, leaving padded positions out of the Grams. How it chooses units depends on the model's
  kind, and an explicit `select` or `kind` wins: the error after the refit for vision models
  and robot policies, output energy for language models and anything else.
- `model_kind`: whether a model is a generative language model, a vision model or a robot
  policy (None otherwise), so a function can use the settings measured on that kind.
- `exchange_units` and `NeuronSelection`: choose an MLP's units by the error left after the
  refit rather than by each unit's energy, then refit. By default units are dropped in 64
  blocks, every unit's cost updated after each, so two units that carry the same signal are not
  both dropped, then exact swaps are tried (`initial="greedy"`, `rounds=3`). Halving every MLP
  of SmolVLA with no training, its actions end 32–45% closer to the full policy's on held-out
  frames; five timm vision models keep 0.8 points more ImageNetV2 top-1 on average. From an
  outside review's patch, measured at the survey's scale in `experiments/exchange`.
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
- `profile(accumulator_device=...)`: where the float64 sums live while the loader runs. Every
  branch keeps a C×C sum at once (about 84 GB for Llama-2-7B in branch mode); `"cpu"` keeps
  them in host memory.
- `distill(scheduler=...)`, a `LambdaLR` stepped after every optimizer step, and
  `distill(rollout_prompt_mask=...)` for left-padded rollout prompts.
- `StudentConfig.head_dim`, for teachers that set it apart from `hidden_size / heads`.

### Changed

- `quantize_student`'s default `scheme` is `"minmax"`. `"awq"`, the old default, never protected
  any channel, so it gave the same numbers while warning on every call; it still warns.
- `distill(optimizer=...)` adds the feature loss's projectors to your optimizer as a new
  parameter group at `lr`; before, they were never trained and their random init was folded
  into the bases.
- `profile(pca_backend=...)` and `StreamingPCA(power_iter=...)` warn with `DeprecationWarning`,
  as the API reference says, instead of `UserWarning`.
- `prune_weights(how="refit")` ends each row as whichever writes the layer's output better on
  the calibration data, by the refit's own damped objective: the refitted row, or the same row
  cut by `W_ij^2 A_jj` with no refit. When a layer's inputs satisfy a linear constraint (a
  LayerNorm with zero bias makes each input vector sum to zero), the refit had come out worse
  than magnitude pruning on narrow layers. On Qwen2.5-0.5B's first, middle and last decoder
  layers, 12 of 38,016 rows change at 50% removed and 144 at 70%, almost all in the first
  layer's attention output projection.

- The per-matrix budget (`substill.prune(loss=...)` and `prune_while_distilling`) scores one
  matrix at a time. Before, it held a float32 saliency for every pruned weight at once, about
  26 GB for OLMoE-1B-7B. `layer_sparsities` takes any iterable, and an empty one raises
  `ValueError` instead of `ZeroDivisionError`.
- `prune_while_distilling` picks `lr` and `start_gap` by the model's kind (`model_kind`), and
  a value passed explicitly wins, as does `kind=`. A language model gets `lr=1e-5` and
  `start_gap=0.2`, as before, and a vision model `lr=1e-4` and `start_gap=0`: it is cut once
  to its target and then distilled, which kept more of ViT-B/16 and ResNet-50 at 70% in
  `experiments/anynet` (one run each, by 0.7 and 1.2 points). Any other model must pass `lr`,
  and a missing one raises `ValueError`.
  `Distilled` records `kind`, `lr` and `start_gap`. Calls that pass `lr` keep working; to keep
  cutting a vision model during training, pass `start_gap=0.2`.
- A three-dimensional parameter with one input column, such as ConvNeXt's `(channels, 1, 1)`
  layer scale, is no longer taken for a stack of matrices. `substill.prune` had reported
  ConvNeXt-T's 18 layer scales as unseen matrices; they are now listed as uncovered parameters.
  Nothing pruned changes.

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
  gives a `MistralForCausalLM`; it used to give a `LlamaForCausalLM`. `build_narrow_gpt2` keeps
  a GPT-2 teacher's attention scaling and bos/eos/pad ids, so full-width absorption reproduces
  a teacher that scales attention by layer depth.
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
- `profile()` builds each branch's basis from the second moment `E[x xᵀ]` instead of the
  covariance, so the mean sits in the leading directions that the rank search and the student
  keep, and decomposes it in float64. `eigenvalues` are the second moment's; `variance_rank`
  still comes from the covariance. Behavioral ranks drop for branches with a mean, and
  re-absorption refreshes the basis the same way.
- `profile()` weighs tokens by entropy across all batches rather than within each, and its
  rank search computes KL in float32 or wider (bf16 models had a ~1e-3 floor).
  `search="linear"` returns the smallest passing rank, as `"bisect"` does, and a branch that
  misses the tolerance even at `max_rank` warns.
- Default student sizing keeps the teacher's GQA group size and scales the K/V ranks by
  `arch_multiplier`; query heads are a multiple of kv heads. A `rank_map` that gives one kind
  different ranks warns (only the largest is built), and an unknown `rank_map` key raises.
- Whitened Procrustes shrinks each side's second moment toward a scaled identity by
  `min(1, k/N)`, so it no longer collapses to zero when a batch has no more real tokens than
  the rank. `F_ASDLoss` and `distill` results change at small batches.
- `distill`'s on-policy batches train only the KD, at generated positions; they used to train
  cross-entropy on the student's own samples, prompt included. Failed rollouts are recorded in
  `history` (`rollout_failed`), with a warning if none succeeds, and `result.profile` is the
  basis the student's weights are in.
- `distill` and `correct_teacher` give both models back in the mode they came in, and
  `distill_classifier` and `reabsorb_gpt2` no longer move the teacher: the student runs where
  the teacher is.
- `quantize_student`'s default scheme is `"absmax"`, the same numbers under the right name;
  `"minmax"` is deprecated. The head and embeddings are found through the model's own
  accessors, so heads named `head`, `classifier` or `score` are no longer quantized.
- `prune` and `prune_while_distilling` leave padding (a `(batch, seq)` `attention_mask`) out of
  the refit Grams, the budget and the gradual cuts, as `shrink_mlps` already did, and measure
  each innermost block on its own when blocks nest (HF Swin). `GradualPruner` has a `mask`.
- `prune_refit` damps by the mean energy of the inputs that fired, so a Gram given as a mean
  cuts like one given as a sum; the row guard uses the same damping.
- LRD's `prepare()` runs two calibration passes instead of four by default, with identical
  results.

### Removed

- `distill()` options that never affected training as intended: `cache_teacher_features`,
  `progressive_stages`, `instability_downweight`, `contrastive_weight`, `contrastive_margin`,
  `reabsorb_template`. Delete them from your calls.
- `substill.arch`. To profile an architecture that isn't detected, pass
  `profile(branches=[...])` or call `register_detector`.
- The `omegaconf` and `tqdm` dependencies. A plain install needs only PyTorch.
- The `fasd` import alias, deprecated since the rename in 0.4. Import `substill` instead.
- `quantize_student`'s `profile` and `protect_fraction` options and `QuantizedLinear`'s
  `protected_idx`, none of which had any effect. Old `QuantizedLinear` state dicts need
  `strict=False`.

### Fixed

- Fixes from a full review of the library before outside review, each with a test that fails
  on the old code:
  - LRD refuses teachers its restriction map mishandles (Granite with `logits_scaling ≠ 1`,
    StableLM, Cohere, Olmo, Olmo2/3, Exaone4, BitNet, HunYuan) with `NotImplementedError`,
    instead of training a module whose logits were off or crashing later.
  - `build_student` builds teachers whose `head_dim` is set apart from the hidden size
    (Qwen3-0.6B, Mistral-Nemo), copies Qwen3's `q_norm`/`k_norm`, keeps a tied teacher's
    tied head, and no longer crashes when a GQA teacher's student has as many kv heads as
    query heads. A residual-only profile gets a clear error.
  - `sequential_absorb_gpt2`, `closed_form_absorb_gpt2` and the graft replayed GPT-2 blocks
    without a causal mask, which eager attention on transformers 5 reads as non-causal.
  - CPI's V/O basis is the PCA of the values, as documented; it was the joint q/k/v moment.
    CPI together with factored conversion is refused, since the conversion discarded the CPI
    init. The factored pipeline honours `lr` and gets the same schedule as the unfactored one.
  - The Stiefel optimizer's Cayley step moved the vertical part of the tangent twice as far as
    documented (all of RRNorm's square `Q`).
  - KL losses, token weights and `distill`'s KL report return finite values for `-inf` logits
    instead of NaN, gradients included. `adaptive_skew_kl` computes its mixing weight without
    gradient.
  - `distill` works with a bf16 teacher (the feature loss and projectors run in float32), and
    `correct_teacher` trains a bf16 teacher through float32 master weights instead of rounding
    its updates away; both keep zero embedding rows at zero. `distill` leaves no gradient hook
    on the student and refuses a one-shot iterator up front.
  - Re-absorption is all-or-nothing and rotates from the basis the student is in.
  - Rollouts work with a list `eos_token_id` and no pad token (Llama-3-Instruct style).
  - Streaming PCA: Oja steps are normalized, so large variances no longer diverge to NaN, and
    the randomized backend centers in float64. `bootstrap_principal_angles` compares every pair
    at one common rank, so it no longer hides a pair's worst angles.
  - The GPT-2 branch detector no longer claims BLOOM, GPT-J, GPT-Neo, Falcon or CodeGen, and
    detectors added with `register_detector` run before the built-in ones.
  - `fold_llama`, `fold_pair`, `fold_shared_norm` and `gamma_fold_llama` refuse `(1 + weight)`
    norms (Gemma, Qwen3-Next) and Gemma2's sandwich norms instead of folding them wrongly.
  - `profile()` raises a clear error for 4-D convolutional branches, `TeacherProfile.save`
    refuses values its loader can't read (numpy scalars, str enums), and
    `ActivationCaptureEngine` leaves no hook behind after a bad layer name.
  - `profile()`, the MLP refits, the paired refit, unit exchange, LRD's statistics and the
    projector fold run on an Apple GPU: they cast MPS tensors to float64 before moving them,
    which MPS refuses. So do route synthesis (`route_spectrum`, `synthesize_routes`,
    `euler_adjoint_metric`), the prefix fit (`sparse_gain`, `fit_prefix`) and the GPT-2
    residual bases (`residual_basis` with `pca` or `gn`, `grassmann_logit_basis`,
    `relative_logit_error`) and closed-form absorption. Factors and bases come back on the
    input's device; float64 statistics (the Euler metric, the prefix gain and coefficients)
    on the CPU. `RouteSpectrum` gained a `device` field.
  - `prune()` and `prune_refit` no longer abort on an Apple GPU with torch 2.2 when the weight
    is a transposed view, as GPT-2's `Conv1D` weights are: MPS slicing of the non-contiguous
    working copy failed a Metal assertion.
  - `distill`, `qad_finetune`, `vision.distill_classifier` and the gate phase of
    `vision.distill_gated_then_harden` train a bf16 or fp16 student through float32 master
    copies of its weights (`substill.util.precision.Float32Masters`,
    which `correct_teacher` now shares), written back after every step. They stepped the
    half-precision weights in place: at `distill`'s default rate no norm gain moved and about
    half of weights near 0.02 didn't. The student keeps its dtype and runs in it; the copies
    and their AdamW state take 12 bytes per half-precision weight during training. Periodic
    re-absorption reloads the copies it rotates. A caller's own optimizer that steps
    half-precision weights warns.
  - `qad_finetune` cycles its loader until `steps` batches have run, as `distill` and
    `correct_teacher` do; it stopped at the loader's end, so `distill(qad_steps=500)` on a
    four-batch list ran four steps.
  - Grams and refits stay in full float32 precision under autocast or TF32, and RMSNorm
    variants normalize in float32, so float16 no longer overflows to zeros.
  - `score_directions` leaves the teacher's `requires_grad` flags and gradients alone.
  - `SVDAnalyzer` ranks no longer depend on the spectrum's scale.
  - `profile()`'s variance rank compared a CPU threshold against sums on the model's device,
    which fails on CUDA; `SVDAnalyzer`'s median did the same.
  - `distill` and `correct_teacher` take an endless iterator; a finite one-shot iterator gets
    a clear error when its second pass comes up empty. `distill(profile=None)` refuses a
    one-shot iterator up front, since it profiles the loader to its end first.
  - `prune` reads the padding mask in the right order for a linear layer inside a
    `batch_first=False` module.
  - `TeacherProfile.save` accepts `nn.Parameter` values, which the loader reads.
- `capture()` works again with a profile built from your own sliced `BranchSpec`s; this week's
  change for narrower students had broken `distill` on unrecognised models and custom slices.
- `absorb_llama` reproduces Qwen2 and Qwen3 teachers (q/k/v biases, `q_norm`/`k_norm`) and Llama
  teachers with `attention_bias`/`mlp_bias`; a full-width student now equals its teacher.
- `quantize_student` no longer breaks `nn.MultiheadAttention` or `nn.TransformerEncoderLayer`
  (torchvision ViT): their linears are left alone and listed. Unexpected errors raise instead
  of landing silently in `skipped`. Group fake-quantization is vectorized: the same values,
  an order of magnitude faster on a 4096-wide layer.
- `distill` leaves padding out of the subspace feature loss, as the KD and task losses already
  did (`F_ASDLoss.forward` takes `mask=`), and raises `FloatingPointError` naming the step when
  a finite loss has a non-finite gradient. LRD raises the same on a non-finite loss.
- LRD reads `(input_ids, y)` tuples like the rest of the library: the second item is a mask
  only when shaped like the ids.
- `correct_teacher` cycles a short loader to the requested steps and trains a frozen teacher.
- `stability_adjusted_rank` returns the largest stable rank, as documented, not the rank before
  the first unstable one.
- `profile()` rejects out-of-range `n_calib_batches`, `behavioral_calib_batches`,
  `variance_threshold`, `rank_tol` and `max_rank`, and a branch that collected nothing.
- `score_directions` scores input-side branches on the gradient at their input.
- `FSDPipeline` converts to CPSD by the resolved template, checks its config before profiling,
  keeps an optimizer you pass to `train`, and warns when `use_rr_norm` replaced nothing;
  `replace_layernorm_with_rrnorm` warns when it leaves unfolded norms in place.
- `bootstrap_principal_angles` accepts dict batches and leaves padding out; so do the GPT-2 and
  CPI calibration statistics, and the Llama ones now read a tokenizer's `BatchEncoding` mask.
- `build_student` rejects `depth_keep < 1`; `sequential_absorb_gpt2(lnf_steps=0)` no longer
  crashes; `cpi_rank_map` uses the teacher's own `head_dim` (Qwen3, Mistral-Nemo).
- `shrink_mlps` skips modules with an MLP's layer names that it can't narrow (a GLU's doubled
  `fc1`, a norm sized to the width) instead of failing midway or leaving a broken model, warns
  when `config.intermediate_size` can't follow the new widths, and computes Grams without TF32;
  `GramRecorder` works again on Apple GPUs with torch < 2.5.
- `plan_restricted_geometry` warns when the residual width cannot shrink (multi-query teachers).
- `prune(loss=...)` works on frozen models and no longer leaves gradient hooks behind when it
  fails; `prune_while_distilling` accepts a frozen model, trains every parameter of its copy,
  and leaves the original frozen.
- `prune_while_distilling` trains a bfloat16 or float16 model as a float32 copy (under bfloat16
  autocast for a bfloat16 model), as the measured runs did: on bfloat16 weights most of AdamW's
  steps at lr 1e-5 rounded away. The student it returns is float32.
- `prune_while_distilling(device=...)` gives the original each batch on its own device instead
  of failing; its default loss leaves padding out; a bad `steps`, `every`, `ramp` or `sparsity`
  fails before the copy; no autocast context is entered without an `amp` dtype (which raised on
  Apple GPUs before torch 2.5).
- One-shot and gradual pruning count a row's kept weights the same way (the nearest whole
  number, a half rounded up), so a layer pruned to its target is not cut again at the first
  step. At 70% of 1,024 inputs a row now loses 717 weights, not 716.
- Weight-normed layers were reported as pruned while left unchanged; they are listed as
  uncovered. With a convolutional stem and a linear head only, the head now stays dense, as
  documented. `n` without `m` is refused; modules passed as `layers` are named as in the model.
- The refit's float64 factorization runs on the CPU for a model on an Apple GPU.
- MLP narrowing, from an outside review: `shrink_mlps(keep=1.0)` no longer rounds a width that
  is not a multiple of 32 down, and leaves `config.intermediate_size` alone when nothing
  narrows; an MLP whose calibration rows were all padding is reported unseen instead of narrowed
  at random; padding is left out of the Grams when the MLP sees flattened `(tokens, features)`
  rows; `narrow_mlp` and `refit_writer` reject boolean and `uint8` masks and take `int8`/`int16`
  indices without overflow on fused `gate_up_proj`; `refit_writer(ridge=0)` solves when kept units
  duplicate each other; `GramRecorder` refuses re-entry, removes its hooks if registration fails,
  and keeps the Gram in float32 or better under autocast; `energy_units` and `refit_writer`
  reject a nonfinite writer; `shrink_mlps` and `prune_while_distilling` reject nonfinite or
  negative `ridge`, `gram_gb`, `lr` and `start_gap` before any calibration.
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
- From an engineering review of 0.5.0 (tests in `tests/test_engineering_review.py`):
  - `layer_sparsities` missed its target when saliencies tied and could remove every weight of
    a row; it now meets the target and keeps a weight in every row.
  - `GradualPruner` skipped the last cut when the ramp did not end on a multiple of `every`,
    revived cut weights in a row with too few live ones, and let cut weights regrow through
    optimizer momentum or when no optimizer was passed. A rejected pruner leaves no hooks.
  - `prune_weights(how="refit")` let `n:m` groups straddle blocks, removed a count per row that
    depended on the block size, and changed weights at zero sparsity.
  - `refit_writer` gave NaN for units that never fired. `narrow_mlp` accepted repeated or
    out-of-range units, made frozen layers trainable and put them in train mode, and could
    narrow one projection before failing on the next.
  - The KD losses scored a bf16 or fp16 copy of a distribution as different from itself.
  - LRD rejects, before training, a batch with nothing to predict, ids outside the vocabulary,
    calibration that is all padding, an FFN wider than the teacher's and a bias in any layer. A
    failed `fit()` leaves no cached restriction or pending gradient, `load_student_residual`
    refreshes a cached restriction, and `fit()` reads no data at `steps=0` and never reads a
    loader past `buffer_cap`.
  - `eval_mode` put every submodule back in train mode on exit, whatever its mode before.
  - Rollouts marked a prompt's left padding and the filler after EOS as real tokens, and left
    the student in eval mode.
  - `distill()` evaluation counted padding, averaged perplexity per batch and gave NaN for a
    batch with no target; tuple batches trained KD on padding. `correct_teacher` dropped a
    final partial accumulation group.
  - Profiling: input-side branches (`hook_point="input"`) were profiled at the output; padding
    was profiled; a branch that failed to resolve left the others hooked; behavioral rank could
    stop above the smallest rank within tolerance; variance ranks depended on the activations'
    scale. `capture()` of a narrower GPT-2 student used the teacher's `c_attn` slices.
  - `GatedFactoredLinear.harden()` counted a rank different from what `fold()` kept.
  - `quantize_student` on a bare linear layer reported it replaced and left it unchanged; it
    now raises and asks for a wrapper.
  - The legacy Llama builder rotated the residual stream at full width, split grouped-query
    heads, and chose gate and up units separately; a full-width student is now the teacher.
  - ResNet surgery put an eval-mode teacher's new layers in train mode and dropped BatchNorm
    options; gated ResNet blocks turned bf16 activations into float32.
  - The junk survey and the experiments replayed layer 0's attention arguments in every layer.
    Gemma 3 alternates sliding-window and full attention, with different masks and rotary
    embeddings, so its refit and energy results were computed on a wrong replay; Gemma 2 was
    unaffected at the survey's 2,048-token windows, inside its 4,096-token sliding window. Each
    layer now replays its own arguments, and the run stops if the replay differs from the
    forward pass. Rerun, Gemma-3-1B keeps 79% at half its weights as before; 2:4 rises from
    56% to 57% and 70% from 34% to 36%.
  - `experiments/quantal` charged group scales only for each group's surviving share:
    `g50-q4` is 3.13 bits per weight, not 3.06, and `g70-q4` 2.33, not 2.24.
  - `welch` in `scripts/analysis/lrd_stats.py` called identical constant samples significant.

### Security

- `TeacherProfile` files no longer use pickle, so loading one can't run code. Files saved by
  older versions raise a `ValueError`; run `profile()` again to replace them.

## 0.4.0

- Renamed the package from `fasd` to `substill`. `import fasd` still works, with a
  `DeprecationWarning`.
- Added Learned Restriction Distillation and the documentation site.
