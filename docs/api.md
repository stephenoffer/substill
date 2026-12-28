# API reference

Everything below is available directly on the top-level `substill` namespace
(`import substill`), except the three sections that name their own module: the pruning
building blocks, vision, and experimental.

Most users need only the first section. The rest is there for building a custom pipeline,
where every stage below is public and usable on its own.

**What is stable.** The names in `substill.__all__` and `substill.vision.__all__`, and the
pruning building blocks listed below. `substill.experimental` may change in any release, and
any other name in a submodule can change without notice. A renamed or removed stable name
keeps working for at least one minor release with a `DeprecationWarning`.

## Prune any network

Zero weights in any network built from linear, convolutional, transposed convolutional,
attention, recurrent or stacked-expert layers, then prune further while distilling
([guide](guide.md#any-network-prune-then-prune-while-distilling)).

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.prune
   substill.prune_while_distilling
   substill.Pruned
   substill.Distilled
```

## Learned Restriction Distillation (recommended)

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.learned_restriction_distill
   substill.LearnedRestriction
   substill.LRDConfig
   substill.LRDResult
   substill.RestrictedGeometry
   substill.plan_restricted_geometry
```

## MLP narrowing

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.shrink_mlps
   substill.ShrunkMLPs
   substill.model_kind
   substill.GramRecorder
   substill.energy_units
   substill.NeuronSelection
   substill.exchange_units
   substill.refit_writer
   substill.refit_paired_writer
   substill.narrow_mlp
```

## Training guards

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.freeze_zero_embedding_rows
```

## FSD/CPSD pipeline (earlier method)

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.FSDPipeline
   substill.FSDConfig
```

## Profiling

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.profile
   substill.capture
   substill.BranchHiddenCapture
   substill.TeacherProfile
   substill.BranchProfile
   substill.BranchSpec
   substill.StreamingPCA
   substill.choose_behavioral_rank
   substill.compute_weights
   substill.autodetect_branches
   substill.autodetect_layers
   substill.register_detector
   substill.StabilityStats
   substill.bootstrap_principal_angles
   substill.stability_adjusted_rank
```

## Student construction & compression

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.build_student
   substill.StudentConfig
   substill.profile_to_student_config
   substill.plan_progressive_stages
   substill.absorbed_linear_init
   substill.quantize_student
   substill.QuantizationReport
   substill.qad_finetune
```

## Losses & schedules

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.F_ASDLoss
   substill.gram_distance
   substill.cka_distance
   substill.procrustes_distance
   substill.forward_kl
   substill.reverse_kl
   substill.skew_kl
   substill.contrastive_response_loss
   substill.Schedule
   substill.ScheduleStage
   substill.default_schedule
```

## Training

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.distill
   substill.DistillResult
   substill.correct_teacher
   substill.generate_rollouts
   substill.HybridCollator
   substill.ReplayBuffer
   substill.RolloutBatch
```

## CPSD post-build conversions (advanced)

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.convert_gpt2_to_factored
   substill.convert_llama_to_factored
```

## Pruning building blocks

The steps that `substill.prune` and `substill.prune_while_distilling` run, for assembling the
recipe by hand ([guide](guide.md#removing-more-a-budget-per-layer-cut-during-training)). Import
them from their modules, such as `from substill.compression.gradual import GradualPruner`.

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.compression.weight_prune.prune_weights
   substill.compression.allocation.OutputSensitivity
   substill.compression.allocation.loss_saliency
   substill.compression.allocation.layer_sparsities
   substill.compression.gradual.GradualPruner
   substill.compression.matrices.Matrix
   substill.compression.matrices.as_matrices
   substill.compression.matrices.watch
   substill.compression.matrices.register
   substill.compression.matrices.uncovered
```

## Vision (ResNet)

`substill.vision`, which you import explicitly (`from substill import vision`)
([guide](guide.md#vision-resnet)).

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.vision.channel_variance_scores
   substill.vision.build_resnet_student
   substill.vision.distill_classifier
   substill.vision.top1_accuracy
```

## Experimental

These live in `substill.experimental`, which you import explicitly
(`from substill import experimental`), and may change or disappear in any release. See
[capacity](capacity.md) for what they do.

### Attention routes

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.experimental.SharedQuery
   substill.experimental.RouteBudget
   substill.experimental.RouteSpectrum
   substill.experimental.route_budget
   substill.experimental.route_spectrum
   substill.experimental.synthesize_routes
   substill.experimental.allocate_ranks
   substill.experimental.euler_adjoint_metric
```

### Prefix copy route

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.experimental.PrefixDesign
   substill.experimental.prefix_design
   substill.experimental.fit_prefix
   substill.experimental.prefix_step
   substill.experimental.preserve_prefix_mass
   substill.experimental.set_prefix_mass
   substill.experimental.sparse_gain
```
