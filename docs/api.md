# API reference

Everything below is available directly on the top-level `substill` namespace
(`import substill`).

Most users need only the first section. The rest is there for building a custom pipeline,
where every stage below is public and usable on its own.

## Learned Restriction Distillation (recommended)

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.learned_restriction_distill
   substill.LearnedRestriction
   substill.LRDConfig
   substill.LRDResult
   substill.plan_restricted_geometry
```

## MLP narrowing

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.GramRecorder
   substill.energy_units
   substill.refit_writer
   substill.narrow_mlp
```

## Attention routes (experimental)

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.SharedQuery
   substill.route_budget
   substill.route_spectrum
   substill.synthesize_routes
   substill.allocate_ranks
   substill.euler_adjoint_metric
```

## Prefix copy route (experimental)

```{eval-rst}
.. autosummary::
   :toctree: _autosummary
   :nosignatures:

   substill.prefix_design
   substill.fit_prefix
   substill.prefix_step
   substill.preserve_prefix_mass
   substill.set_prefix_mass
   substill.sparse_gain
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
