# How substill compares

**The short version.** Most ways of shrinking a model either cut pieces out of it and retrain,
or pick a smaller set of directions with a fixed formula and stop there. Substill builds the
small model from the directions the big one uses, then *learns* which directions to keep while
it trains the small model to copy the big one. On the same data, with the same number of
training steps or the same time on the same GPU, that gave a better small model than the
prune-then-distill and fixed-subspace approaches we measured below. And you get back an
ordinary model of the class you started with.

## At a glance

Eleven widely used methods, grouped by how they work. "Measured" rows were run head to head in
substill's own benchmarks. The rest describe what each method does, from its paper and public
code.

| Method | How it shrinks a model | What substill adds |
|---|---|---|
| **Minitron** (NVIDIA) | Prune by importance, then distill | Learns what to keep *while* it distills, in one stage. **Measured:** lower perplexity in 6 of 6 runs at equal steps and 9 of 9 at equal GPU time |
| **Sheared LLaMA** | Learn a pruning mask, then continue pretraining | Keeps a learned blend of directions, not just a subset of neurons, and learns it in the same stage that trains the model. Learns from the original model's full predictions, not from raw text alone |
| **LLM-Pruner** | Prune coupled structures, then LoRA recovery | Uniform layer widths, so the result saves and loads with `save_pretrained` / `from_pretrained`. LLM-Pruner's own README says its pruned models need `torch.load` |
| **Magnitude pruning** | Zero the smallest weights | Scores each weight by the signal it carries, then refits the rest of its row. **Measured:** better on all 14 LLMs with half the weights zeroed and no training, 77–95% of quality kept against 30–88% ([survey](junk.md#single-weights)) |
| **SliceGPT** | Rotate with PCA, then delete rows and columns | The output has no extra matrices on the residual path. **Measured:** learning the subspace gives 2.3% lower perplexity than keeping the PCA subspace fixed, with everything else the same, in 3 of 3 runs ([below](#against-fixed-subspaces-learning-beats-fixing)) |
| **ASVD** | Activation-aware low-rank factorization | No factored layers: one dense weight per layer, the original architecture |
| **SVD-LLM** | Whitened, truncation-aware low-rank factorization | Same as above |
| **AIR** | Activation- and influence-weighted low-rank | **Measured:** substill's recipe gave 5% lower perplexity than an AIR-style subspace trained with plain distillation, every run better than every AIR-style run, at earlier settings |
| **MiniLLM** | Reverse-KL distillation into a smaller model you supply | Substill also *builds* the student from the teacher's weights, so it starts from what the teacher knows. Reverse KL ships with substill (`kd="reverse_kl"`) |
| **GKD** | On-policy distillation into a smaller model you supply | Same: substill builds and initializes the student, starting it from what the teacher knows |
| **DistiLLM** | Skew-KL distillation into a smaller model you supply | Same, and DistiLLM's skew KL and skew reverse KL ship with substill (`kd="distillm_skl"`, `kd="distillm_srkl"`) |

## What only substill does

| | Substill | Prune + retrain (Minitron, Sheared LLaMA, LLM-Pruner) | Fixed-rule subspace (SliceGPT, ASVD, SVD-LLM) | Distillation losses (MiniLLM, GKD, DistiLLM) |
|---|:---:|:---:|:---:|:---:|
| Builds the small model from the big one's weights | ✓ | ✓ | ✓ | — |
| Learns what to keep in the same stage that trains the model | ✓ | — | — | — |
| Keeps any blend of directions, not only whole neurons | ✓ | — | ✓ | — |
| Plain model of the original class, no custom layers | ✓ | some | — | ✓ |
| Shown on a robot policy, not only on LLMs | ✓ | — | — | — |

## The measured results

### Against prune-then-distill: better on every run

The recipe behind Minitron is to keep the channels that matter most, then distill. We rebuilt
it and trained both methods on the same data for the same number of steps, shrinking
Llama-160M 3× to 53M parameters. Substill's model had lower perplexity in all six runs, at
both training lengths.

| Training steps | Prune + distill | **Substill** | Improvement |
|---:|---:|---:|---:|
| 2,048 | 86.5 | **83.2** | 3.8% |
| 8,192 | 63.6 | **61.1** | 3.9% |

*Perplexity measures how surprised a model is by real text. Lower is better. Three runs each.*

```{image} assets/results_llm.png
:class: only-light
:alt: Llama-160M shrunk to 53M: perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three runs each
```

```{image} assets/results_llm-dark.png
:class: only-dark
:alt: Llama-160M shrunk to 53M: perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three runs each
```

### Against prune-then-distill at equal GPU time: better on every run

Learning what to keep costs extra work per step, so we also gave both methods the same
wall-clock time on the same GPU (one NVIDIA L4) and let each run as many steps as fit. By
default substill updates its kept directions every fourth step, which makes each step cheaper
while every batch still counts. It won all nine runs, and its lead grows with the budget.

| GPU time | Prune + distill | **Substill** | Improvement |
|---:|---:|---:|---:|
| 2 minutes | 75.2 | **74.1** | 1.5% |
| 4 minutes | 64.4 | **62.8** | 2.5% |
| 8 minutes | 57.8 | **56.2** | 2.8% |

*Budgets of 126, 252 and 504 seconds. Llama-160M shrunk 3× to 53M, 4 × 128 tokens per step, three runs each. The 95% intervals on
the improvement are 0.8–2.1%, 1.9–3.1% and 2.2–3.3%.*

### Against fixed subspaces: learning beats fixing

SliceGPT and AIR choose the directions to keep with a fixed formula. Substill learns them while
it trains. To measure exactly that difference, we ran substill's training twice on Llama-160M
shrunk 3×: once as usual, and once with the subspace frozen at its starting point (activation
PCA). Everything else was the same: the student, the data, the losses, the optimizer and the
2,000 steps. Each arm took the learning rate that did best on held-out text, and both chose
3e-4.

| How the directions are chosen | Perplexity (3 runs) |
|---|---:|
| Fixed at the start (activation PCA) | 71.9 |
| **Learned (substill)** | **70.2** |

Learning the subspace gave 2.3% lower perplexity (95% interval 2.0–2.7%), better in all three
runs, and took the same time.

```{image} assets/results_v.png
:class: only-light
:alt: Perplexity after 2,000 steps on Llama-160M shrunk 3x: 71.9 with the subspace fixed, 70.2 with it trained, three runs each
```

```{image} assets/results_v-dark.png
:class: only-dark
:alt: Perplexity after 2,000 steps on Llama-160M shrunk 3x: 71.9 with the subspace fixed, 70.2 with it trained, three runs each
```

At earlier settings we also compared substill's whole recipe with fixed subspaces trained by
plain distillation. Activation PCA and an AIR-style influence-weighted PCA tied (74.96 and
75.00), and substill reached 71.25, 5% lower, with all six of its runs better than all six
runs of either. That comparison also differs in substill's extra consistency loss and
optimizer, so the controlled run above is the one that isolates learning the subspace.

### Beyond LLMs: a robot policy 39% smaller

None of the methods above were built or evaluated for robot policies. Substill took SmolVLA,
Hugging Face's open robot-arm policy, from 450M to 276M parameters. It responds 25.5% faster
on a CPU, and the mean squared difference of its actions from the original's is about 1% of
the original's own mean squared error against human demonstrations. Cutting the same layers at random and training gives actions 3.4×
further from the original's.

```{image} assets/results_vla.png
:class: only-light
:alt: SmolVLA: model size down 38.6% (276M of 450M), CPU response time down 25.5%, GPU down 5.0%. Difference from the original's actions: cut in half 0.409, cut and refit 0.032, random cut and train 0.065, substill 0.019
```

```{image} assets/results_vla-dark.png
:class: only-dark
:alt: SmolVLA: model size down 38.6% (276M of 450M), CPU response time down 25.5%, GPU down 5.0%. Difference from the original's actions: cut in half 0.409, cut and refit 0.032, random cut and train 0.065, substill 0.019
```

## Which should I use?

- **You want a smaller version of a Llama or Mistral model.** Use substill's
  `learned_restriction_distill`. It sizes, builds, trains and returns the student. Its defaults
  are the settings that won at equal GPU time.
- **You want a smaller robot policy or another transformer.** Use substill's MLP narrowing.
- **You already have a small model and only want a better training loss.** MiniLLM, GKD and
  DistiLLM are losses, and substill's `kd` option lets you train with forward or reverse KL
  or DistiLLM's skew divergences.

## How these comparisons were run

Llama-160M shrunk 3.07× and measured on WikiText-2. Within each comparison, every arm used the
same student size and data, and either the same number of training steps or, in the equal-time
table, the same seconds on one L4 (each method's own speed was measured first on the same
machine, and prune-then-distill's pruning step was not counted against its time). The fixed-subspace rows use two rules
for choosing the residual subspace, activation PCA (the rule SliceGPT uses) and an AIR-style
influence-weighted PCA, rebuilt inside substill's pipeline; they are not the authors' full
released systems, and ASVD's and SVD-LLM's weight factorizations were not rebuilt. The prune-then-distill rows rebuild the recipe Minitron uses,
not NVIDIA's released models. The descriptions of the other methods come from their papers
and public code. The [benchmarks](benchmarks.md) page has every number with its controls and
the commands to reproduce it.
