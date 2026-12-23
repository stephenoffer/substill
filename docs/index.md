# substill

**Shrink LLMs and robot policies into smaller models that still act like the original.**

```{image} assets/substill.gif
:class: only-light
:alt: Four steps: profile the teacher's activations, restrict its weights to that subspace, train the subspace, fold it into a plain smaller model
```

```{image} assets/substill-dark.gif
:class: only-dark
:alt: Four steps: profile the teacher's activations, restrict its weights to that subspace, train the subspace, fold it into a plain smaller model
```

`substill` starts the student from the teacher's own weights, seen through the few directions
the teacher's activations actually use, and then learns those directions while it distills. The
trained student folds back into an ordinary model, so inference costs nothing extra.

Results as of December 2026 ([capacity audit](capacity_audit.md)):

```{image} assets/results_vla.png
:class: only-light
:alt: SmolVLA parameters down 38.6%, CPU latency down 25.5%, GPU latency down 5.0%; action error to the full policy 0.409 cut only, 0.032 with refit, 0.065 random cut and distill, 0.019 substill
```

```{image} assets/results_vla-dark.png
:class: only-dark
:alt: SmolVLA parameters down 38.6%, CPU latency down 25.5%, GPU latency down 5.0%; action error to the full policy 0.409 cut only, 0.032 with refit, 0.065 random cut and distill, 0.019 substill
```

```{image} assets/results_llm.png
:class: only-light
:alt: Perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three seeds each
```

```{image} assets/results_llm-dark.png
:class: only-dark
:alt: Perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three seeds each
```

- **SmolVLA, 39% smaller.** 450M to 276M parameters, action error to the full policy 0.019
  (about 1% of the policy's own error to demonstrations), 25.5% faster on CPU. Offline only:
  closed-loop success is not measured.
- **Llama-160M compressed 3.07×.** Learned Restriction Distillation (LRD) beats prune-then-distill
  at every seed: 61.1 against 63.6 perplexity after 8,192 steps. Against the same student with a
  frozen SVD basis, both tuned, it is 2.7% [2.4, 3.1] better. See the [benchmarks](benchmarks.md).

```{admonition} Soundness audit
:class: important

The restriction map was audited on 2026-07-13 and eight findings were fixed or withdrawn —
including two bugs that silently produced a student that was **not** a restriction of its
teacher, on **tied-embedding** models (Llama-3.2) and on **every GQA** model (Llama-3,
Mistral). Neither was visible in any benchmark, because every teacher benchmarked was MHA with
untied embeddings. The headline result reproduces and survives every fix — but the **margin
shrinks from 6.8% to 5.0%**, and the claim that it *grows with scale* is withdrawn as unsupported. The audit found two bugs in the initialization that *both* arms
share (a mis-scaled RMS gain, and a residual covariance dominated by the deepest layers). Neither
hurt LRD much — a trained projection can compensate for a bad start — but both badly hurt the
frozen-basis **baseline**, which cannot. Fixing them moves the baseline from 80.8 to **74.9**,
which is where LRD itself used to be. Roughly half the published margin was baseline weakness.
The audit is [§9–§11 of the LRD write-up](learned_restriction.md); it reports the corrections
that bought nothing, and the one that cost the method half its margin, alongside the ones that
worked.
```

## Install

```bash
pip install "substill @ git+https://github.com/stephenoffer/substill"       # core library
pip install "substill[llm] @ git+https://github.com/stephenoffer/substill"  # + transformers, datasets
pip install -e ".[docs]"   # from a clone: + sphinx, furo, myst-parser (to build these docs)
```

Requires Python 3.10+ and PyTorch 2.0+.

## Quickstart

```python
import substill
from transformers import AutoModelForCausalLM

teacher = AutoModelForCausalLM.from_pretrained("JackFram/llama-160m")

result = substill.learned_restriction_distill(
    teacher, train_loader,        # any iterable of {"input_ids": ...} batches
    config=substill.LRDConfig.for_ratio(teacher, width_ratio=0.5, steps=2000),
)
student = result.student          # a narrower LlamaForCausalLM, ready to deploy
```

`LRDConfig.for_ratio` sizes the student from a single compression ratio, keeping whole
attention heads, and auto-tunes the projection learning rate.

**Scope.** LRD supports Llama-family decoders (Llama, Mistral). The [user guide](guide.md)
covers the vision path and the earlier pipeline.

## Where to next

New to model compression? The [explainer](explainer.md) assumes no background. To start
using the library, work through the [user guide](guide.md), with the
[API reference](api.md) open alongside it. The [concepts](concepts.md) page explains why
restriction works at all. And to check the evidence for yourself, read the
[benchmarks](benchmarks.md) and the full [LRD study](learned_restriction.md).

```{toctree}
:maxdepth: 2
:caption: Guide
:hidden:

guide
concepts
```

```{toctree}
:maxdepth: 2
:caption: Reference
:hidden:

benchmarks
api
```

```{toctree}
:maxdepth: 1
:caption: Deep dives
:hidden:

explainer
learned_restriction
init_findings
capacity
capacity_audit
```
