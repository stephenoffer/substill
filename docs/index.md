# substill

**Every model carries dead weight. Substill finds it, cuts it out, and hands you back a smaller
model that still works.** For LLMs, vision models and robot policies, in a few lines of
PyTorch.

```{image} assets/substill.gif
:class: only-light
:alt: Four steps: measure the directions the original model uses, build a smaller model from its weights, train it to copy the original, export a plain PyTorch model
```

```{image} assets/substill-dark.gif
:class: only-dark
:alt: Four steps: measure the directions the original model uses, build a smaller model from its weights, train it to copy the original, export a plain PyTorch model
```

Big models are expensive to serve, slow to respond, and too heavy for robots, laptops and edge
devices, and much of that size is doing nothing. In SmolVLA, 12% of the parameters never affect
an action. In each of fourteen popular LLMs, 8–34% of the weights can be zeroed with no
training while benchmark quality stays within 1%. The usual fix cuts in a fixed place and
retrains to win back what was lost. That retraining is slow, and when the cut is in the wrong
place, the same training does not close the gap: on Llama-3.2-1B, cutting single weights
instead of MLP units was worth 25 to 28 points of quality after identical distillation. (The
model with zeroed weights keeps its dense shape, so it saves memory and time only with sparse
kernels.)

`substill` builds the small model from the big model's own weights, keeping only the directions
the big model actually uses. The small model starts from what the big one already learned, then
trains to copy it. You get back an ordinary PyTorch model: nothing new to deploy.

## Results

**A robot policy, 39% smaller.** SmolVLA, Hugging Face's open robot-arm policy, cut from 450M to
276M parameters. Its actions stay close to the original's on 30 recorded pick-and-place
episodes, and it responds 25.5% faster on a CPU.

```{image} assets/results_vla.png
:class: only-light
:alt: SmolVLA: model size down 38.6% (276M of 450M), CPU response time down 25.5%, GPU down 5.0%. Difference from the original's actions: cut in half 0.409, cut and refit 0.032, random cut and train 0.065, substill 0.019
```

```{image} assets/results_vla-dark.png
:class: only-dark
:alt: SmolVLA: model size down 38.6% (276M of 450M), CPU response time down 25.5%, GPU down 5.0%. Difference from the original's actions: cut in half 0.409, cut and refit 0.032, random cut and train 0.065, substill 0.019
```

```{image} assets/vla_sizes.png
:class: only-light
:alt: Parameters of open robot policies: OpenVLA 7.0B, pi0 3.3B, SmolVLA 450M, SmolVLA with substill 276M
```

```{image} assets/vla_sizes-dark.png
:class: only-dark
:alt: Parameters of open robot policies: OpenVLA 7.0B, pi0 3.3B, SmolVLA 450M, SmolVLA with substill 276M
```

**A better small LLM from the same training.** Llama-160M shrunk 3×: substill beats the usual
prune-then-distill approach on every run at equal training steps. And learning which subspace
to keep beats keeping a fixed one, as fixed-formula methods like SliceGPT do: with everything
else the same, 2.3% lower perplexity in all three runs. See
[how substill compares](comparison.md) with eleven other methods.

```{image} assets/results_llm.png
:class: only-light
:alt: Llama-160M shrunk to 53M: perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three runs each
```

```{image} assets/results_llm-dark.png
:class: only-dark
:alt: Llama-160M shrunk to 53M: perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three runs each
```

```{image} assets/results_v.png
:class: only-light
:alt: Perplexity after 2,000 steps on Llama-160M shrunk 3x: 71.9 with the subspace fixed, 70.2 with it trained, three runs each
```

```{image} assets/results_v-dark.png
:class: only-dark
:alt: Perplexity after 2,000 steps on Llama-160M shrunk 3x: 71.9 with the subspace fixed, 70.2 with it trained, three runs each
```

**How much of a popular model is junk?** We measured 23 popular open models. Delete a third of
ViT-L/16 and distill for 29 minutes, and it keeps 98% of its ImageNetV2 accuracy. Over a fifth
of SmolVLA goes with no training at all. LLMs use their MLP units but hide their junk in single
weights: with half of every weight zeroed, substill's choice keeps 77–95% of quality and beats
magnitude pruning on all fourteen.
The [junk survey](junk.md) has every run and control.

```{image} assets/junk_oneshot.png
:class: only-light
:alt: Quality kept with half of every MLP deleted and no retraining: ViT-L 95%, ViT-B 89%, CLIP ViT-B 85%, Swin-B 84%, ConvNeXt-B 83%, DeiT-B 81%, OLMo-2-7B 67%, the other LLMs 46-61%, ResNet-50 26%
```

```{image} assets/junk_oneshot-dark.png
:class: only-dark
:alt: Quality kept with half of every MLP deleted and no retraining: ViT-L 95%, ViT-B 89%, CLIP ViT-B 85%, Swin-B 84%, ConvNeXt-B 83%, DeiT-B 81%, OLMo-2-7B 67%, the other LLMs 46-61%, ResNet-50 26%
```

These results are offline for the robot policies and at 160M parameters for LRD. The
[capacity audit](capacity_audit.md) has every run behind them and what they do not show yet.

## Install

```bash
pip install "substill @ git+https://github.com/stephenoffer/substill"       # core library
pip install "substill[llm] @ git+https://github.com/stephenoffer/substill"  # + transformers, datasets
pip install -e ".[docs]"   # from a clone: + sphinx, furo, myst-parser (to build these docs)
```

Requires Python 3.10+ and PyTorch 2.2+; the `llm` extra needs transformers 4.46+.

## Quickstart

```python
import substill
from transformers import AutoModelForCausalLM

teacher = AutoModelForCausalLM.from_pretrained("JackFram/llama-160m")

result = substill.learned_restriction_distill(
    teacher, train_loader,        # any iterable of {"input_ids": ...} batches
    config=substill.LRDConfig.for_ratio(teacher, width_ratio=0.5, steps=2000),
)
student = result.student          # the teacher's class, narrower, ready to deploy
```

`LRDConfig.for_ratio` sizes the student from a single compression ratio, keeping whole
attention heads, and applies a default rotation step for the projection that is the
same for every teacher size.

**Scope.** LRD supports Llama-family decoders (Llama, Mistral). The [user guide](guide.md)
covers the vision path and the earlier pipeline.

## Where to next

New to model compression? The [explainer](explainer.md) assumes no background. To start
using the library, work through the [user guide](guide.md), with the
[API reference](api.md) open alongside it. The [concepts](concepts.md) page explains why
restriction works at all. And to check the evidence for yourself, read the
[benchmarks](benchmarks.md) and the full [LRD study](learned_restriction.md).

**How we check our numbers.** This project audits its own results and publishes the
corrections: an earlier method whose gains did not survive re-measurement
([init_findings](init_findings.md)), a July 2026 audit of LRD that fixed two silent bugs and cut
the headline margin ([§9–§11 of the LRD write-up](learned_restriction.md)), and the December
2026 [capacity audit](capacity_audit.md).

```{toctree}
:maxdepth: 2
:caption: Guide
:hidden:

guide
concepts
comparison
```

```{toctree}
:maxdepth: 2
:caption: Reference
:hidden:

benchmarks
junk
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
