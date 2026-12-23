# substill

**Shrink LLMs and robot policies into smaller models that still act like the original.**

<p align="center">
  <img src="docs/assets/substill.gif" width="820"
       alt="Four steps: profile the teacher's activations, restrict its weights to that subspace, train the subspace, fold it into a plain smaller model">
</p>

Most compression either guesses which parts of a model to cut or trains a small model from scratch. Substill starts the student from the teacher's own weights, seen through the few directions the teacher actually uses, and then learns those directions while it distills. The result folds back into an ordinary PyTorch model, so nothing changes at inference.

## Results

### A robot policy, 39% smaller

[SmolVLA](https://huggingface.co/lerobot/smolvla_base), a 450M-parameter vision-language-action policy, on SO-100 pick-and-place. Scored offline against the full policy on 30 held-out episodes.

| | Full policy | Substill |
|---|---:|---:|
| Parameters | 450M | **276M** (−39%) |
| Latency, CPU (8 threads), batch 1 | 2.89 s | **2.15 s** (−25.5%) |
| Latency, L4 GPU, batch 1 | 0.280 s | 0.266 s (−5%) |
| Action error to the full policy (MSE) | | **0.019** |

That error is about 1% of the full policy's own error against the human demonstrations. Three measured choices get it there. Refitting each narrowed layer's output weights cuts action error 13× before any training (0.41 → 0.032). Keeping the units that write the most output energy beats a random choice 3.4× after identical training. And distilling from four antithetic samples of the full policy per frame, instead of one, lowers error a further 13% [8, 18].

### LLMs: a better student for the same training

Llama-160M compressed 3.07× to 53M parameters. WikiText-2 perplexity, lower is better, three seeds each:

| Method (same student size, same data) | 2,048 steps | 8,192 steps |
|---|---:|---:|
| Prune, then distill (energy-selected init + KD) | 86.5 | 63.6 |
| **Substill (LRD)** | **83.2** | **61.1** |

Every LRD seed beats every baseline seed. In a separate test against the same student with its subspace frozen after an SVD, learning the subspace lowers perplexity by 2.7% [2.4, 3.1], with both tuned. Frozen bases from activation SVD, AIR and SVD-LLM all tie with each other ([benchmarks](docs/benchmarks.md)).

It fits real models: a 1.05B grouped-query student of [H2O Danube3-4B](https://huggingface.co/h2oai/h2o-danube3-4b-base) trains on one L40S at a 33 GiB peak, with the teacher kept on the CPU.

## Install

```bash
pip install "substill[llm] @ git+https://github.com/stephenoffer/substill"
```

Python 3.10+ and PyTorch 2.0+. Drop `[llm]` if you don't need `transformers`.

## Compress an LLM

```python
import substill
from transformers import AutoModelForCausalLM

teacher = AutoModelForCausalLM.from_pretrained("JackFram/llama-160m")
result = substill.learned_restriction_distill(
    teacher, train_loader,  # any iterable of {"input_ids": ...} batches
    config=substill.LRDConfig.for_ratio(teacher, width_ratio=0.5, steps=2000),
)
student = result.student  # a plain, narrower LlamaForCausalLM
```

Works with Llama-family decoders (Llama, Mistral), including grouped-query attention and tied embeddings. Anything else raises `NotImplementedError` rather than compressing it wrongly.

## Narrow any MLP

This is the step that shrank SmolVLA. It works on gated (`gate_proj`/`up_proj`/`down_proj`) and plain (`fc1`/`fc2`) MLPs in any model.

```python
mlps = [layer.mlp for layer in model.model.layers]
with substill.GramRecorder([m.down_proj for m in mlps]) as rec:
    for batch in calibration_batches:
        model(**batch)

for m, gram in zip(mlps, rec.gram):
    keep = substill.energy_units(gram, m.down_proj.weight, keep=m.down_proj.in_features // 2)
    weight = substill.refit_writer(gram, m.down_proj.weight, keep)
    substill.narrow_mlp(m, keep, writer_weight=weight)
```

Then distill against the original. For SmolVLA the recipe that worked trains in two stages: the vision-language model first, to match the teacher's key/value cache, then the action expert, to match the teacher's denoising velocity ([script](scripts/capacity/vla_compress.py)).

## How it works

1. **Profile.** Run calibration data through the teacher and find the subspace `V` its activations occupy, with every layer getting an equal vote.
2. **Restrict.** Project every weight onto it, `W_s = Vᵀ W V`. The student starts as the teacher seen through fewer dimensions, so its layers still fit together.
3. **Train.** Learn `V` on the Stiefel manifold, so it stays orthonormal, together with a free residual on the student's weights, against the teacher's outputs.
4. **Fold.** Multiply `V` into the weights. What's left is a standard model.

The full method, with every control and ablation, is in [docs/learned_restriction.md](docs/learned_restriction.md).

## New in 0.5

- MLP narrowing with a refitted output projection: `GramRecorder`, `energy_units`, `refit_writer`, `narrow_mlp`.
- LRD's default learning rate is now 3e-4 instead of 1e-3, for 10% lower perplexity.
- 1B+ students fit on one GPU. The restriction no longer keeps float32 copies of a bf16 teacher for the backward pass.
- Zero embedding rows stay frozen. Llama-160M's BOS row is all zero, and training on it could send a 1e34 gradient through RMSNorm.
- Attention capacity tools from the capacity study: shared-query attention routes and a prefix copy route ([docs/capacity.md](docs/capacity.md)).

## Limits

- Robot results are offline: action error to the full policy and to demonstrations, on one task, with one training run per arm. Success rate on a robot or in simulation is not measured yet.
- LLM quality is measured at 160M parameters. The 1B student shows that training fits in memory; it was not trained to convergence, so it says nothing about quality at that size.
- LRD takes about 1.8× the time per step of plain prune-and-distill. At equal wall-clock time the simpler recipe is still ahead.
- The 5.0% margin over frozen bases published before 0.5 was measured at the old learning rate. With both sides tuned it is 2.7%.

## Reproduce

```bash
python -m pytest                        # CPU only, no downloads
python examples/learned_restriction.py  # LRD on a tiny Llama, CPU
```

The LLM numbers come from three seeds per arm. Each robot arm was trained once, with intervals from a paired bootstrap over episodes. The runs, their scripts and what each one showed are in [docs/capacity_audit.md](docs/capacity_audit.md), with result summaries in [docs/results/](docs/results/). Older audits that changed earlier headlines are in [docs/init_findings.md](docs/init_findings.md) and [§9 of the LRD write-up](docs/learned_restriction.md).

## License

MIT.
