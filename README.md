# substill

**Smaller LLMs and robot policies that still behave like the originals.**

<p align="center">
  <img src="docs/assets/substill.gif" width="820"
       alt="Four steps: profile the teacher's activations, restrict its weights to that subspace, train the subspace, fold it into a plain smaller model">
</p>

Most compression either cuts parts of a model and hopes training recovers the loss, or trains a small model from scratch. Substill starts the student *as* the teacher: the same weights, seen through the few directions the teacher actually uses. Then it learns those directions while it distills. The student folds back into a plain PyTorch model, with nothing custom at inference.

## Results

**A robot policy, 39% smaller.** [SmolVLA](https://huggingface.co/lerobot/smolvla_base) on SO-100 pick-and-place, scored offline against the full policy on 30 held-out episodes.

| | Full policy | Substill |
|---|---:|---:|
| Parameters | 450M | **276M** (−39%) |
| Latency, CPU (8 threads), batch 1 | 2.89 s | **2.15 s** (−25.5%) |
| Latency, L4 GPU, batch 1 | 0.280 s | 0.266 s (−5%) |
| Action error to the full policy (MSE) | | **0.019** |

The remaining error is about 1% of the full policy's own error against human demonstrations. Two choices matter most. Refitting each narrowed layer's output weights takes the error from 0.41 to 0.032 before any training. Keeping units by output energy instead of at random takes it from 0.065 to 0.019 after the same training.

**An LLM that beats prune-then-distill.** Llama-160M compressed 3.07× to 53M parameters. WikiText-2 perplexity, lower is better, three seeds each:

| Same student size, same data | 2,048 steps | 8,192 steps |
|---|---:|---:|
| Prune, then distill | 86.5 | 63.6 |
| **Substill** | **83.2** | **61.1** |

Every substill seed beats every baseline seed. Learning the subspace beats freezing it after an SVD by 2.7% [2.4, 3.1], with both tuned. Each step costs about 1.8× as much, so at equal wall-clock time the baseline is still ahead.

## Quickstart

```bash
pip install "substill[llm] @ git+https://github.com/stephenoffer/substill"
```

**Compress a Llama-family LLM** (Llama, Mistral; grouped-query attention and tied embeddings included):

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

**Narrow the MLPs of any model**, the step that shrank SmolVLA. Works on gated (`gate_proj`/`up_proj`/`down_proj`) and plain (`fc1`/`fc2`) MLPs:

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

Then distill against the original. For SmolVLA, two stages worked: the vision-language model first, matched on the teacher's key/value cache, then the action expert, matched on the teacher's denoising velocity ([script](scripts/capacity/vla_compress.py)).

## How it works

1. **Profile.** Run calibration data through the teacher and find the subspace `V` its activations occupy.
2. **Restrict.** Project every weight onto it, `W_s = Vᵀ W V`. The student starts as the teacher seen through fewer dimensions, so its layers still fit together.
3. **Train.** Learn `V` on the Stiefel manifold, so it stays orthonormal, together with the student's weights, against the teacher's outputs.
4. **Fold.** Multiply `V` into the weights. What's left is a standard model.

Full method, controls and ablations: [docs/learned_restriction.md](docs/learned_restriction.md).

## Limits

- The robot results are offline action error on one task, one training run per variant. Success rate on a robot or in simulation is not measured yet.
- LLM quality is measured at 160M parameters. A 1.05B student of H2O Danube3-4B trains on one L40S (33 GiB peak), but it was not trained to convergence.
- Before 0.5 this README claimed a 5.0% margin over frozen bases. That was at a learning rate too high for both sides; with both tuned it is 2.7%.

<details>
<summary><b>New in 0.5</b></summary>

- MLP narrowing with a refitted output projection: `GramRecorder`, `energy_units`, `refit_writer`, `narrow_mlp`.
- LRD's default learning rate is now 3e-4 instead of 1e-3, for 10% lower perplexity.
- 1B+ students fit on one GPU: the restriction no longer keeps float32 copies of a bf16 teacher for the backward pass.
- Zero embedding rows stay frozen. Llama-160M's BOS row is all zero, and training on it could send a 1e34 gradient through RMSNorm.
- Attention capacity tools from the capacity study: shared-query attention routes and a prefix copy route ([docs/capacity.md](docs/capacity.md)).

</details>

## Reproduce

```bash
python -m pytest                        # CPU only, no downloads
python examples/learned_restriction.py  # LRD on a tiny Llama, CPU
```

Every run behind these numbers, with its script and Anyscale job command, is in [docs/capacity_audit.md](docs/capacity_audit.md); result summaries are in [docs/results/](docs/results/). Earlier audits that revised past headlines: [docs/init_findings.md](docs/init_findings.md) and [§9 of the LRD write-up](docs/learned_restriction.md).

## License

MIT.
