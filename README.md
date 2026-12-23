<h1 align="center">substill</h1>

<p align="center"><b>Smaller LLMs and robot policies that still behave like the originals.</b></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/substill-dark.gif">
    <img src="docs/assets/substill.gif" width="820"
         alt="Four steps: profile the teacher's activations, restrict its weights to that subspace, train the subspace, fold it into a plain smaller model">
  </picture>
</p>

<p align="center">
  <b>39% smaller</b> robot policy &nbsp;·&nbsp; <b>25.5% faster</b> on CPU &nbsp;·&nbsp; LLM students that beat prune-then-distill on <b>every seed</b>
</p>

Shrinking a model usually means deleting parts of it and hoping training repairs the damage. Substill starts the small model (the *student*) as the big one (the *teacher*): the same weights, seen through only the directions the teacher actually uses. Then it keeps adjusting those directions while the student learns to copy the teacher. At the end you get an ordinary PyTorch model, with nothing extra to run.

## Results

### A robot policy, 39% smaller

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results_vla-dark.png">
  <img src="docs/assets/results_vla.png" width="900"
       alt="SmolVLA: parameters down 38.6% (276M of 450M), CPU latency down 25.5% (2.15 s vs 2.89 s), GPU latency down 5.0%. Action error to the full policy: cut only 0.409, cut and refit 0.032, random cut and distill 0.065, substill 0.019">
</picture>

[SmolVLA](https://huggingface.co/lerobot/smolvla_base) cut to 276M parameters, scored on 30 held-out SO-100 pick-and-place episodes. Halving every MLP on its own leaves a large error (0.409). Refitting each layer's output weights fixes most of that before any training (0.032), and distillation finishes the job (0.019). That is about 1% of the policy's own error against human demonstrations. Picking the units at random instead of by output energy ends 3.4× worse.

### An LLM, 3× smaller

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results_llm-dark.png">
  <img src="docs/assets/results_llm.png" width="900"
       alt="Llama-160M compressed to 53M: perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three seeds each">
</picture>

Same student size, same data, three seeds each: substill reaches lower perplexity than pruning and then distilling, and every one of its seeds beats every baseline seed. Learning the directions also beats freezing them after an SVD, by 2.7% [2.4, 3.1] with both tuned. Each step costs about 1.8× as much, so at equal wall-clock time the baseline is still ahead.

## Quickstart

```bash
pip install "substill[llm] @ git+https://github.com/stephenoffer/substill"
```

### Compress an LLM

Llama-family models (Llama, Mistral), including grouped-query attention and tied embeddings:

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

### Narrow the MLPs of any model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mlp_narrowing-dark.gif">
  <img src="docs/assets/mlp_narrowing.gif" width="820"
       alt="Four steps: score hidden units by output energy, keep the top half, refit the output weights (action error 0.409 to 0.032), recover by distillation (0.019)">
</picture>

This is how SmolVLA got smaller. It works on gated (`gate_proj`/`up_proj`/`down_proj`) and plain (`fc1`/`fc2`) MLPs:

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

1. **Profile.** Run calibration data through the teacher and find the directions `V` its activations actually use.
2. **Restrict.** Project every weight onto them, `W_s = Vᵀ W V`. The student starts as the teacher seen through fewer dimensions, so its layers still fit together.
3. **Train.** Learn `V` on the Stiefel manifold, so it stays orthonormal, together with the student's weights, against the teacher's outputs.
4. **Fold.** Multiply `V` into the weights. What's left is a standard model.

New to compression? The [plain-language explainer](docs/explainer.md) assumes no background. The full method, controls and ablations are in [docs/learned_restriction.md](docs/learned_restriction.md).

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
python scripts/make_figures.py          # redraw every figure from docs/results/
```

Every run behind these numbers, with its script and Anyscale job command, is in [docs/capacity_audit.md](docs/capacity_audit.md); result summaries are in [docs/results/](docs/results/). Earlier audits that revised past headlines: [docs/init_findings.md](docs/init_findings.md) and [§9 of the LRD write-up](docs/learned_restriction.md).

## License

MIT.
