<h1 align="center">substill</h1>

<p align="center">
  <b>Make AI models smaller, faster and cheaper to run, without starting over.</b><br>
  For LLMs and robot policies, in a few lines of PyTorch.
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/substill-dark.gif">
    <img src="docs/assets/substill.gif" width="820"
         alt="Four steps: measure the directions the original model uses, build a smaller model from its weights, train it to copy the original, export a plain PyTorch model">
  </picture>
</p>

<p align="center">
  <b>39% smaller</b> robot policy &nbsp;·&nbsp; <b>25% faster</b> on CPU &nbsp;·&nbsp; beats prune-and-distill on <b>every run</b>
</p>

## Why substill

Big models are expensive to serve, slow to respond, and too heavy for robots, laptops and edge devices. The usual fix is to cut a model down and retrain it to win back what was lost. That retraining is slow, and the smaller model usually ends up noticeably worse.

Substill builds the small model from the big model's own weights, keeping only the directions the big model actually uses. The small model starts from what the big one already learned, then trains to copy it. You get back an ordinary PyTorch model.

- **Cheaper to serve.** Fewer parameters means less memory and less compute per request.
- **Faster on modest hardware.** The compressed robot policy responds 25.5% faster on a CPU.
- **Nothing new to deploy.** The output is a standard PyTorch model. An LLM comes back as the same Hugging Face class you put in: a Llama teacher gives a `LlamaForCausalLM`, a Mistral teacher a `MistralForCausalLM`.
- **A few lines of code.** One call for Llama-family LLMs, four for the MLPs of any transformer.

## Results

### Robot policies: SmolVLA, 39% smaller

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results_vla-dark.png">
  <img src="docs/assets/results_vla.png" width="900"
       alt="SmolVLA: model size down 38.6% (276M of 450M), CPU response time down 25.5%, GPU down 5.0%. Difference from the original's actions: cut in half 0.409, cut and refit 0.032, random cut and train 0.065, substill 0.019">
</picture>

[SmolVLA](https://huggingface.co/lerobot/smolvla_base) is Hugging Face's open robot-arm policy. Substill cut it from 450M to 276M parameters. On 30 recorded pick-and-place episodes, the smaller policy's actions differ from the original's by 0.019, about 1% of the original's own error against human demonstrations. Just cutting, with no refit or training, leaves it 21× further off. Cutting at random and skipping the refit leaves it 3.4× further off, even after the same training.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/vla_sizes-dark.png">
  <img src="docs/assets/vla_sizes.png" width="900"
       alt="Parameters of open robot policies: OpenVLA 7.0B, pi0 3.3B, SmolVLA 450M, SmolVLA with substill 276M">
</picture>

### LLMs: a better small model from the same training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results_llm-dark.png">
  <img src="docs/assets/results_llm.png" width="900"
       alt="Llama-160M shrunk to 53M: perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three runs each">
</picture>

Shrink Llama-160M 3× and train both ways on the same data: substill's model scores better than the usual prune-then-distill approach on every run, after short and longer training alike.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results_svd-dark.png">
  <img src="docs/assets/results_svd.png" width="900"
       alt="Perplexity after distillation: activation SVD 74.96, AIR 75.00, SVD-LLM 74.97, substill 71.25">
</picture>

It also beats the way SVD-based compression methods (LASER, ASVD, AIR, SVD-LLM) choose what to keep, with each rule rebuilt inside the same pipeline and trained identically. Those methods pick directions with a fixed rule. Every fixed rule ties with the others, and learning the directions beats them all.

## Get started

```bash
pip install "substill[llm] @ git+https://github.com/stephenoffer/substill"
```

**Shrink an LLM** (Llama, Mistral, including grouped-query attention and tied embeddings):

```python
import substill
from transformers import AutoModelForCausalLM

teacher = AutoModelForCausalLM.from_pretrained("JackFram/llama-160m")
result = substill.learned_restriction_distill(
    teacher, train_loader,  # any iterable of {"input_ids": ...} batches
    config=substill.LRDConfig.for_ratio(teacher, width_ratio=0.5, steps=2000),
)
student = result.student  # a regular, half-width model of the teacher's class
```

**Shrink the MLPs of any model.** This is how SmolVLA got smaller:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/mlp_narrowing-dark.gif">
  <img src="docs/assets/mlp_narrowing.gif" width="820"
       alt="Four steps: score each neuron by its contribution, keep the top half, refit the output weights (difference from the original 0.409 to 0.032), train to copy the original (0.019)">
</picture>

```python
mlps = [layer.mlp for layer in model.model.layers]
with substill.GramRecorder([m.down_proj for m in mlps]) as rec:
    for batch in calibration_batches:
        model(**batch)

for m, gram in zip(mlps, rec.gram):
    keep = substill.energy_units(gram, m.down_proj.weight, keep=m.down_proj.in_features // 2)
    weight = substill.refit_writer(gram, m.down_proj.weight, keep)
    substill.narrow_mlp(m, keep, writer_weight=weight)

model.config.intermediate_size = mlps[0].down_proj.in_features  # save_pretrained now reloads
```

Then train the smaller model to copy the original. The full SmolVLA recipe is [one script](scripts/capacity/vla_compress.py). New to all this? The [plain-language explainer](docs/explainer.md) assumes no background.

## For researchers

- **Learn the subspace, don't pick it.** The student is the teacher restricted to a subspace, `W_s = Vᵀ W V`. Substill trains `V` on the Stiefel manifold, together with a free residual, against the distillation loss through the whole network. Fixed rules for choosing `V` (activation SVD, AIR, SVD-LLM) all land in a dead heat; training it beats every one ([write-up](docs/learned_restriction.md)).
- **Distilling flow-matching robot policies.** For SmolVLA, distill in two stages: first the vision-language model on the teacher's key/value cache, then the action expert on the teacher's denoising velocity along its own trajectories. Training both at once was unstable in our runs. Four antithetic noise draws per frame beat one, by 13% [8, 18].
- **A closed-form head start.** Ranking MLP neurons by output energy and refitting the output projection by ridge regression cuts action error 13× before a single gradient step.
- **Tools for probing what a student lost.** Shared-query attention routes and a prefix copy route measure capacity a distilled model is missing ([docs/capacity.md](docs/capacity.md)).

The robot and prune-then-distill results come with their scripts, Anyscale job commands, per-run results and paired bootstrap intervals in the [capacity audit](docs/capacity_audit.md). The SVD comparison is in the [LRD write-up](docs/learned_restriction.md), and the model sizes are from the [OpenVLA](https://arxiv.org/abs/2406.09246), [π0](https://arxiv.org/abs/2410.24164) and [SmolVLA](https://arxiv.org/abs/2506.01844) papers.

## Where it stands

- Robot results come from recorded episodes of one task. Task success on a robot or in simulation is not measured yet.
- LLM quality is measured at 160M parameters. A 1.05B student of H2O Danube3-4B already trains on a single L40S GPU, but hasn't had a full-length training run.
- Each training step takes about 1.8× as long as prune-then-distill's.
- With both sides' learning rates tuned, learning the subspace beats freezing it by 2.7% [2.4, 3.1]. The SVD comparison above predates that tuning.

<details>
<summary><b>New in 0.5</b></summary>

- MLP narrowing with a refitted output projection: `GramRecorder`, `energy_units`, `refit_writer`, `narrow_mlp`.
- LRD's default learning rate is now 3e-4 instead of 1e-3, for 10% lower perplexity.
- 1B+ students fit on one GPU: the restriction no longer keeps float32 copies of a bf16 teacher for the backward pass.
- Zero embedding rows stay frozen. Llama-160M's BOS row is all zero, and training on it could send a 1e34 gradient through RMSNorm.
- Attention capacity tools from the capacity study: shared-query attention routes and a prefix copy route.

</details>

## Reproduce

```bash
python -m pytest                        # CPU only, no downloads
python examples/learned_restriction.py  # shrink a tiny Llama on CPU
python scripts/make_figures.py          # redraw every figure from docs/results/
```

## License

MIT.
