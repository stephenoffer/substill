<h1 align="center">substill</h1>

<p align="center">
  <b>Every model carries dead weight. Substill finds it and cuts it out.</b><br>
  Shrink LLMs, vision models and robot policies in a few lines of PyTorch, and get an ordinary PyTorch model back.
</p>

<p align="center">
  <a href="https://github.com/stephenoffer/substill/actions/workflows/tests.yml"><img src="https://github.com/stephenoffer/substill/actions/workflows/tests.yml/badge.svg" alt="Test status"></a>
  <a href="https://stephenoffer.github.io/substill/"><img src="https://img.shields.io/badge/docs-online-2a78d6" alt="Documentation"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-2a78d6" alt="Python 3.10 or newer">
  <a href="https://github.com/stephenoffer/substill/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-2a78d6" alt="MIT license"></a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/substill-dark.gif">
    <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/substill.gif" width="820"
         alt="Four steps: measure the directions the original model uses, build a smaller model from its weights, train it to copy the original, export a plain PyTorch model">
  </picture>
</p>

<table align="center">
  <tr>
    <td align="center"><h3>39% smaller<br>25.5% faster</h3>SmolVLA robot policy,<br>450M → 276M parameters, CPU</td>
    <td align="center"><h3>14 of 14 LLMs</h3>beat magnitude pruning<br>with half the weights zeroed</td>
    <td align="center"><h3>15 wins in 15 runs</h3>against prune-then-distill,<br>Llama-160M, equal steps or GPU time</td>
    <td align="center"><h3>98% at ⅔ the size</h3>ViT-L/16 on ImageNetV2,<br>29 minutes of distillation</td>
  </tr>
</table>

Your model is bigger than it needs to be. In SmolVLA, 12% of the parameters never affect an action. In each of the fourteen LLMs we tested, 8–34% of the weights can be zeroed with no training while benchmark quality stays within 1%.

The usual way to shrink a model cuts in a fixed place, then spends a long training run winning back what it lost. Substill measures where the model is idle, cuts there, repairs what remains, and trains the small model to copy the big one. A Llama goes in and a smaller `LlamaForCausalLM` comes out. No custom layers, no special runtime.

We audit our own numbers and [publish the corrections](https://stephenoffer.github.io/substill/benchmarks.html), including the ones that made us look worse.

## Quickstart

```bash
pip install "substill[llm] @ git+https://github.com/stephenoffer/substill"
```

Halve the width of a Llama, which makes it 3× smaller:

```python
import logging

import substill
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig()
logging.getLogger("substill").setLevel(logging.INFO)  # show training progress

name = "JackFram/llama-160m"
teacher = AutoModelForCausalLM.from_pretrained(name)  # add .to("cuda") to train on a GPU
tokenizer = AutoTokenizer.from_pretrained(name)

text = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")["text"]
ids = tokenizer("".join(text), return_tensors="pt").input_ids[0]
rows = ids[: len(ids) // 128 * 128].view(-1, 128)
train_loader = DataLoader([{"input_ids": row} for row in rows], batch_size=4)

config = substill.LRDConfig.for_ratio(teacher, width_ratio=0.5, steps=2000, log_every=100)
student = substill.learned_restriction_distill(teacher, train_loader, config=config).student

student.save_pretrained("llama-53m")  # loads with plain transformers, no substill needed
```

No GPU or download handy? Clone the repository and run `python examples/learned_restriction.py`. It shrinks a tiny Llama on your CPU in seconds.

## Pick your tool

| You have | Use | Measured on |
|---|---|---|
| Any network built from linear, convolutional, attention, recurrent or expert layers | [`substill.prune`, `substill.prune_while_distilling`](https://stephenoffer.github.io/substill/guide.html#any-network-prune-then-prune-while-distilling) | Ahead of magnitude pruning on CNNs, vision transformers, a text classifier, a mixture of experts and Mamba |
| A Llama or Mistral LLM | [`learned_restriction_distill`](https://stephenoffer.github.io/substill/guide.html) | Llama-160M, 3× smaller |
| Another transformer, such as a robot policy | [`shrink_mlps`](#shrink-the-mlps-of-another-transformer) | SmolVLA, 39% smaller |
| A ResNet classifier | [`substill.vision`](https://stephenoffer.github.io/substill/guide.html) | ResNet-50 on CIFAR-10, about 2 points better than random init |

## Results

### How much of a popular model is junk?

We cut 23 open models: fourteen LLMs up to 14B parameters, seven image classifiers and two robot policies. In each MLP, substill deletes the hidden units that write the least and refits the output weights. Then we score the model on held-out data before any training.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/junk_oneshot-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/junk_oneshot.png" width="900"
       alt="Quality kept with half of every MLP deleted and no retraining: ViT-L 95%, ViT-B 89%, CLIP ViT-B 85%, Swin-B 84%, ConvNeXt-B 83%, DeiT-B 81%, OLMo-2-7B 67%, the other LLMs 46-61%, ResNet-50 26%">
</picture>

The image transformers keep 81–95% of their accuracy with half of every MLP gone. Delete a third of ViT-L/16, distill for 29 minutes on one GPU, and it keeps 98% of its ImageNetV2 accuracy. LLMs use their units, so in them the junk sits in single weights. Zero half of every weight with no training and substill keeps 77–95% of quality on all fourteen; magnitude pruning keeps 30–88%. Qwen2.5-7B keeps 95% where magnitude leaves it 30%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/junk_weights-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/junk_weights.png" width="900"
       alt="Half of every weight zeroed with no training, fourteen LLMs: substill keeps 77 to 95 percent of quality, magnitude pruning 30 to 88 percent">
</picture>

Every run, control and caveat, including what random deletion does to the same models: [How much of a popular model is junk?](https://stephenoffer.github.io/substill/junk.html)

### Robot policies: SmolVLA, 39% smaller

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_vla-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_vla.png" width="900"
       alt="SmolVLA: model size down 38.6% (276M of 450M), CPU response time down 25.5%, GPU down 5.0%. Difference from the original's actions: cut in half 0.409, cut and refit 0.032, random cut and train 0.065, substill 0.019">
</picture>

[SmolVLA](https://huggingface.co/lerobot/smolvla_base) is Hugging Face's open robot-arm policy. On 30 held-out pick-and-place episodes, the smaller policy's actions differ from the original's by a mean squared 0.019. That is about 1% of the original's own error against human demonstrations. Cut the same layers without the refit and training, and the difference is 21× larger.

### LLMs: a better small model from the same training

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_llm-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_llm.png" width="900"
       alt="Llama-160M shrunk to 53M: perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three runs each">
</picture>

Shrink Llama-160M 3× and train both ways on the same data for the same number of steps. Substill ends with lower perplexity than prune-then-distill in all six runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_v-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_v.png" width="900"
       alt="Perplexity after 2,000 steps on Llama-160M shrunk 3x: 71.9 with the subspace fixed, 70.2 with it trained, three runs each">
</picture>

Methods like SliceGPT pick the subspace to keep once, with a fixed formula. Substill learns it during training. Run the same training both ways, with the subspace fixed at its starting point or learned, and learning it gives 2.3% lower perplexity in all three runs, in the same time. Each arm's learning rate was chosen on held-out text.

### Any network, one call

```python
import substill

report = substill.prune(model, calibration_batches, sparsity=0.5)  # in place, no training

# or, starting from the unpruned model: a pruned copy, distilled from the original
student = substill.prune_while_distilling(
    model, calibration_batches, train_batches, sparsity=0.7, steps=3000, lr=1e-5, loss=loss
).student
```

Zero half of every weight matrix this way, with no training and the output head left dense, and every network we tried keeps more than it does under magnitude pruning. ResNet-50 keeps 96% of its ImageNetV2 accuracy against 55%, and the state-space model Mamba-790m 82% of its benchmark quality against 24%.

To remove more from a language model, `prune_while_distilling` gives each matrix its own share and cuts the last 20 points during distillation. At 70% of decoder weights and 3,000 steps, Qwen2.5-0.5B keeps 65.1% of its quality on average over three runs. Pruning once and then distilling keeps 58.6% (two runs). The [guide](https://stephenoffer.github.io/substill/guide.html#any-network-prune-then-prune-while-distilling) has the other networks, the 2:4 pattern and Llama-3.2-1B.

## How it compares

| Method | How it works | Substill |
|---|---|---|
| Minitron | Prune, then distill | **Lower perplexity in every run**: 6 of 6 at equal steps, 9 of 9 at equal GPU time |
| Magnitude pruning | Zero the smallest weights | **Better on all 14 LLMs** with half the weights zeroed and no training |
| SliceGPT, AIR | Keep the directions a fixed formula picks | **2.3% lower perplexity** than the same training with the subspace fixed, in 3 of 3 runs at equal time; 5% lower than PCA and AIR-style subspaces trained with plain distillation, in 6 of 6 runs at earlier settings |
| Sheared LLaMA, LLM-Pruner | Prune heads, neurons or layers, then retrain | Learns which directions to keep while it trains |
| MiniLLM, GKD, DistiLLM | Better losses for a small model you already have | Builds the small model from the big one's weights, and can train with MiniLLM's or DistiLLM's divergence |

Several of these leave you something special to load: factored SVD layers, SliceGPT's extra residual matrices, LLM-Pruner's `torch.load`-only checkpoints. A substill student loads with plain `from_pretrained`. None of them has been shown on a robot policy. [Full comparison →](https://stephenoffer.github.io/substill/comparison.html)

## Shrink the MLPs of another transformer

This is how SmolVLA got smaller. Rank each MLP's neurons, keep the best half, and refit the output weights so the survivors cover for the rest. The refit alone cuts the error 13× before any training.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/mlp_narrowing-dark.gif">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/mlp_narrowing.gif" width="820"
       alt="Four steps: score each neuron by its contribution, keep the top half, refit the output weights (difference from the original 0.409 to 0.032), train to copy the original (0.019)">
</picture>

```python
report = substill.shrink_mlps(model, calibration_batches, keep=0.5)  # in place
```

Then train the smaller model to copy the original. `shrink_mlps` handles gated and plain MLPs and picks neurons the way that measured best for the model's kind. The published SmolVLA policy ranked them by output energy (`select="energy"`). On a robot policy the default now picks by the error left after the refit, which on SmolVLA leaves 32–45% less action error on held-out frames before training. The [guide](https://stephenoffer.github.io/substill/guide.html#mlp-narrowing-any-transformer) covers the settings and the steps one at a time.

## How it works

The small model is the big one restricted to a subspace of its residual stream: weights that read the stream get `V` on their input side and weights that write to it get `Vᵀ` on their output side, so a square one becomes `Vᵀ W V`, the teacher's own matrix seen through fewer coordinates. Attention heads and MLP units are kept or dropped whole. Fixed-formula methods such as SliceGPT choose `V` once. Substill trains `V` against the distillation loss through the whole network, along with a free correction to each weight. We call this Learned Restriction Distillation (LRD).

| Read | For |
|---|---|
| [Explainer](https://stephenoffer.github.io/substill/explainer.html) | The idea in plain language, no background needed |
| [User guide](https://stephenoffer.github.io/substill/guide.html) | Configuration, phases and the vision tools |
| [Concepts](https://stephenoffer.github.io/substill/concepts.html) | Why restricting beats refitting |
| [Comparison](https://stephenoffer.github.io/substill/comparison.html) | Substill against eleven other methods |
| [Benchmarks](https://stephenoffer.github.io/substill/benchmarks.html) | Every number, with its controls |
| [LRD study](https://stephenoffer.github.io/substill/learned_restriction.html) and [capacity audit](https://stephenoffer.github.io/substill/capacity_audit.html) | Full experiments, intervals and what we got wrong |

## What's next

The SmolVLA results are offline, on recorded episodes of one task; nobody has measured task success on a robot or in simulation. LRD's gains are measured at 160M parameters. A 1.05B student of a 4B teacher trains on a single L40S GPU but hasn't had a full-length run.

Have a robot, a simulator or a larger teacher? Those are the results we want most. [Open an issue](https://github.com/stephenoffer/substill/issues) and tell us what you find.

## Develop

```bash
git clone https://github.com/stephenoffer/substill && cd substill
pip install -e ".[dev]"
python -m pytest                        # CPU only, no downloads
ruff check . && ruff format --check .   # what CI runs
```

[`scripts/`](https://github.com/stephenoffer/substill/tree/main/scripts) maps each published number to the script behind it; the SmolVLA and prune-then-distill runs also need an external experiment kit, described there. Release notes are in the [changelog](https://github.com/stephenoffer/substill/blob/main/CHANGELOG.md).

## License

[MIT](https://github.com/stephenoffer/substill/blob/main/LICENSE)
