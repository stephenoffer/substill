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
    <td align="center"><h3>39% smaller<br>25% faster</h3>SmolVLA robot policy,<br>450M → 276M parameters, CPU</td>
    <td align="center"><h3>14 of 14 LLMs</h3>beat magnitude pruning<br>with half the weights zeroed</td>
    <td align="center"><h3>15 wins in 15 runs</h3>against prune-then-distill,<br>Llama-160M, equal steps or GPU time</td>
    <td align="center"><h3>98% at ⅔ the size</h3>ViT-L/16 on ImageNetV2,<br>29 minutes of distillation</td>
  </tr>
</table>

Your model is bigger than it needs to be. In SmolVLA, 12% of the parameters never affect an action. In every one of the fourteen LLMs we tested, 8–34% of the weights can be zeroed with no training at all, and benchmark quality stays within 1%. The usual way to shrink a model cuts in a fixed place and spends a long training run winning back what was lost. Substill measures where the model is idle, cuts there, repairs what remains, and trains the small model to copy the big one. It starts from what the big model already knows.

- **Nothing new to deploy.** A Llama goes in and a smaller `LlamaForCausalLM` comes out. No custom layers, no special runtime.
- **One call for LLMs.** Pick a width and pass your data. Substill sizes the student, trains it and hands it back.
- **Works beyond LLMs.** The same library took a vision-language-action policy from 450M to 276M parameters.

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

No GPU or download handy? Clone the repository and run `python examples/learned_restriction.py`, which shrinks a tiny Llama on your CPU in seconds.

## Pick your tool

| You have | Use | Measured on |
|---|---|---|
| Any network built from linear, convolutional, attention, recurrent or expert layers | [`substill.prune`, `substill.prune_while_distilling`](https://stephenoffer.github.io/substill/guide.html#any-network-prune-then-prune-while-distilling) | Ahead of magnitude pruning on CNNs, vision transformers, a text classifier, a mixture of experts and Mamba |
| A Llama or Mistral LLM | [`learned_restriction_distill`](https://stephenoffer.github.io/substill/guide.html) | Llama-160M, 3× smaller |
| Another transformer, such as a robot policy | [`narrow_mlp`](#shrink-the-mlps-of-another-transformer) and its helpers | SmolVLA, 39% smaller |
| A ResNet classifier | [`substill.vision`](https://stephenoffer.github.io/substill/guide.html) | ResNet-50 on CIFAR-10, about 2 points better than random init |

## Results

### How much of a popular model is junk?

We measured it on 23 popular open models: fourteen LLMs up to 14B parameters (two of them mixture-of-experts), seven image classifiers and two robot policies, as Anyscale jobs. For each MLP, substill ranks the hidden units by the output energy they write, deletes the weakest and refits the output weights. Then we score the model on held-out data, with no training at all, and again after a short distillation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/junk_oneshot-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/junk_oneshot.png" width="900"
       alt="Quality kept with half of every MLP deleted and no retraining: ViT-L 95%, ViT-B 89%, CLIP ViT-B 85%, Swin-B 84%, ConvNeXt-B 83%, DeiT-B 81%, OLMo-2-7B 67%, the other LLMs 46-61%, ResNet-50 26%">
</picture>

- **A third of ViT-L/16 is junk.** Delete 33% of its parameters, distill for 29 minutes on one GPU, and it keeps 98% of its ImageNetV2 accuracy. ConvNeXt-B at 47% deleted keeps 95% after 18 minutes.
- **Over a fifth of SmolVLA goes with no training at all.** Delete 23% of the robot policy and its actions move by less than 1% of its own error against the human demonstrations, both measured as mean squared error. Delete half and they move by 3.6%.
- **The junk is specific weights.** Delete random units instead, without the refit, and the same models collapse: ViT-B keeps 9% of its accuracy instead of 89%, and Llama-3.1-8B's perplexity goes to 17,214 instead of 21.
- **In LLMs the junk is in single weights.** LLMs use their MLP units, heads and layers, but scored weight by weight, 8–34% of every one we tested can go with no training and quality within 1% (34% of Qwen3-8B, 29% of Mistral-7B, 25% of Phi-4-mini). Zero a third of Llama-3.2-1B this way and distill for 6,000 steps, and it keeps 96% of its quality; the usual width cut with the same training keeps 67%. The zeroed model keeps its dense shape, so it saves memory and time only with sparse kernels. Up to 15% of an LLM is vocabulary that English text never uses.
- **Substill beats magnitude pruning on all fourteen LLMs.** Zero half of every weight with no training, and substill's choice keeps 77–95% of quality where magnitude keeps 30–88%: Qwen2.5-7B keeps 95% instead of 30%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/junk_weights-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/junk_weights.png" width="900"
       alt="Half of every weight zeroed with no training, fourteen LLMs: substill keeps 77 to 95 percent of quality, magnitude pruning 30 to 88 percent">
</picture>

Every run, control and caveat: [How much of a popular model is junk?](https://stephenoffer.github.io/substill/junk.html)

### Robot policies: SmolVLA, 39% smaller

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_vla-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_vla.png" width="900"
       alt="SmolVLA: model size down 38.6% (276M of 450M), CPU response time down 25.5%, GPU down 5.0%. Difference from the original's actions: cut in half 0.409, cut and refit 0.032, random cut and train 0.065, substill 0.019">
</picture>

[SmolVLA](https://huggingface.co/lerobot/smolvla_base) is Hugging Face's open robot-arm policy. On 30 held-out pick-and-place episodes, the smaller policy's actions differ from the original's by a mean squared 0.019, about 1% of the original's own mean squared error against human demonstrations. Cut the same layers with no refit or training and the difference is 21× larger.

### LLMs: a better small model from the same training steps

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_llm-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_llm.png" width="900"
       alt="Llama-160M shrunk to 53M: perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three runs each">
</picture>

Shrink Llama-160M 3× and train both ways on the same data for the same number of steps. Substill's model has lower perplexity than prune-then-distill's in all six runs, short and long.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_svd-dark.png">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/results_svd.png" width="900"
       alt="Perplexity after distillation: activation SVD 74.96, AIR 75.00, SVD-LLM 74.97, substill 71.25">
</picture>

SVD-based compressors decide what to keep with a fixed rule. We rebuilt three of those rules inside the same pipeline and trained them identically. They tie with each other, and learning what to keep beats all three.

### Any network, one call

```python
import substill

report = substill.prune(model, calibration_batches, sparsity=0.5)  # in place, no training

# or, starting from the unpruned model: a pruned copy, distilled from the original
student = substill.prune_while_distilling(
    model, calibration_batches, train_batches, sparsity=0.7, steps=3000, lr=1e-5, loss=loss
).student
```

Zero half of every weight matrix this way, with no training and the output head and any convolutional stem left dense, and every network we tried keeps more than it does under magnitude pruning of the same matrices. ResNet-50 keeps 96% of its ImageNetV2 accuracy; magnitude pruning leaves it 55%. MobileNetV3-Large keeps 47% against 0.1%, and ViT-B/16 99.5% against 95%. DistilBERT fine-tuned on SST-2 keeps 98% of its accuracy above chance against 96%. On ARC-Easy and HellaSwag, OLMoE-1B-7B keeps 91% of its above-chance accuracy against 87%, and the state-space model Mamba-790m 82% against 24%. In the 2:4 pattern substill is ahead on all six networks that take it ([every run](experiments/anynet/README.md)).

To remove more from a language model, `prune_while_distilling` gives each matrix its own share from the loss and cuts the last 20 points during distillation. `experiments/refine` assembled that recipe by hand from the library's building blocks and measured it on two language models at 70% of decoder weights over 3,000 steps. Qwen2.5-0.5B keeps 67.0% of its quality against 58.6% for pruning once and then distilling, and Llama-3.2-1B 60.8% against 56.2% (three runs of the recipe each, two of the baseline). `prune_while_distilling` itself, run on Qwen2.5-0.5B over the same three data orders, kept 65.1% on average against the recipe's 67.0%, with the same perplexity (24.3).

## How it compares

| Method | How it works | Substill |
|---|---|---|
| Minitron | Prune, then distill | **Lower perplexity in every run**: 6 of 6 at equal training steps, 9 of 9 at equal GPU time |
| Magnitude pruning | Zero the smallest weights | **Better on all 14 LLMs** with half the weights zeroed and no training: 77–95% of quality kept against 30–88% |
| SliceGPT, ASVD, SVD-LLM, AIR | Keep directions chosen by a fixed formula | **5% lower perplexity** than every formula at the earlier settings (lr 1e-3, `V` updated every step), all six runs better; 2.7% lower than the same model with its basis frozen, both tuned at lr 3e-4 |
| Sheared LLaMA, LLM-Pruner | Prune whole structures (heads, neurons, layers), then retrain | Keeps a *learned blend* of directions, learned while it trains |
| MiniLLM, GKD, DistiLLM | Better losses for a small model you already have | Builds the small model for you from the big one's weights, and trains with reverse KL (MiniLLM's divergence) or skew KL (DistiLLM's, `kd="distillm_skl"`) |

Substill also returns a plain model of the original class. Factored SVD layers, SliceGPT's extra residual matrices and LLM-Pruner's `torch.load`-only checkpoints all need special handling; a substill student loads with plain `from_pretrained`. And none of these methods has been shown on a robot policy. [Full comparison →](https://stephenoffer.github.io/substill/comparison.html)

## Shrink the MLPs of another transformer

This is how SmolVLA got smaller: rank the neurons by the output energy they write, keep the best half, then refit the output weights so the survivors cover for the rest. The refit alone cuts the error 13× before any training. The published 39% policy used this energy selection, which `shrink_mlps` gives with `select="energy"`; on a robot policy it now chooses by the error after the refit unless told otherwise (below).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/mlp_narrowing-dark.gif">
  <img src="https://raw.githubusercontent.com/stephenoffer/substill/main/docs/assets/mlp_narrowing.gif" width="820"
       alt="Four steps: score each neuron by its contribution, keep the top half, refit the output weights (difference from the original 0.409 to 0.032), train to copy the original (0.019)">
</picture>

```python
report = substill.shrink_mlps(model, calibration_batches, keep=0.5)  # in place
```

Then train the smaller model to copy the original. A dict batch is passed by name, `model(**batch)`; a LeRobot policy takes its batch whole, so pass `forward=lambda policy, batch: policy(batch)`. It works on gated MLPs (`gate_proj`/`up_proj`/`down_proj`) and plain ones (`fc1`/`fc2`), and the steps can be run [one at a time](https://stephenoffer.github.io/substill/guide.html#mlp-narrowing-any-transformer).

How it picks the neurons depends on the model, and anything you pass wins. For a robot policy or a vision model it picks them by the error left after the refit, which on SmolVLA leaves 32–45% less action error on held-out frames before any training. For a language model it ranks them by output energy.

## How it works

The small model is the big one restricted to a subspace: every weight becomes `Vᵀ W V`, the teacher's own matrix seen through fewer coordinates. SVD-based methods choose `V` once, with a fixed rule. Substill trains `V` against the distillation loss through the whole network, along with a free correction to each weight. We call this Learned Restriction Distillation (LRD).

| Read | For |
|---|---|
| [Explainer](https://stephenoffer.github.io/substill/explainer.html) | The idea in plain language, no background needed |
| [User guide](https://stephenoffer.github.io/substill/guide.html) | Configuration, phases and the vision tools |
| [Concepts](https://stephenoffer.github.io/substill/concepts.html) | Why restricting beats refitting |
| [Comparison](https://stephenoffer.github.io/substill/comparison.html) | Substill against eleven other methods |
| [Benchmarks](https://stephenoffer.github.io/substill/benchmarks.html) | Every number, with its controls |
| [LRD study](https://stephenoffer.github.io/substill/learned_restriction.html) and [capacity audit](https://stephenoffer.github.io/substill/capacity_audit.html) | Full experiments, intervals and what we got wrong |

## What's next

- The SmolVLA results are offline, on recorded episodes of one task. Nobody has measured task success on a robot or in simulation.
- LRD's gains over prune-then-distill and the SVD rules are measured at 160M parameters. A 1.05B student of a 4B teacher trains on a single L40S GPU but hasn't had a full-length run.

Have a robot, a simulator or a larger teacher? Those are the results we want most. [Open an issue](https://github.com/stephenoffer/substill/issues) and tell us what you find.

## Develop

```bash
git clone https://github.com/stephenoffer/substill && cd substill
pip install -e ".[dev]"
python -m pytest                        # CPU only, no downloads
ruff check . && ruff format --check .   # what CI runs
```

[`scripts/`](https://github.com/stephenoffer/substill/tree/main/scripts) maps each published number to the script behind it. The SmolVLA and prune-then-distill runs also need an external experiment kit, described there. Release notes are in the [changelog](https://github.com/stephenoffer/substill/blob/main/CHANGELOG.md).

## License

[MIT](https://github.com/stephenoffer/substill/blob/main/LICENSE)
