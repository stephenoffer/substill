# substill, explained from scratch

*A plain-language walkthrough for readers new to model compression and knowledge
distillation. It assumes no background. For the method in depth, see
[concepts](concepts.md); for the numbers and their controls, see
[benchmarks](benchmarks.md).*

## The problem

Modern neural networks are big and expensive to run. A 3-billion-parameter language model
needs a lot of memory and energy for every single prediction, and often you want something
smaller that behaves almost the same: cheap enough to serve at high traffic, or small
enough to fit on a phone, while staying nearly as accurate.

The usual framing calls the big model the **teacher** and the small one the **student**.
Building a good student is what *model compression* and *knowledge distillation* are for.
`substill` is a particular way of doing it. Here is the whole method in one picture; the rest
of this page explains each step.

```{image} assets/substill.gif
:class: only-light
:alt: Four steps: measure the directions the original model uses, build a smaller model from its weights, train it to copy the original, export a plain PyTorch model
```

```{image} assets/substill-dark.gif
:class: only-dark
:alt: Four steps: measure the directions the original model uses, build a smaller model from its weights, train it to copy the original, export a plain PyTorch model
```

## The insight: a trained network doesn't use all of itself

Everything rests on one observation.

Take a layer in a trained network with, say, 768 "channels". Think of them as 768 dials
the layer can turn. You might assume all 768 carry independent, useful information. They
don't. Once the network is trained, the activations that layer actually produces tend to
live in a much *smaller* space. Perhaps only 200 of those 768 directions carry real
signal; the rest are close to redundant. The layer has 768 dials, but it effectively turns
about 200 knobs.

> **An analogy.** Picture a 768-piece orchestra in which, for the music actually being
> played, only about 200 instruments ever play a distinct part. The other 568 just double
> notes already covered. Send most of them home and the sound barely changes.

That smaller, genuinely-used space is the **activation subspace**. The whole strategy is
to find the subspace the teacher actually uses, and build the student to live in exactly
that space, instead of compressing blindly channel by channel.

Finding a starting point is not exotic. Run a little representative data through the frozen
teacher, watch the activations, and take the directions that carry the most of them (PCA).
You choose how many to keep with one setting, the width ratio, and the student keeps whole
attention heads.

## Idea one: restrict the teacher instead of rebuilding it

Most compression methods pick which channels to keep, then *refit* the remaining weights,
either training them from random initialization or regressing them against the teacher's
activations. Both run into the same wall: the pieces you kept were tuned to work alongside
the pieces you threw away.

`substill` does something different. It doesn't fit new weights at all. Given a basis `V`
for the subspace worth keeping, it *restricts* the teacher's weight matrices onto that
subspace. A weight that maps the stream to itself becomes

```
W_s = Vᵀ W V
```

while attention heads and FFN units are kept or dropped whole, not rotated.

This is not a new matrix fitted to data. It is the teacher's own weights, viewed in fewer
coordinates, and every layer uses the *same* `V`, so all the layers still share one stream.
The starting student is an approximation of the teacher, not a copy: whatever a layer writes
outside the kept subspace is lost before the next layer reads it. Training then closes the
gap.

> **An analogy.** Rather than copying a painting onto a blank canvas, you start from a
> photograph of the original and touch up the details. You begin most of the way there.

The principle in one line, for this basis: **restrict the teacher's operator; don't refit
it.** (The pruning tools, which cut individual weights or units, do refit what remains;
that is a different step.)

## Idea two: don't guess the subspace, learn it

That leaves the real question. *Which* subspace should you keep?

Every prior method answers it up front, with a frozen rule: take the highest-variance
directions, or the ones with the best influence score, or the ones that minimize
reconstruction error. Each of those is a *surrogate*. It optimizes a proxy for the
student's quality rather than the quality itself, and then never revisits the choice.

`substill`'s central move is to stop guessing and **train `V` directly against the
distillation loss, through the whole network**. The basis becomes a parameter. It lives on
the Stiefel manifold (the set of valid orthonormal frames), and a Riemannian optimizer
rotates it, keeping it a legal basis at every step while gradient descent steers it toward
the subspace that genuinely minimizes the loss.

This finds things a frozen rule cannot. Consider a direction that contributes almost
nothing to the output on its own, but that layer 3 needs in order to compute what layer 9
eventually writes. A frozen, output-linearized criterion scores it as unimportant and
discards it. Training through the network keeps it.

That method is **Learned Restriction Distillation (LRD)**, and it is what `substill`
recommends you use.

## What the numbers say

Compress Llama-160M about 3× and measure WikiText-2 perplexity, where lower is better:

```{image} assets/results_llm.png
:class: only-light
:alt: Perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three seeds each
```

```{image} assets/results_llm-dark.png
:class: only-dark
:alt: Perplexity 83.2 for substill against 86.5 for prune-then-distill after 2,048 steps, and 61.1 against 63.6 after 8,192 steps, three seeds each
```

Against the usual recipe (keep the channels that carry the most energy, then distill), LRD
reaches lower perplexity at the same number of training steps, and every one of its three
seeds beats every baseline seed.

Fixed-formula methods such as SliceGPT choose the subspace once, before training. To measure
what learning it is worth, run LRD's training twice, once as usual and once with `V` frozen at
its starting PCA basis. Everything else is the same, and each run picks its learning rate on
held-out text:

```{image} assets/results_v.png
:class: only-light
:alt: Perplexity after 2,000 steps on Llama-160M shrunk 3x: 71.9 with the subspace fixed, 70.2 with it trained, three runs each
```

```{image} assets/results_v-dark.png
:class: only-dark
:alt: Perplexity after 2,000 steps on Llama-160M shrunk 3x: 71.9 with the subspace fixed, 70.2 with it trained, three runs each
```

The only difference between the two is whether `V` may rotate, and rotating it is worth
2.4% of perplexity (95% interval 2.0–2.7%), in all three runs and in the same time.

An earlier version of this page quoted a 6.8% margin that grew with model size. Neither
survived. An audit found bugs that hurt the frozen baseline more than LRD, which cut the
margin to 5.0%, and withdrew the scaling claim because the larger runs were too noisy to show
a trend. That 5.0% also compared whole recipes: the frozen arms trained without LRD's
consistency loss and optimizer. The comparison above holds everything but `V` fixed. The
[benchmarks](benchmarks.md) page has the full tables, along with the controls and the
commands to reproduce them.

## Does it work outside language models?

**On a robot policy, yes.** SmolVLA is a 450M-parameter vision-language-action model: it
looks at camera images and an instruction, and outputs arm movements. Over half of its
parameters sit in MLP layers, and the simplest tool in `substill` shrinks them. Score each hidden unit by how
much output it writes, keep the top half, refit the layer's output weights so the kept units
cover for the dropped ones, then distill against the original:

```{image} assets/mlp_narrowing.gif
:class: only-light
:alt: Four steps: score hidden units by output energy, keep the top half, refit the output weights (action error 0.409 to 0.032), recover by distillation (0.019)
```

```{image} assets/mlp_narrowing-dark.gif
:class: only-dark
:alt: Four steps: score hidden units by output energy, keep the top half, refit the output weights (action error 0.409 to 0.032), recover by distillation (0.019)
```

The result is 39% smaller and 25.5% faster on a CPU:

```{image} assets/results_vla.png
:class: only-light
:alt: SmolVLA parameters down 38.6%, CPU latency down 25.5%, GPU latency down 5.0%; action error to the full policy 0.409 cut only, 0.032 with refit, 0.065 random cut and distill, 0.019 substill
```

```{image} assets/results_vla-dark.png
:class: only-dark
:alt: SmolVLA parameters down 38.6%, CPU latency down 25.5%, GPU latency down 5.0%; action error to the full policy 0.409 cut only, 0.032 with refit, 0.065 random cut and distill, 0.019 substill
```

For scale, here is how it compares in size with other open robot policies. The compressed
model was only compared against SmolVLA itself, not against these:

```{image} assets/vla_sizes.png
:class: only-light
:alt: Parameters of open robot policies: OpenVLA 7.0B, pi0 3.3B, SmolVLA 450M, SmolVLA with substill 276M
```

```{image} assets/vla_sizes-dark.png
:class: only-dark
:alt: Parameters of open robot policies: OpenVLA 7.0B, pi0 3.3B, SmolVLA 450M, SmolVLA with substill 276M
```

Its actions stay close to the full policy's: the remaining error is about 1% of the full
policy's own error against human demonstrations. That is measured offline on 30 held-out
episodes of one task. Whether a robot running it succeeds as often has not been tested.

**On a ConvNet, partly**, and the way it fails is informative.

Restriction depends on the network having a *rotation-equivariant* residual stream. That
is true of RMSNorm transformer decoders such as Llama and Mistral. It is not true of a
ReLU convolutional network, where only channel *selection* commutes with the
nonlinearity, not rotation.

So on a ResNet-50, you can still keep the teacher's highest-variance channels and absorb
its weights into them, and that works: it beats random initialization by around 2 points of
accuracy on CIFAR-10. But you cannot *rotate* the subspace, and choosing the channels against
the distillation loss does no better than plain selection there; it finishes slightly below
random initialization.

Because the rotation has no analogue in a ReLU network, this result doesn't tell us where the
transformer gain comes from. It only shows that starting from the teacher's channels helps a
CNN too.

## What we know, and what we don't

This project has retracted its own headline before, and it's worth being direct about
that. An earlier method here (FSD/CPSD) reported large gains that did not survive
re-measurement: once compute was matched and the baseline's learning rate was tuned, the
advantage went away. The audit also turned up a bug in our own pipeline that had been
silently feeding every one of those students a truncated, unprofiled basis.

LRD is the method that came through that process intact, and the numbers above are stated
with the controls that isolate the win. The full account, including the bugs we found in
our own baselines, is in the [re-measurement audit](init_findings.md). Read it before
citing any number from this project.

What remains open: LRD's quality is established on a 160M-parameter Llama, on WikiText-2, at
short training budgets. A 1B student trains on one GPU but has not been trained to
convergence, and the robot results are offline. A decisive head-to-head against published
state-of-the-art on a large model, at a full training budget, is the next milestone rather
than a finished claim.

## Where to go next

To run it, the [user guide](guide.md) covers the one-call API, the configuration options,
and the vision path. To understand it properly, [concepts](concepts.md) gives the
restriction principle in depth. To check the evidence, start with the
[benchmarks](benchmarks.md), then the full [LRD study](learned_restriction.md) and the
[audit](init_findings.md).
