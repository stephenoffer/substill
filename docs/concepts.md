# How it works

This page explains the idea behind `substill` in depth. For a gentler introduction that
assumes no background, read the [explainer](explainer.md) first. For the code, see the
[user guide](guide.md).

```{image} assets/substill.gif
:class: only-light
:alt: Four steps: measure the directions the original model uses, build a smaller model from its weights, train it to copy the original, export a plain PyTorch model
```

```{image} assets/substill-dark.gif
:class: only-dark
:alt: Four steps: measure the directions the original model uses, build a smaller model from its weights, train it to copy the original, export a plain PyTorch model
```

## The problem with cutting channels

A trained network has far more dimensions than it actually uses. The obvious ways to
shrink it, dropping the "least important" channels or factoring each weight matrix with
SVD, run into a stubborn wall: **the pieces you keep were tuned to work alongside the
pieces you threw away.**

Refit them to compensate and you get a model that reproduces the teacher's activations on
your calibration set, but has quietly *replaced* the teacher's computation with a
regression fit. That replacement does not survive further training.

`substill` takes the opposite stance.

## Restrict, don't refit

The core object is the teacher's **activation subspace**, the low-dimensional space its
residual stream actually occupies. Given an orthonormal basis `V` for a `k`-dimensional
subspace of the `d`-dimensional stream, `substill` builds the student by *restricting*
the teacher's weights onto it. Every weight that reads the residual stream is multiplied by
`V` on its input side, and every weight that writes to it by `Vᵀ` on its output side. For a
square residual-to-residual map that is

```
W_s = Vᵀ W_T V
```

Attention heads and FFN units are not rotated: the student keeps a subset of the teacher's
heads and units, so `q/k/v` keep teacher rows (`W[rows] V`) and `gate/up` keep selected units
(`W[units] V`). The embedding and the output head become `W V`, and each RMSNorm becomes a
scalar gain.

This is not a new matrix fit to data. It is the teacher's own weights, viewed through fewer
coordinates, and because every layer uses the *same* `V`, the student's layers still read and
write one shared stream. At `k < d` the starting student only approximates the teacher: two
consecutive layers compose as `Vᵀ W₂ (V Vᵀ) W₁ V`, so whatever `W₁` writes outside the
subspace is lost. Distillation then trains the student from that start.

> **The principle, for the residual basis:** *restrict the teacher's operator; don't refit
> it.* Choosing the residual basis this way transferred through distillation, and a
> layerwise refit of the same student did not, on two architectures and across every ablation
> we tried; the evidence is in the [re-measurement audit](init_findings.md). This is about
> the basis LRD learns. The pruning tools do refit the weights that remain after a cut
> (`shrink_mlps`, `prune`), and there the refit is what repairs the cut.

## Learn the subspace

Which subspace should you keep?

Every prior method picks `V` up front by some frozen criterion: top-variance directions
(PCA), an influence score, reconstruction error. Each is a *surrogate*. It optimizes a
proxy for the student's quality rather than the quality itself.

`substill`'s key move is to stop guessing and **train `V` directly against the
distillation loss, through the whole network.** `V` lives on the Stiefel manifold, the
space of orthonormal frames, so a Riemannian optimizer (`StiefelAdamV`) keeps it a valid
basis at every step while gradient descent rotates it toward the subspace that actually
minimizes the KD loss.

Why does that beat a frozen criterion? Consider a direction that barely reaches the output
on its own, but that layer 3 needs in order to compute what layer 9 writes. A frozen,
output-linearized criterion scores it as unimportant. Training through the network finds
it.

Trained jointly with `V` is a zero-initialized Euclidean residual `D`, giving
`W_s = Vᵀ W_T V + D`. Because `D` starts at zero, training *begins* at the absorbed-init
student. The natural control is the same training with `V` frozen (`v_lr` near zero): it
starts from the same student, with the same losses and optimizer, and differs only in
whether `V` turns. The [benchmarks](benchmarks.md) report that comparison.

## The three phases

1. **Profile** the teacher. Fold its RMSNorm gains into the consuming linears (which
   preserves the function), measure the second moment of its residual stream, and pick the
   starting basis `V₀` (PCA by default).
2. **Fit.** Rotate `V` on the Stiefel manifold and move `D` in the ordinary directions,
   both descending the KD loss on the teacher's own logits.
3. **Fold.** Collapse `(V, D)` into a plain model of the teacher's class whose weights are
   `Vᵀ W_T V + D`. It is function-identical to the trained module, so inference carries
   **zero overhead**. Nothing custom runs at deploy time.

## What it costs

The teacher's weights are read-only, so they carry no optimizer state. With
`free_core=False` the only trainable object is the `(d, k)` matrix `V`. The default,
`free_core=True`, also trains the residuals `D`, which have the student's shapes, including
vocabulary-sized ones for the embedding and the head, so the optimizer state is about that of
an ordinary student of the same size (§9g of the [LRD write-up](learned_restriction.md) has
the counts).

The Stiefel learning rate is a normalized step. With the default trust region, `v_lr` is the
RMS angle, in radians, that `V` may turn per update of `V`, which happens every `v_every`
steps. It is an upper bound on the rotation (about 0.93 of it with the default free core),
and it means roughly the same thing on a 768-wide teacher as on a 2048-wide one, but it is
still a hyperparameter. `LRDConfig` picks a default when it is left at `0` (see §9c of the
[LRD write-up](learned_restriction.md)).

## Scope, and the vision analogue

Restriction relies on the residual stream being **rotation-equivariant**. That holds for
RMSNorm transformer decoders (Llama, Mistral), which is where the learned-rotation win
lives. A ReLU CNN has no such stream: only channel *selection* commutes with ReLU, not
rotation.

So in `substill.vision` only the selection half of the idea applies. Starting from the
teacher's highest-variance channels beats random init by about 2 points on ResNet-50 /
CIFAR-10, and choosing the channels against the KD loss does not help. The learned
*rotation* has no analogue there, so the CNN result says nothing either way about where the
transformer gain comes from. See the [benchmarks](benchmarks.md).
