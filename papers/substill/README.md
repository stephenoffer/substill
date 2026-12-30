# Substill: Cut Where the Network Is Idle — Every Model Hides Its Dead Weight Somewhere Different

The current paper, December 2026. It presents substill's two steps: signal analysis that scores,
deletes and refits a model at every granularity from vocabulary rows to single weights, then
distillation or Learned Restriction Distillation. The dead-weight survey of 23 popular open
models is the evidence for the first step. Retraining results: ViT-L/16 at 98% with a third
removed, SmolVLA 39% smaller, Llama-3.2-1B cut by a third weight by weight and distilled back to
96%, a share per matrix and a gradual cut that remove more from three language models, and LRD
against prune-then-distill and against its own frozen subspace. A section on the one-call API covers networks the recipe was not
built on: four CNNs, two vision transformers, a text classifier, a state-space model and a
mixture of experts. The text keeps to plain statements; the numbers are in the tables and
figures. Two columns, eleven pages: about eight and a half of text, tables and figures, then
references. It replaces the F-ASD preprint in [`../archive/`](../archive).

Every number comes from the repository's own results: [`docs/junk.md`](../../docs/junk.md) and
`docs/results/junk/`, the [capacity audit](../../docs/capacity_audit.md), the
[benchmarks](../../docs/benchmarks.md), [`experiments/refine`](../../experiments/refine/README.md)
and [`experiments/anynet`](../../experiments/anynet/README.md).

## Build

```bash
pip install matplotlib pillow
python papers/substill/figures/build.py   # redraws the figures from the README charts' code and data
cd papers/substill && tectonic main.tex   # or: latexmk -pdf main.tex
```

`figures/build.py` draws the seven figures at print size (7 pt text and up, fonts embedded) from
the same result files as the README charts, read through `scripts/make_figures.py` and
`scripts/junk/summarize.py`, and the any-network figure from `experiments/anynet/results/`.
Figure 2 is a schematic on illustrative numbers. Every arXiv identifier in `refs.bib` was
checked against the arXiv export API on 2026-12-24 (the three VLA entries on 2026-12-25, the
eleven identifiers added with the any-network section on 2026-12-27).
