# Substill: Cut Where the Network Is Idle — Every Model Hides Its Dead Weight Somewhere Different

The current paper, December 2026. It presents substill's two steps: signal analysis that scores,
deletes and refits a model at every granularity from vocabulary rows to single weights, then
distillation or Learned Restriction Distillation. The dead-weight survey of 23 popular open
models is the evidence for the first step. Retraining results: ViT-L/16 at 98% with a third
removed, SmolVLA 39% smaller, Llama-3.2-1B cut by a third weight by weight and distilled back to
96%, and LRD against prune-then-distill. Two columns, eight pages: six and a bit of text and figures,
then references. It replaces the F-ASD preprint in [`../archive/`](../archive).

Every number comes from the repository's own results: [`docs/junk.md`](../../docs/junk.md) and
`docs/results/junk/`, the [capacity audit](../../docs/capacity_audit.md) and the
[benchmarks](../../docs/benchmarks.md).

## Build

```bash
pip install matplotlib pillow
python papers/substill/figures/build.py   # redraws the figures from the README charts' code and data
cd papers/substill && tectonic main.tex   # or: latexmk -pdf main.tex
```

`figures/build.py` draws the six figures at print size (7 pt text and up, fonts embedded) from
the same result files as the README charts, read through `scripts/make_figures.py` and
`scripts/junk/summarize.py`. Figure 2 is a schematic on illustrative numbers. Every arXiv
identifier in `refs.bib` was checked against the arXiv export API on 2026-12-24 (the three VLA entries on 2026-12-25).
