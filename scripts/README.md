# Scripts

Research drivers behind the numbers in the docs. Except for `capacity/`, run them from the
repo root with `PYTHONPATH=.` (or after `pip install -e .`); `scripts` is a package, so the
analysis drivers also run as `python -m scripts.analysis.<name>`. For a gentle introduction,
start with [`../examples/`](../examples) instead.

## What each part is for

`archive/` holds the FSD/CPSD-era research: kept for the record, not maintained, and not
needed for any number the README or the live docs publish.

| path | what it is | numbers it reproduces |
|---|---|---|
| [`capacity/`](capacity) | The capacity-lab follow-ups: robot and language route experiments (`protect.py`, `language_next.py`, `latency.py`), LRD against prune-then-distill and the learning-rate sweep (`permanence.py`), SmolVLA compression (`vla_compress.py`, `vla_compare.py`), and the job plumbing (`submit.sh`, `lab.sh`, `fetch.py`, `compare.py`). | The SmolVLA, prune-then-distill and learning-rate numbers in the top-level README, and the numbers in [`docs/capacity_audit.md`](../docs/capacity_audit.md), run as GPU jobs. Needs the external Substill-Capacity-Lab kit (`KIT=...`): the Python scripts import the kit's modules and only run inside `lab.sh`. The commands are in the audit's Reproduce section. |
| [`analysis/lrd_validate.py`](analysis/lrd_validate.py), [`analysis/lrd_stats.py`](analysis/lrd_stats.py) | The LRD benchmark on the corrected restriction map, one fix at a time, and the small-`n` statistics (Welch interval, exact permutation p). | The corrected n=6 LRD headline (71.25 against 75.00, −5.0%) and the corrected frozen-basis comparison in [`docs/benchmarks.md`](../docs/benchmarks.md) and [`docs/learned_restriction.md`](../docs/learned_restriction.md) §9–§11. |
| [`analysis/lrb.py`](analysis/lrb.py), [`analysis/llama_basis.py`](analysis/llama_basis.py) | The original learned-restriction driver and the frozen-basis comparisons on llama-160m. | The pre-audit LRD tables (pooled covariance) in `docs/learned_restriction.md` §2–§5 and `docs/benchmarks.md`. `llama_basis.py` also reproduces §10 of [`docs/init_findings.md`](../docs/init_findings.md). |
| the rest of [`analysis/`](analysis) | `bench.py` (the compute-matched GPT-2 benchmark), `diag_init_error.py`, `why_absorbed.py`, `budget_scaling.py`, `axis.py`, `heads.py`, `h2h.py`, `objectives.py`. | `docs/init_findings.md`. |
| [`vision/resnet_kd_select.py`](vision/resnet_kd_select.py) | ResNet-50 on CIFAR-10: random init against variance-selected and KD-selected channel restriction. | The vision table in `docs/benchmarks.md` and `docs/learned_restriction.md` §7. Needs a CIFAR-10 ResNet-50 teacher checkpoint (`--teacher-ckpt`) that no script here produces. |
| [`archive/vision/resnet50_distill.py`](archive/vision/resnet50_distill.py) | Archived. The earlier ResNet ladder: random init against absorbed init (`--smoke` runs on CPU). | FSD/CPSD era. Cited only by `papers/archive/cpsd_results_v1.md`. |
| [`archive/fsd/`](archive/fsd) | Archived. The FSD/F-ASD era: the Llama-3.2 trainer (`distill_llama32_fsd.py`), the GPT-2 headline experiment, the F-ASD ablation ladder and its aggregator, the pillar ablation grid, and an lm-evaluation-harness wrapper. | FSD/CPSD era. Cited only by the archived and legacy docs (`docs/archive/`, `docs/legacy/`) and `papers/archive/`; `docs/init_findings.md` did not reproduce those numbers under compute matching. |
| [`archive/cpsd/`](archive/cpsd) | Archived. The CPSD era: the matched-compression head-to-head (`cpsd_compare.py`), result aggregation, and the GQA-Llama CPI init probe. | Same as `archive/fsd/`. |
| [`archive/repro_baselines/`](archive/repro_baselines) | Archived. Matched-architecture vanilla KD, DistiLLM, MiniLLM and GKD baselines for the FSD Llama-3.2 student. They read the `student_arch.json` that `archive/fsd/distill_llama32_fsd.py` writes. | None. These were never run. |
| [`junk/`](junk) | The junk survey: one-shot MLP deletion sweeps for LLMs and vision models (`sweep.py`), OpenVLA (`openvla.py`), distillation after deletion (`recover.py`), the GPU job launcher (`submit.sh`, `job.sh`, `fetch.py`) and the tables (`summarize.py`). SmolVLA's sweep is `capacity/vla_compress.py sweep`. | [`docs/junk.md`](../docs/junk.md) and the junk section of the top-level README, from [`docs/results/junk/`](../docs/results/junk). |
| [`make_figures.py`](make_figures.py) | Draws the README and docs figures into `docs/assets/`, light and dark. | The charts read [`docs/results/capacity_2026-12-22.json`](../docs/results/capacity_2026-12-22.json); the SVD-comparison values and the published model sizes are written in the script. |

## Launchers

Each `*submit.sh` file submits GPU jobs with `anyscale job submit`. Not every one launches the script next to it:

| launcher | runs |
|---|---|
| `capacity/submit.sh` | one job that runs the given `capacity/lab.sh` stages; `lab.sh` runs the capacity scripts |
| `junk/submit.sh` | one job that runs `junk/job.sh`, which runs `sweep.py`, `recover.py` or `openvla.py` on one model |
| `archive/cpsd/cpsd_compare_submit.sh` | `archive/cpsd/cpsd_compare.py` |
| `archive/cpsd/cpsd_experiment_submit.sh` | `archive/fsd/fsd_headline_experiment.py` |
| `archive/fsd/fasd_ablation_submit.sh` | `archive/fsd/fasd_ablation.py` |
| `archive/vision/resnet50_distill_submit.sh` | `archive/vision/resnet50_distill.py` |
