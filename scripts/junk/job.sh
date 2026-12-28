#!/usr/bin/env bash
# Anyscale entrypoint for submit.sh: install, run the sweep, print the result to the log.
set -euo pipefail
TAG="$1"
shift
if [[ -d /mnt/local_storage ]]; then export HF_HOME=/mnt/local_storage/hf; fi
python -m pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cu128
if [[ $1 == openvla ]]; then  # OpenVLA's remote code needs its pinned stack
    python -m pip install --quiet transformers==4.40.1 tokenizers==0.19.1 timm==0.9.10 av pyarrow pillow
    MODULE=scripts.junk.openvla
    shift
else
    python -m pip install --quiet "transformers>=4.57" datasets timm accelerate safetensors pillow
    MODULE=scripts.junk.sweep
    if [[ $1 == recover ]]; then MODULE=scripts.junk.recover; shift; fi
    if [[ $1 == dead ]]; then MODULE=scripts.junk.llm_dead; shift; fi
    if [[ $1 == dead-recover ]]; then MODULE=scripts.junk.llm_recover; shift; fi
    if [[ $1 == weights ]]; then MODULE=scripts.junk.llm_weights; shift; fi
    if [[ $1 == topology ]]; then MODULE=experiments.topology.run; shift; fi
    if [[ $1 == grow ]]; then MODULE=experiments.topology.grow; shift; fi
    if [[ $1 == organic-probe ]]; then MODULE=experiments.organic.probe; shift; fi
    if [[ $1 == organic ]]; then MODULE=experiments.organic.synapses; shift; fi
    if [[ $1 == experience ]]; then MODULE=experiments.experience.calibrate; shift; fi
    if [[ $1 == learned ]]; then MODULE=experiments.learned.scores; shift; fi
    if [[ $1 == exp-distill ]]; then MODULE=experiments.experience.distill; shift; fi
    if [[ $1 == quantal ]]; then MODULE=experiments.quantal.run; shift; fi
    if [[ $1 == consolidate ]]; then MODULE=experiments.consolidate.run; shift; fi
    if [[ $1 == silent ]]; then MODULE=experiments.silent.count; shift; fi
    if [[ $1 == predictive ]]; then MODULE=experiments.predictive.run; shift; fi
    if [[ $1 == replay ]]; then MODULE=experiments.replay.run; shift; fi
    if [[ $1 == refine ]]; then MODULE=experiments.refine.run; shift; fi
    if [[ $1 == anynet ]]; then MODULE=experiments.anynet.run; shift; fi
    if [[ $1 == exchange ]]; then MODULE=experiments.exchange.run; shift; fi
    if [[ $1 == paired ]]; then MODULE=experiments.paired.run; shift; fi
fi
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())"
OUT="${HF_HOME:-$HOME}/junk-$TAG.json"
PYTHONPATH=. python -m "$MODULE" "$OUT" "$@" 2>&1 | grep --line-buffered -v -E "Warning|warn\(" || true
test -s "$OUT"
echo "=====BEGIN-JUNK-$TAG====="
gzip -c "$OUT" | base64 -w 76
echo "=====END-JUNK-$TAG====="
