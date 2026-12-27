#!/usr/bin/env bash
# Submit one Anyscale job that runs scripts/junk/sweep.py on one model.
#
#   bash scripts/junk/submit.sh <tag> <instance type> <llm|vision> <model> [sweep args...]
#   bash scripts/junk/submit.sh qwen7b g6e.4xlarge llm Qwen/Qwen2.5-7B
#   bash scripts/junk/submit.sh openvla g6e.4xlarge openvla
#   bash scripts/junk/submit.sh vitb-rec g6e.4xlarge recover <timm or tv_ model> [--keep ...]
#   bash scripts/junk/submit.sh llama8b-dead g6e.4xlarge dead NousResearch/Meta-Llama-3.1-8B
#   bash scripts/junk/submit.sh topo-llama1b g6e.4xlarge topology unsloth/Llama-3.2-1B
#   bash scripts/junk/submit.sh grow-llama1b g6e.4xlarge grow unsloth/Llama-3.2-1B --target 0.7
#
# Set JUNK_GRAM_GB to fit the Gram matrices on a smaller GPU (default 18 GB of float64).
# The working tree is uploaded (not .git). The result JSON is printed to the job log between
# =====BEGIN-JUNK-<tag>===== markers; fetch it with scripts/junk/fetch.py.
set -euo pipefail
TAG="${1:?tag}" NODE="${2:?instance type}"
shift 2
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export COPYFILE_DISABLE=1
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
(cd "$REPO" && git ls-files -co --exclude-standard -z -- . ':!:.claude' ':!:docs' ':!:papers' | tar --null -T - -cf -) | tar -C "$STAGE" -xf -
ARGS="$(printf '%q ' "$@")"
cat > "$STAGE/job.yaml" <<YAML
name: substill-junk-${TAG}
image_uri: ${IMAGE:-anyscale/ray:2.61.0-py312-cu128}
compute_config:
  cloud: anyscale_v2_default_cloud
  head_node:
    instance_type: ${NODE}
  worker_nodes: []
working_dir: ${STAGE}
env_vars:
  PYTHONUNBUFFERED: "1"
  HF_HUB_DISABLE_PROGRESS_BARS: "1"
  TOKENIZERS_PARALLELISM: "false"
  PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True
  JUNK_GRAM_GB: "${JUNK_GRAM_GB:-18}"
entrypoint: bash scripts/junk/job.sh ${TAG} ${ARGS}
max_retries: 0
timeout_s: 21600
YAML
CLI="${ANYSCALE_CLI:-$HOME/.local/bin/anyscale}"
ANYSCALE_SUPPRESS_UPGRADE_WARNING=1 "$CLI" job submit -f "$STAGE/job.yaml"
