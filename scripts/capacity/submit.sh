#!/usr/bin/env bash
# Submit one capacity-lab Anyscale job: this checkout plus the lab kit, running lab.sh stages.
#
#   KIT=~/Downloads/Substill-Capacity-Lab bash scripts/capacity/submit.sh <tag> <node> <stage>...
#
# <node> is an AWS instance type for the single head node, e.g. m7i.8xlarge (CPU stages)
# or g6.2xlarge (one L4 GPU, for gpuenv/permanence). The working tree, including
# uncommitted files, is uploaded; .git and local scratch are not.
# Results: `anyscale job logs` between =====BEGIN-CAPACITY-<tag>===== markers (decode with
# fetch.py), and $ANYSCALE_ARTIFACT_STORAGE/substill-capacity/<tag>/ on the cluster side.
# Set IMAGE to override the container, e.g. a CUDA image for GPU stages.
set -euo pipefail
TAG="${1:?tag}"
NODE="${2:?instance type}"
shift 2
KIT="${KIT:?set KIT to the unpacked Substill-Capacity-Lab directory}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export COPYFILE_DISABLE=1  # no macOS AppleDouble files in the upload
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
(cd "$KIT" && shasum -a 256 -c --quiet SHA256SUMS)
(cd "$REPO" && git ls-files -co --exclude-standard -z -- . ':!:.claude' | tar --null -T - -cf -) | tar -C "$STAGE" -xf -
mkdir "$STAGE/kit"
tar -C "$KIT" -cf - . | tar -C "$STAGE/kit" -xf -
cat > "$STAGE/job.yaml" <<EOF
name: substill-capacity-${TAG}
image_uri: ${IMAGE:-anyscale/ray:2.61.0-py312}
compute_config:
  cloud: anyscale_v2_default_cloud
  head_node:
    instance_type: ${NODE}
  worker_nodes: []
working_dir: ${STAGE}
env_vars:
  PYTHONUNBUFFERED: "1"
entrypoint: bash scripts/capacity/lab.sh ${TAG} $*
max_retries: 0
timeout_s: 28800
EOF
CLI="$(command -v anyscale || echo "$HOME/.local/bin/anyscale")"
ANYSCALE_SUPPRESS_UPGRADE_WARNING=1 "$CLI" job submit -f "$STAGE/job.yaml"
