#!/usr/bin/env bash
# Drive the capacity lab and its follow-up experiments on a fresh Linux x86-64 node.
# submit.sh makes this the Anyscale job entrypoint, but any machine with Python 3.12,
# git, curl and internet access works.
#
#   bash scripts/capacity/lab.sh <tag> <stage>...
#
# Stages run in the order given:
#   setup       copy this checkout, add the kit's recovery-v2 patch, clone LeRobot, build the venv
#   tests       repository tests in the lab's pinned CPU environment
#   base        the kit's text and robot stages, run concurrently
#   report      the kit's export, round-trip checks, results.json and explorer
#   compare     reproduced results.json against the kit's shipped copy
#   protect     robot follow-ups (plan items 1 and 2)
#   language    language follow-ups (plan item 3)
#   latency     batch-one CPU timing of the action-expert variants (plan item 5)
#   vlaenv      CUDA venv with the VLA dependency set
#   vla         SmolVLA width compression and recovery, validated offline (plan item 5, GPU)
#   vla-sweep   SmolVLA MLP narrowing at several widths, no training (GPU)
#   vla-select  SmolVLA halved with each unit selection (energy, obs, swaps), no training (GPU)
#   vla-select-extra  the same for obs and swaps at ridge 0.01
#   vla-select-confirm  energy, swaps and obs at ridge 0.01, calibrated on the other frames
#   vla-select-greedy  energy, swaps, greedy elimination and greedy+swaps, both frame halves
#   gpuenv      CUDA venv for permanence
#   permanence  recovery budgets x seeds, LRD comparator, 1.5B GQA student (plan item 4, GPU);
#               permanence:<seeds>:<parts> runs a subset, e.g. permanence:1:a or permanence:0:a,b
#   save        upload the work directory to artifact storage under <tag>
#   load=<t>    restore the work directory saved under tag <t>
#   emit        print new measurements to the log as base64 between markers
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
KIT="${KIT:-$REPO/kit}"
TAG="${1:?tag}"
shift
if [[ -d /mnt/local_storage ]]; then WORK="${WORK:-/mnt/local_storage/capacity}"; else WORK="${WORK:-$HOME/capacity}"; fi
STORE="${ANYSCALE_ARTIFACT_STORAGE:-}/substill-capacity"
LEROBOT=7b8becc3678ce997f3ed942d2f46db538642b266
mkdir -p "$WORK"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
log() { echo "[$(date +%H:%M:%S)] $*"; }
need_aws() { command -v aws >/dev/null || python3 -m pip install --quiet awscli; }
# A system package, so a restored work directory does not carry it.
need_ffmpeg() { command -v ffmpeg >/dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg >/dev/null; }; }

setup() {
    cd "$WORK"
    if [[ -e repo || -e lerobot || -e .venv ]]; then echo "setup needs an empty $WORK" >&2; exit 2; fi
    (cd "$KIT" && sha256sum -c --quiet SHA256SUMS)
    mkdir repo
    tar -C "$REPO" --exclude=./kit -cf - . | tar -C repo -xf -
    git apply --directory=repo "$KIT/Substill-Recovery-v2.patch"
    git clone --quiet https://github.com/huggingface/lerobot.git lerobot
    git -C lerobot checkout --quiet --detach "$LEROBOT"
    need_ffmpeg
    python3.12 -m venv .venv
    local py=.venv/bin/python
    $py -m pip install --quiet --upgrade pip
    $py -m pip install --quiet --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0
    $py -m pip install --quiet -r "$KIT/ideas/requirements.txt"
    $py -m pip install --quiet draccus==0.11.6 einops==0.8.2 gymnasium==1.4.0 \
        opencv-python-headless==4.14.0.94 termcolor==3.4.0 toml==0.10.2 \
        requests==2.34.2 psutil==7.2.2 num2words==0.5.14
    $py -m pip install --quiet --target "$WORK/vla_deps" --no-deps -r "$KIT/ideas/requirements-vla.txt"
    log "setup done"
}

prefixed() {  # prefixed <label> <command...>: label each output line, keep the exit status
    local label="$1"
    shift
    "$@" 2>&1 | sed -u "s/^/[$label] /"
}

base() {
    prefixed text bash "$KIT/run.sh" "$WORK" text &
    local text=$!
    prefixed robot bash "$KIT/run.sh" "$WORK" robot &
    local robot=$!
    local status=0
    wait "$text" || status=1
    wait "$robot" || status=1
    [[ $status == 0 ]] || { echo "base stage failed" >&2; exit 1; }
}

venv_run() {  # venv_run <robot|text> <script> [args...], in the lab's CPU environment
    local kind="$1"
    shift
    (
        cd "$WORK"
        export HF_HUB_OFFLINE=1
        export PYTHONPATH="$WORK/repo:$KIT/ideas:$KIT/lab:$KIT/recover:$KIT/capacity:$HERE"
        if [[ $kind == robot ]]; then
            export PYTHONPATH="$WORK/vla_deps:$WORK/lerobot/src:$PYTHONPATH"
        fi
        .venv/bin/python "$@"
    )
}

gpuenv() {
    cd "$WORK"
    [[ -e .gpu ]] && return
    python3.12 -m venv .gpu
    .gpu/bin/python -m pip install --quiet --upgrade pip
    .gpu/bin/python -m pip install --quiet torch==2.11.0
    .gpu/bin/python -m pip install --quiet -r "$KIT/ideas/requirements.txt"
    .gpu/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
}

gpu_run() {
    (
        cd "$WORK"
        export PYTHONPATH="$WORK/repo:$KIT/ideas:$KIT/lab:$KIT/recover:$KIT/capacity:$HERE"
        if [[ -d /mnt/local_storage ]]; then export HF_HOME=/mnt/local_storage/hf; fi
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        .gpu/bin/python "$@"
    )
}

vlaenv() {  # CUDA PyTorch with the lab's VLA dependency set
    cd "$WORK"
    [[ -e .vla ]] && return
    python3.12 -m venv .vla
    local py=.vla/bin/python
    $py -m pip install --quiet --upgrade pip
    $py -m pip install --quiet torch==2.11.0 torchvision==0.26.0
    $py -m pip install --quiet -r "$KIT/ideas/requirements.txt"
    $py -m pip install --quiet draccus==0.11.6 einops==0.8.2 gymnasium==1.4.0 \
        opencv-python-headless==4.14.0.94 termcolor==3.4.0 toml==0.10.2 \
        requests==2.34.2 psutil==7.2.2 num2words==0.5.14
    $py -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
}

vla_run() {
    (
        cd "$WORK"
        export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        export PYTHONPATH="$WORK/vla_deps:$WORK/lerobot/src:$WORK/repo:$KIT/ideas:$KIT/lab:$KIT/recover:$KIT/capacity:$HERE"
        .vla/bin/python "$@"
    )
}

save() {
    need_aws
    log "uploading $WORK to $STORE/$TAG/work.tar"
    tar -C "$WORK" -cf - . | aws s3 cp --only-show-errors --expected-size 40000000000 - "$STORE/$TAG/work.tar"
}

load() {
    need_aws
    log "restoring $STORE/$1/work.tar"
    aws s3 cp --only-show-errors "$STORE/$1/work.tar" - | tar -C "$WORK" -xf -
    # Run this upload's library, not the copy saved with the work directory. Files the
    # recovery-v2 patch added stay in place.
    tar -C "$REPO" --exclude=./kit -cf - . | tar -C "$WORK/repo" -xf -
}

emit() {
    cd "$WORK"
    local files=()
    # Follow-up jobs restore the baseline's measurements; send only their own results.
    if [[ -d next ]]; then files=(next); else
        for f in measurements results.json; do [[ -e $f ]] && files+=("$f"); done
    fi
    tar -czf "$WORK/emit.tar.gz" "${files[@]}"
    echo "=====BEGIN-CAPACITY-$TAG====="
    base64 -w 76 "$WORK/emit.tar.gz"
    echo "=====END-CAPACITY-$TAG====="
    if [[ -n ${ANYSCALE_ARTIFACT_STORAGE:-} ]]; then
        need_aws
        aws s3 cp --only-show-errors "$WORK/emit.tar.gz" "$STORE/$TAG/measurements.tar.gz"
    fi
}

# A failed stage still sends whatever follow-up results it wrote.
on_exit() { local status=$?; if [[ $status != 0 && -d $WORK/next ]]; then emit || true; fi; }
trap on_exit EXIT

for stage in "$@"; do
    log "stage $stage"
    case "$stage" in
        setup) setup ;;
        tests) bash "$KIT/run.sh" "$WORK" tests || log "repository tests failed, see above" ;;
        base) base ;;
        report) bash "$KIT/run.sh" "$WORK" report ;;
        compare) venv_run text "$HERE/compare.py" "$WORK/results.json" "$KIT/results.json" ;;
        protect) need_ffmpeg && venv_run robot "$HERE/protect.py" ;;
        language) venv_run text "$HERE/language_next.py" ;;
        latency) need_ffmpeg && venv_run robot "$HERE/latency.py" ;;
        gpuenv) gpuenv ;;
        vlaenv) vlaenv ;;
        vla) need_ffmpeg && vla_run "$HERE/vla_compress.py" ;;
        vla:*) need_ffmpeg && vla_run "$HERE/vla_compress.py" ${stage#vla:} ;;  # e.g. vla:single
        vla-diagnose) need_ffmpeg && vla_run "$HERE/vla_compress.py" diagnose ;;
        vla-sweep) need_ffmpeg && vla_run "$HERE/vla_compress.py" sweep ;;
        vla-select) need_ffmpeg && vla_run "$HERE/vla_compress.py" select ;;
        vla-select-extra) need_ffmpeg && vla_run "$HERE/vla_compress.py" select-extra ;;
        vla-select-confirm) need_ffmpeg && vla_run "$HERE/vla_compress.py" select-confirm ;;
        vla-select-greedy) need_ffmpeg && vla_run "$HERE/vla_compress.py" select-greedy ;;
        permanence) gpu_run "$HERE/permanence.py" ;;
        permanence:*)  # permanence:<seeds>:<parts>[:extra args], e.g. permanence:1:a or
            # permanence:0:a:--budgets,8192,--recipes,energy,--attn,eager
            IFS=: read -r _ seeds parts extra <<< "$stage"
            # shellcheck disable=SC2086
            gpu_run "$HERE/permanence.py" --seeds ${seeds//,/ } --parts ${parts//,/ } ${extra//,/ } ;;
        save) save ;;
        load=*) load "${stage#load=}" ;;
        emit) emit ;;
        *) echo "unknown stage $stage" >&2; exit 2 ;;
    esac
done
log "all stages done"
