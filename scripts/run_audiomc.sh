#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash scripts/run_audiomc.sh {generate|judge|all|judge-one|judge-batch|judge-batch-one} RUN_DIR [options]" >&2
    exit 2
fi
stage=$1
run_dir=$(realpath -m -- "$2")
shift 2
case "$stage" in generate|judge|all|judge-one|judge-batch|judge-batch-one) ;; *) echo "Unknown stage: $stage" >&2; exit 2 ;; esac
if [[ "$stage" == judge-one || "$stage" == judge-batch-one ]]; then
    if (( $# < 1 )) || [[ ! "$1" =~ ^[A-Za-z0-9_-]+$ ]]; then
        echo "$stage requires one AudioMC conversation ID" >&2
        exit 2
    fi
    conversation_id=$1
    shift
fi
if [[ "$stage" == judge-batch || "$stage" == judge-batch-one ]]; then
    if (( $# > 1 )) || { (( $# == 1 )) && [[ "$1" != --retry-failed ]]; }; then
        echo "$stage accepts only --retry-failed after the required arguments" >&2
        exit 2
    fi
elif [[ "$stage" != generate ]] && (( $# )); then
    echo "Unexpected options for $stage" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
volume=${AUDIOMC_VOLUME:-/media/volume/RealtimeSpeechLM}
dataset=${AUDIOMC_PARQUET:-"$volume/datasets/audiomc/90ea11040fd05f41cf433b90f97ada45d847c500/data/test-00000-of-00001.parquet"}
checkpoints=${AUDIOMC_CHECKPOINTS:-"$volume/moshiko-trace/checkpoints"}
python=${AUDIOMC_PYTHON:-"$volume/moshi/.venv/bin/python"}
judge_python=${AUDIOMC_JUDGE_PYTHON:-"$python"}
if [[ "$stage" != generate ]]; then
    : "${OPENAI_API_KEY:?Export OPENAI_API_KEY in this terminal before judging}"
    "$judge_python" -c 'import openai, pyarrow, tqdm'
fi
export PYTHONPATH="$root/moshi${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
mkdir -p "$run_dir"
exec 9>"$run_dir/.run.lock"
flock -n 9 || { echo "Another benchmark is using $run_dir" >&2; exit 1; }
exec > >(tee -a "$run_dir/progress.log") 2>&1
if [[ "$stage" == generate || "$stage" == all ]]; then
    "$python" scripts/benchmark_audiomc.py "$dataset" "$checkpoints" "$run_dir" "$@"
fi
if [[ "$stage" != generate ]]; then
    judge_dir=$run_dir
    judge_options=()
    if [[ "$stage" == judge-batch || "$stage" == judge-batch-one ]]; then
        judge_dir="$run_dir/judge-batch"
        judge_options+=(--batch "$@")
    fi
    if [[ "$stage" == judge-one || "$stage" == judge-batch-one ]]; then
        judge_dir="$judge_dir/api-smoke/$conversation_id"
        judge_options+=(--conversation-id "$conversation_id")
    fi
    "$judge_python" scripts/judge_audiomc.py "$dataset" "$run_dir/responses.jsonl" "$judge_dir" --model "${AUDIOMC_JUDGE_MODEL:-gpt-6-luna}" "${judge_options[@]}"
fi
