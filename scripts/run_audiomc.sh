#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash scripts/run_audiomc.sh {generate|judge|all|judge-one} RUN_DIR [options for generate or ID for judge-one]" >&2
    exit 2
fi
stage=$1
run_dir=$(realpath -m -- "$2")
shift 2
case "$stage" in generate|judge|all|judge-one) ;; *) echo "Unknown stage: $stage" >&2; exit 2 ;; esac
if [[ "$stage" == judge-one ]]; then
    if (( $# != 1 )) || [[ ! "$1" =~ ^[A-Za-z0-9_-]+$ ]]; then
        echo "judge-one requires exactly one AudioMC conversation ID" >&2
        exit 2
    fi
elif [[ "$stage" != generate ]] && (( $# )); then
    echo "Generator options such as --limit require the generate stage" >&2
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
if [[ "$stage" == judge-one ]]; then
    "$judge_python" scripts/judge_audiomc.py "$dataset" "$run_dir/responses.jsonl" \
        "$run_dir/api-smoke/$1" --conversation-id "$1" \
        --model "${AUDIOMC_JUDGE_MODEL:-o4-mini-2025-04-16}"
elif [[ "$stage" != generate ]]; then
    "$judge_python" scripts/judge_audiomc.py "$dataset" "$run_dir/responses.jsonl" "$run_dir" \
        --model "${AUDIOMC_JUDGE_MODEL:-o4-mini-2025-04-16}"
fi
