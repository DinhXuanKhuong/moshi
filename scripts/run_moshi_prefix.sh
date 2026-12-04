#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
stage=${1:-}
case "$stage" in
    prepare) script=prepare_moshi_prefix_data.py ;;
    train) script=train_moshi_prefix.py ;;
    *) echo "Usage: bash scripts/run_moshi_prefix.sh {prepare|train} [options]" >&2; exit 2 ;;
esac
shift
volume=${MOSHI_PREFIX_VOLUME:-/media/volume/RealtimeSpeechLM}
python=${MOSHI_PREFIX_PYTHON:-"$volume/moshi/.venv/bin/python"}
export PYTHONPATH="$root/moshi${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
exec "$python" "$root/scripts/$script" --checkpoints "${MOSHI_PREFIX_CHECKPOINTS:-"$volume/moshiko-trace/checkpoints"}" "$@"
