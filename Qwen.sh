#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python "${SCRIPT_DIR}/evaluate_qasper_qwen.py" "$@"


# conda activate QA_Corpus
# cd ~/QA_Corpus/
# bash Qwen.sh --limit 3