#!/usr/bin/env bash
# Question-only QASPER retrieval with Qwen/Qwen3-VL-Reranker-8B on all train papers.
# Runs one shard per GPU in the background, then scores retrieval when both finish.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
PY="${PYTHON:-python}"   # python of the active env (conda activate QA_Corpus)
GPUS=(${GPUS:-0 1})
N=${#GPUS[@]}
OUT=outputs
mkdir -p "${OUT}"

[ -f "${OUT}/qasper-train-answer-reference.csv" ] || \
    "${PY}" answer_sheet_scraper.py --output "${OUT}/qasper-train-answer-reference.csv"

# Shard files from an earlier run with more GPUs would be picked up by the
# scorer's default (outputs/*shard*.jsonl); warn so they can be removed.
for f in "${OUT}"/qwen3-vl-reranker-train-predictions.shard*.jsonl; do
    [ -e "$f" ] || continue
    idx="${f##*shard}"; idx="${idx%.jsonl}"
    if [ "${idx}" -ge "${N}" ]; then
        echo "WARNING: ${f} is from an earlier run with more GPUs; this run uses ${N} shard(s)." >&2
        echo "         Delete it (or rerun with the same GPUS) to avoid mixing runs." >&2
    fi
done

PREDS=()
for i in $(seq 0 $((N - 1))); do
    PRED="${OUT}/qwen3-vl-reranker-train-predictions.shard${i}.jsonl"
    PREDS+=("${PRED}")
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} HF_HUB_OFFLINE=1 "${PY}" evaluate_qasper_qwen.py \
        --num-shards "${N}" --shard-id "${i}" --output "${PRED}" "$@" \
        > "${OUT}/qwen-shard${i}.log" 2>&1 &
done
echo "Running ${N} shard(s); follow progress with: tail -f ${OUT}/qwen-shard*.log"
wait

"${PY}" evaluate_qasper_retrieval.py \
    --answer-sheet "${OUT}/qasper-train-answer-reference.csv" \
    --predictions "${PREDS[@]}" --ks 1,3,5,10

# ---------------------------------------------------------------------------
# How to run
#   conda activate QA_Corpus
#   cd ~/QA_Corpus
#   nohup bash Qwen.sh > outputs/qwen-run.log 2>&1 &     # full train, GPUs 0 and 1
#   GPUS="0" bash Qwen.sh --limit 20                     # quick test on one GPU
# Extra arguments are passed to evaluate_qasper_qwen.py (e.g. --paper-k 5).
# Re-running resumes; add --overwrite to start over.
# ---------------------------------------------------------------------------
