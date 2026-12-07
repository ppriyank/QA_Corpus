#!/usr/bin/env bash
# Set up the QASPER question-only retrieval benchmark on a new server:
#   1. conda env with pinned packages     4. answer-location sheet (ground truth)
#   2. QASPER v0.3 data, made read-only    5. 1-question smoke test on GPU 0
#   3. Qwen/Qwen3-VL-Reranker-8B weights
# Safe to re-run: finished steps are checked and skipped.
#
# Settings (environment variables, all optional):
#   QASPER_DIR      where the dataset goes          (default: <repo>/data/Qasper)
#   ENV_NAME        conda env name                  (default: QA_Corpus)
#   HF_HOME         Hugging Face cache location     (default: ~/.cache/huggingface)
#   HF_TOKEN        only needed if downloads are rate-limited
#   SKIP_MODEL=1    do not download the model
#   SKIP_SMOKE=1    do not run the smoke test
set -euo pipefail

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-QA_Corpus}"
export QASPER_DIR="${QASPER_DIR:-${REPO_DIR}/data/Qasper}"
MODEL_ID="Qwen/Qwen3-VL-Reranker-8B"
MODEL_REVISION="b212dc8c91a8164aef1ea2de9c1a867611e75c04"   # snapshot verified here
DATA_URL="https://qasper-dataset.s3.us-west-2.amazonaws.com"
declare -A DATA_MD5=(
    [qasper-train-dev-v0.3.tgz]=b83437b72f7a13f2d00da079288769df
    [qasper-test-and-evaluator-v0.3.tgz]=91e3efe0f6e2c787ed8b7d366ab85582
)
DATA_FILES=(qasper-train-v0.3.json qasper-dev-v0.3.json qasper-test-v0.3.json
            qasper_evaluator.py README.md README-test.md)

step() { printf '\n=== %s ===\n' "$*"; }
die()  { echo "ERROR: $*" >&2; exit 1; }

# --------------------------------------------------------------------- checks
step "Checking prerequisites"
command -v conda >/dev/null || die "conda not found. Install Miniconda: https://docs.conda.io/en/latest/miniconda.html"
for tool in curl tar md5sum; do command -v "$tool" >/dev/null || die "$tool not found."; done
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
    driver_major=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
    [ "${driver_major}" -ge 570 ] || echo "WARNING: driver ${driver_major}.x; CUDA 12.8 wheels want >= 570."
else
    echo "WARNING: nvidia-smi not found. The benchmark needs a GPU with >= 24 GB (bf16 8B model)."
fi

# ---------------------------------------------------------------- 1. conda env
step "1/5 Conda env '${ENV_NAME}'"
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda create -y -n "${ENV_NAME}" python=3.11
fi
conda activate "${ENV_NAME}"
python -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version' \
    || die "env '${ENV_NAME}' exists but is not Python 3.11; set ENV_NAME to a new name."
if ! python -c 'import torch, transformers; assert torch.__version__.startswith("2.8.0") and transformers.__version__ == "5.26.0"' 2>/dev/null; then
    pip install --upgrade pip
    pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    pip install -r "${REPO_DIR}/requirements.txt"
fi
# Every later `conda activate` sets QASPER_DIR (and HF_HOME if given) for the scripts.
conda env config vars set QASPER_DIR="${QASPER_DIR}" >/dev/null
if [ -n "${HF_HOME:-}" ]; then conda env config vars set HF_HOME="${HF_HOME}" >/dev/null; fi
conda deactivate && conda activate "${ENV_NAME}"
python -c 'import torch; print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())'

# ------------------------------------------------------------------- 2. data
step "2/5 QASPER v0.3 data -> ${QASPER_DIR}"
have_data=1
for f in "${DATA_FILES[@]}"; do [ -f "${QASPER_DIR}/${f}" ] || have_data=0; done
if [ "${have_data}" = 1 ]; then
    echo "Already present."
else
    mkdir -p "${QASPER_DIR}"
    chmod u+w "${QASPER_DIR}"
    for archive in "${!DATA_MD5[@]}"; do
        target="${QASPER_DIR}/${archive}"
        if [ ! -f "${target}" ] || ! echo "${DATA_MD5[$archive]}  ${target}" | md5sum -c --quiet - 2>/dev/null; then
            chmod u+w "${target}" 2>/dev/null || true
            curl -fL --retry 3 -o "${target}" "${DATA_URL}/${archive}"
        fi
        echo "${DATA_MD5[$archive]}  ${target}" | md5sum -c - || die "checksum mismatch for ${archive}"
        tar xzf "${target}" -C "${QASPER_DIR}" --no-same-owner
    done
fi
# Read-only: nobody (including these scripts) can modify the dataset.
chmod a-w "${QASPER_DIR}"/* "${QASPER_DIR}"
python - <<'PY'
import json, os
d = os.environ["QASPER_DIR"]
for split, papers_expected, questions_expected in [("train", 888, 2593), ("dev", 281, 1005), ("test", 416, 1451)]:
    papers = json.load(open(f"{d}/qasper-{split}-v0.3.json"))
    n_q = sum(len(p["qas"]) for p in papers.values())
    assert (len(papers), n_q) == (papers_expected, questions_expected), (split, len(papers), n_q)
    print(f"{split}: {len(papers)} papers, {n_q} questions")
PY

# ------------------------------------------------------------------ 3. model
step "3/5 Model ${MODEL_ID}"
if [ "${SKIP_MODEL:-0}" = 1 ]; then
    echo "Skipped (SKIP_MODEL=1)."
else
    python - "${MODEL_ID}" "${MODEL_REVISION}" <<'PY'
import sys
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1], revision=sys.argv[2])
print("Model files:", path)
PY
fi

# ------------------------------------------------------- 4. answer sheet
step "4/5 Ground-truth answer-location sheet"
mkdir -p "${REPO_DIR}/outputs"
SHEET="${REPO_DIR}/outputs/qasper-train-answer-reference.csv"
if [ -f "${SHEET}" ]; then
    echo "Already present: ${SHEET}"
else
    python "${REPO_DIR}/answer_sheet_scraper.py" --output "${SHEET}"
fi

# -------------------------------------------------------------- 5. smoke test
step "5/5 Smoke test (1 question, GPU 0)"
if [ "${SKIP_SMOKE:-0}" = 1 ] || [ "${SKIP_MODEL:-0}" = 1 ]; then
    echo "Skipped."
else
    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python "${REPO_DIR}/evaluate_qasper_qwen.py" \
        --limit 1 --overwrite --output "${REPO_DIR}/outputs/smoke-predictions.jsonl"
    python - "${REPO_DIR}/outputs/smoke-predictions.jsonl" <<'PY'
import json, sys
record = json.loads(open(sys.argv[1]).readline())
p = record["prediction"]["location"]
print("Question:", record["question"])
print(f"Gold paper ranked {record['gold_paper_rank']} of all papers; predicted",
      p["paper_id"], "|", p["section"], "| paragraph", p["paragraph_index"])
PY
fi

step "Setup complete"
cat <<EOF
Dataset (read-only): ${QASPER_DIR}
Outputs:             ${REPO_DIR}/outputs

Run the benchmark:
  conda activate ${ENV_NAME}
  cd ${REPO_DIR}
  GPUS="0" bash Qwen.sh --limit 20                      # quick test
  nohup bash Qwen.sh > outputs/qwen-run.log 2>&1 &      # full train split on GPUs 0 and 1
  tail -f outputs/qwen-shard*.log
Use GPUS="0 1 2 3" for more GPUs. Results: outputs/qwen-retrieval-accuracy.json
EOF

# ---------------------------------------------------------------------------
# How to run
#   # copy the repo to the server (code only; data and model are downloaded):
#   rsync -av --exclude outputs --exclude data --exclude __pycache__ \
#         ~/QA_Corpus/ user@server:~/QA_Corpus/
#   ssh user@server
#   cd ~/QA_Corpus
#   bash setup.sh                                  # dataset in ./data/Qasper
#   QASPER_DIR=/data/Qasper bash setup.sh          # or choose the data folder
#   HF_HOME=/big/disk/hf bash setup.sh             # model cache on a big disk (~17 GB)
#
# Needs: conda, curl, an NVIDIA GPU with >= 24 GB and driver >= 570, ~20 GB disk.
# ---------------------------------------------------------------------------
