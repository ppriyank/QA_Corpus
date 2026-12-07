# Setup (`setup.sh`)

`setup.sh` sets up the whole benchmark from the code alone. It creates the `QA_Corpus` conda env (Python 3.11, packages pinned in `requirements.txt`, torch 2.8 for CUDA 12.8). It downloads QASPER v0.3 from the official bucket, checks the md5 sums, extracts the files and makes the folder read-only. It downloads `Qwen/Qwen3-VL-Reranker-8B` at a pinned revision, builds `outputs/qasper-train-answer-reference.csv` and runs a 1-question smoke test. Re-running it skips finished steps.

```bash
rsync -av --exclude outputs --exclude data --exclude __pycache__ ~/QA_Corpus/ user@server:~/QA_Corpus/
ssh user@server
cd ~/QA_Corpus && bash setup.sh                 # data goes to ./data/Qasper
# options: QASPER_DIR=/path/to/Qasper  HF_HOME=/big/disk/hf  ENV_NAME=...  SKIP_MODEL=1  SKIP_SMOKE=1
```

The scripts find the data through the `QASPER_DIR` environment variable, which `setup.sh` stores in the conda env (default `/data/priyank/synthetic/Qasper`). Requirements: conda, curl, an NVIDIA GPU with at least 24 GB, driver 570 or newer, and about 20 GB of disk.
