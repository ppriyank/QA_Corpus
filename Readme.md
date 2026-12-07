# QA_Corpus: question-only retrieval on QASPER

Data: QASPER v0.3 (https://aclanthology.org/2021.naacl-main.365/), read-only at `/data/priyank/synthetic/Qasper`.

## Files

| File | What it does |
|---|---|
| `setup.sh` | One-time setup on a new server: conda env, data, model, smoke test |
| `requirements.txt` | Pinned Python packages |
| `qasper_paper_stats.py` | Per-paper / per-split statistics → `paper-stats.json` |
| `answer_sheet_scraper.py` | Ground truth: paper, section, paragraph, figure for each answer → `outputs/qasper-train-answer-reference.csv` |
| `evaluate_qasper_qwen.py` | Qwen3-VL-Reranker-8B sees only the question, picks paper → section → paragraph, plus the figures and citations it references → `outputs/*predictions*.jsonl` |
| `evaluate_qasper_retrieval.py` | Scores retrieval only: per-question 0/1 for paper, section, paragraph, figure/caption, plus hit@k → `outputs/qwen-retrieval-accuracy*.{json,csv}` |
| `tfidf_baseline.py` | TF-IDF baseline, same task and output format as Qwen (CPU, ~30 s) → `outputs/tfidf-baseline-train-predictions.jsonl` |
| `analyze_qasper_predictions.py` | Correct vs wrong top-1 predictions by annotator, paper size/structure, reference counts, paper and figure position → `outputs/analysis/` |
| `Qwen.sh` | Runs steps 3–4 on all GPUs |
| `qasper_refs.py` | Shared helper: resolves TABREF/FIGREF/BIBREF markers |
| `docs/` | One doc per topic and script: dataset, setup, paper_stats, answer_sheet, prediction, references, evaluation, baseline, analyse (start at docs/README.md) |

## Order to run

```bash
conda activate QA_Corpus
cd ~/QA_Corpus

bash setup.sh                                   # 0. only on a new server
python qasper_paper_stats.py                    # 1. optional: dataset stats
python answer_sheet_scraper.py                  # 2. ground-truth sheet
GPUS="0" bash Qwen.sh --limit 20                # 3+4. quick test
nohup bash Qwen.sh > outputs/qwen-run.log 2>&1 &   # 3+4. full run (~15 h, 2 GPUs)
tail -f outputs/qwen-shard*.log                 # progress
python tfidf_baseline.py                        # 5. baseline, then score it:
python evaluate_qasper_retrieval.py --predictions outputs/tfidf-baseline-train-predictions.jsonl \
    --metrics-output outputs/tfidf-retrieval-accuracy.json --details-output outputs/tfidf-retrieval-accuracy-per-question.csv
python analyze_qasper_predictions.py            # 6. what makes Qwen predictions right/wrong
```

`Qwen.sh` runs step 2 itself if the sheet is missing. Each script ends with a "How to run" comment.
