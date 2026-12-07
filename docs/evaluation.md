# Retrieval evaluation (`evaluate_qasper_retrieval.py`)

`evaluate_qasper_retrieval.py` compares the model's ranked locations (`retrieved_passages`) with the answer-location sheet. It scores **retrieval only**, never answer text.

```bash
python evaluate_qasper_retrieval.py \
    --answer-sheet outputs/qasper-train-answer-reference.csv \
    --predictions outputs/qwen3-vl-reranker-train-predictions.shard0.jsonl \
                  outputs/qwen3-vl-reranker-train-predictions.shard1.jsonl \
    --ks 1,3,5,10
```

It writes `outputs/qwen-retrieval-accuracy.json` (summary) and `outputs/qwen-retrieval-accuracy-per-question.csv`.

- **Levels:**
  - `paper`: the gold paper is among the top k.
  - `section`: paper + section. A gold reference that is a section heading is credited by any passage from that section.
  - `passage`: the exact paragraph or figure/table item.
  - `section_given_paper`: section hit@k, counted only over questions whose gold paper was retrieved.
- **Metrics:** hit_rate@k, precision@k, recall@k and MRR@k, for each gold category: `evidence` (headline), `figure_table`, `highlighted_evidence`, `answer_text` and `combined`. `answer_text` and `combined` include every place a short answer string occurs, so they are looser than `evidence`.
- **Denominators:**
  - Only answerable questions with at least one located reference are scored.
  - `questions_excluded_breakdown` lists the unanswerable questions and the answerable questions with no located reference separately.
  - Questions without a prediction count as misses (`missing_retrieval_predictions`).
- **Multiple annotators:** gold locations are pooled; a hit means any annotator's location was retrieved.
- **Per-question 0/1** (top-1 prediction against the gold evidence, pooled over annotators). These are columns in the per-question CSV, and `top1_prediction` in the JSON gives the accuracy and denominator for each:
  - `paper_correct`: scored for every question.
  - `section_correct`: section-heading gold counts for its section.
  - `paragraph_correct`: only for questions with gold evidence paragraphs.
  - `figure_caption_correct`: only for questions with gold figure/table evidence; 1 if the predicted unit is that figure or table.
  - `figure_caption_correct_incl_references`: also 1 if the predicted paragraph cites the gold figure or table (inferred mapping).
  - Blank means not applicable. A missing prediction scores 0.
- **Headline numbers:** `systems.qwen_reranked.evidence.{paper,section,passage}.hit_rate@k`.
- **Several prediction files:** `--predictions` takes several files, and by default reads every `outputs/qwen3-vl-reranker-train-predictions.shard*.jsonl`.
  - A question repeated within one file is an error.
  - A question in several files keeps its newest record, by `timestamp` or else the file's modification time. A warning is printed and each drop is listed under `duplicate_predictions_dropped`.
  - Leftover shard files from a run with a different GPU count are the usual cause. `evaluate_qasper_qwen.py` refuses to resume into a file written with a different shard layout, and `Qwen.sh` warns about extra shard files.
