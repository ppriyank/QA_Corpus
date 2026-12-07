# TF-IDF baseline (`tfidf_baseline.py`)

The same question-only task and the same two stages as the Qwen prediction ([prediction.md](prediction.md)), with TF-IDF cosine similarity (1–2-grams, English stop words, sublinear TF) in place of Qwen3-VL-Reranker-8B. No GPU is needed, and it takes about 30 s for all of train.

1. **Paper:** rank all 888 papers by TF-IDF(question, title + abstract) and keep the top `--paper-k` (default 3). The full-text rank of the gold paper is recorded too.
2. **Location:** rank every paragraph, caption, title and abstract of those papers. IDF is fitted on all units of the corpus.

The predictions use the Qwen record format (`prediction`, `paper_ranking`, `retrieved_passages` with `references`, `gold_paper_rank`), so [evaluation.md](evaluation.md) scores both systems the same way.

```bash
python tfidf_baseline.py
python evaluate_qasper_retrieval.py --predictions outputs/tfidf-baseline-train-predictions.jsonl \
    --metrics-output outputs/tfidf-retrieval-accuracy.json \
    --details-output outputs/tfidf-retrieval-accuracy-per-question.csv
```

## Train results

Paper ranking, all 2,593 questions (`outputs/tfidf-baseline-train-predictions.summary.json`):

| Documents | hit@1 | hit@3 | hit@5 | hit@10 | MRR | Median rank |
|---|---|---|---|---|---|---|
| Title + abstract (stage 1) | 0.430 | 0.514 | 0.545 | 0.592 | 0.489 | 3 |
| Full text | 0.389 | 0.476 | 0.513 | 0.560 | 0.450 | 5 |

Top-1 0/1 from the scorer (`top1_prediction`, gold = evidence):

| paper | section | paragraph | figure/caption | figure/caption incl. references |
|---|---|---|---|---|
| 0.394 (2,242) | 0.061 (2,240) | 0.027 (2,098) | 0.050 (320) | 0.066 (320) |

The top-1 unit is the title or abstract for 39% of questions, and QASPER evidence never comes from either. This holds back the section and paragraph scores of both systems.
