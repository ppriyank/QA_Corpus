# Documentation

| Doc | Covers |
|---|---|
| [dataset.md](dataset.md) | QASPER v0.3: splits, schema, answer types, how evidence maps to the paper, official evaluator |
| [setup.md](setup.md) | `setup.sh`: new server setup (env, data, model, smoke test) |
| [paper_stats.md](paper_stats.md) | `qasper_paper_stats.py`: per-paper statistics, verification, hidden-prompt scan |
| [answer_sheet.md](answer_sheet.md) | `answer_sheet_scraper.py`: ground-truth paper / section / paragraph / figure per answer |
| [prediction.md](prediction.md) | `evaluate_qasper_qwen.py`, `Qwen.sh`: question-only Qwen3-VL-Reranker-8B predictions |
| [references.md](references.md) | `qasper_refs.py`: TABREF / FIGREF / BIBREF markers → tables, figures, cited work |
| [baseline.md](baseline.md) | `tfidf_baseline.py`: TF-IDF question-only baseline, scored like Qwen |
| [evaluation.md](evaluation.md) | `evaluate_qasper_retrieval.py`: retrieval scores, per-question 0/1 |
| [analyse.md](analyse.md) | `analyze_qasper_predictions.py`: correct vs wrong predictions by feature |

Run order: setup → paper stats (optional) → answer sheet → prediction (Qwen) and baseline (TF-IDF) → evaluation → analysis.
