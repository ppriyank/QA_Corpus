# Analysis (`analyze_qasper_predictions.py`)

`analyze_qasper_predictions.py` writes one row per answer annotation whose question has a prediction (`outputs/analysis/per-annotation.csv`). Each row has 0/1 for the top-1 paper, section, paragraph and figure/caption against that annotation's evidence, using the same definitions as the scorer, plus these features:

- **Annotation:** `annotation_index`, `annotation_id`, `worker_id`
- **Paper (from `qasper_paper_stats.py`):**
  - title characters, words and whitespace characters;
  - paper size (bytes of its JSON record);
  - characters and words of the abstract, body, captions and all text;
  - number of figures, tables, sections and paragraphs.
- **References:** how many annotations reference the same paper, section, paragraph and figure; and the number of gold units.
- **Position:** the paper's position among all 888 papers. For a gold figure or table: its index, its relative position in the paper, and the page from the file name.
- **Figure images:** file size and resolution, filled only with `--assets-dir`, because QASPER ships file names but no PNGs.

`summary.json` and `report.md` compare the correct and wrong groups for each feature (count, mean, median and accuracy by quantile bin), and give accuracy by `annotation_index` and `worker_id`. Annotations whose question has no prediction are skipped, not counted as wrong.

```bash
python analyze_qasper_predictions.py --predictions outputs/qwen3-vl-reranker-train-predictions.shard*.jsonl
```
