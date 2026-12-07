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
- **Section sizes:** words and characters of the introduction, related work, proposed work, results, conclusion, acknowledgments, appendix and other sections (the abstract is under paper features), plus `has_appendix`.
  - Each section is classified by its top-level heading, first match wins: acknowledg → appendix/supplement → conclusion/future work/summary → related work/background → introduction/motivation → results/experiment/evaluation/discussion/analysis → method/model/approach/framework/architecture/system.
  - A topic-named heading ("FlowSeq", "Datasets") is classified by position: after the conclusion it counts as appendix; between results and the conclusion, as results; between the introduction and the results, as proposed work.
  - This leaves 3% of train body words unclassified. 46 papers have an appendix by heading, 106 including sections after the conclusion.
- **TF-IDF baseline:** a separate script now, see [baseline.md](baseline.md).
- **Figure images:** file size and resolution, filled only with `--assets-dir`, because QASPER ships file names but no PNGs.

`summary.json` and `report.md` compare the correct and wrong groups for each feature (count, mean, median and accuracy by quantile bin), and give accuracy by `annotation_index` and `worker_id`. Annotations whose question has no prediction are skipped, not counted as wrong.

```bash
python analyze_qasper_predictions.py --predictions outputs/qwen3-vl-reranker-train-predictions.shard*.jsonl
```
