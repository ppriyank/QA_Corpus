# Ground-truth answer sheet (`answer_sheet_scraper.py`)

`answer_sheet_scraper.py` finds where each answer annotation is in its paper. It uses every ground-truth signal and merges them into one gold list:

| Signal | How it is located |
|---|---|
| `evidence` | Whole paragraph, caption (`FLOAT SELECTED: `) or section heading; whitespace-normalized |
| `highlighted_evidence` | Substring search. Text joining a heading and sentences with newlines is located piece by piece (`partially found` if only some pieces match). |
| answer text, extractive | Each span. If it occurs inside the evidence, other matches are dropped. |
| answer text, free-form | Exact search first. Otherwise the closest sentence by token F1: at least 0.4 inside the evidence, or at least 0.6 anywhere when there is no evidence (`match_type: closest-sentence`, with `similarity`). |
| yes / no / unanswerable | No answer text; located through the evidence only |

Matching tries, in order: whole segment, exact, whitespace-normalized, case-insensitive, then punctuation-insensitive (letters and digits only, for strings of at least 8 characters).

```bash
python answer_sheet_scraper.py          # -> outputs/qasper-train-answer-reference.csv
```

Train results:

| | Found |
|---|---|
| Evidence | 4,209 / 4,209 |
| Highlighted evidence | 3,566 / 3,579. The rest are annotator noise such as `" "` and `"It is a "`. |
| Extractive spans | 2,555 / 2,557. 244 are still ambiguous (several matches). |
| Free-form answers | 198 / 622, of which 162 by closest sentence |
| Annotations with a gold location | 2,313 / 2,675. The rest are unanswerable (277) or yes/no with no evidence (83), plus 2 others. |

An independent checker confirms 100% for paper, section, paragraph and figure/caption on all evidence.

One row per answer annotation (2,675 for train), with a UTF-8 BOM (read with `encoding="utf-8-sig"`). Columns:

- `paper_id`, `paper_title`, `question_index` (1 to 2,593 over the file), `question_id`, `question`, `annotation_index` (1-based within the question), `annotation_id`, `worker_id`
- `answer_type`: `extractive`, `free_form`, `yes`, `no` or `unanswerable`
- `ground_truth_answer`: spans joined with `", "`, the free-form text, `Yes`/`No`, or empty
- `ground_truth_spans`: the extractive spans as a JSON list, since spans can contain commas
- `answer_text_locations`, `evidence_references`, `highlighted_evidence_references`: one record per string, with `reference`, `status` (`found` / `partially found` / `not found`), `total_locations`, `locations_truncated` (more than 20) and `locations`.
  - Each location has `source_type` (`paragraph`, `figure/table`, `section_heading`, `abstract`, `title`), `section`, `section_index`, `paragraph_index`, `item_index` (all 1-based), `file`, `start_char`/`end_char` (end exclusive, relative to the stripped string or the caption without its prefix), `match_type`, `locator` and `in_evidence`.
  - Locations inside the annotator's evidence come first.
- **`gold_locations`**: the merged gold list. Each unit (paragraph, caption, heading) appears once with `sources`: which of `evidence`, `highlighted_evidence` and `answer_text` point to it. An ambiguous answer string outside the evidence is not added.
- `gold_sections`, `gold_paragraphs`, `gold_figures_tables` (with caption): the gold list by level
- `referenced_figures_tables`: figures and tables cited (`TABREF`/`FIGREF`) by the gold paragraphs, with file, caption and where they are cited (inferred mapping, see `qasper_refs.py`)
- `reference_list`: readable summary, starting with `GOLD …` lines
