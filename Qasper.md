# QASPER Dataset

## Overview

QASPER (Question Answering on Scientific Papers) is a question-answering dataset built around NLP research papers. NLP practitioners wrote information-seeking questions after reading each paper's title and abstract; other practitioners answered them using the full paper and supplied evidence.

- **Dataset version:** 0.3
- **Coverage:** 1,585 papers and 5,049 questions
- **License:** CC BY 4.0
- **Paper:** [Dasigi et al. (NAACL 2021)](https://aclanthology.org/2021.naacl-main.365/)
- **Local data:** `/data/priyank/synthetic/Qasper`

| Split | Papers | Questions | Answer annotations | Answers per question | Sections | Paragraphs | Figures/tables |
|---|---:|---:|---:|---|---:|---:|---:|
| Train | 888 | 2,593 | 2,675 | 1: 2,511; 2: 82 | 12,450 | 47,687 | 6,557 |
| Dev | 281 | 1,005 | 1,764 | 1: 261; 2: 729; 3: 15 | 3,796 | 13,594 | 1,929 |
| Test | 416 | 1,451 | 3,554 | 1: 24; 2: 837; 3: 516; 4-6: 74 | 5,663 | 20,221 | 2,878 |

Answer-type breakdown per annotation (each annotation has exactly one type in v0.3):

| Split | Extractive | Abstractive (free-form) | Yes/No (yes / no) | Unanswerable |
|---|---:|---:|---:|---:|
| Train | 1,363 | 622 | 409 (225 / 184) | 281 |
| Dev | 962 | 431 | 208 (105 / 103) | 163 |
| Test | 1,817 | 878 | 493 (281 / 212) | 366 |

Train is mostly single-annotated, while dev and test usually have 2+ annotations per question. Annotators often disagree on the answer type: 19 train, 261 dev and 568 test questions have annotations of two or more types (for example, one annotator answers and another marks the question unanswerable).

The split files are `qasper-train-v0.3.json`, `qasper-dev-v0.3.json`, and `qasper-test-v0.3.json`. `qasper-train-dev-v0.3.tgz` contains train, dev and `README.md`. `qasper-test-and-evaluator-v0.3.tgz` contains test, `qasper_evaluator.py` and `README-test.md`. The extracted files in the folder are identical to the archive contents. Keep the test split for final evaluation.

## Data structure

Each file is one JSON object keyed by arXiv paper ID (for example, `1909.00694`). Each paper record has exactly these keys:

```
{
  "title": str,
  "abstract": str,
  "full_text": [ {"section_name": str | null, "paragraphs": [str, ...]}, ... ],
  "figures_and_tables": [ {"file": str, "caption": str}, ... ],
  "qas": [
    {
      "question": str, "question_id": str, "question_writer": str,
      "nlp_background": str, "topic_background": str, "paper_read": str, "search_query": str,
      "answers": [
        {
          "answer": {
            "unanswerable": bool, "extractive_spans": [str], "yes_no": bool | null,
            "free_form_answer": str, "evidence": [str], "highlighted_evidence": [str]
          },
          "annotation_id": str, "worker_id": str
        }
      ]
    }
  ]
}
```

- `full_text` is an ordered list of sections, extracted from S2ORC. Subsections are flattened into one list, and their names show the nesting with `" ::: "`, for example `Experiments ::: Main Results`. About 30% of sections are nested this way. The abstract is a separate field and is not part of `full_text`.
- Some fields are irregular: `section_name` is `null` for 12 sections, some paragraphs are empty strings (805 train, 328 dev, 404 test), a few sections have no paragraphs, and train paper `1801.07804` has an empty `full_text` but still has 3 questions.
- `figures_and_tables` is a list of `{file, caption}` objects. The bundled README calls it a `figure_and_table_captions` dict, but that description is wrong. 34 papers have no figures or tables.
- `question_id` values are unique within each split.

The released archives include the JSON metadata and text. Separate figure/table image archives are linked in the included dataset READMEs and are not included in the downloaded split archives.

## Available annotations

### Per question

- `question`: question text; `question_id`: unique question identifier (40-character hex hash)
- `question_writer`: writer identifier
- `nlp_background`: writer's NLP experience (`zero`, `two`, `five`, `infinity`, or empty string)
- `topic_background`: writer's familiarity with the paper's topic (`unfamiliar`, `familiar`, `research`, or empty string; no `null` values occur in the data)
- `paper_read`: `no`, `somewhat`, `yes`, or empty string
- `search_query`: query used to find the paper's abstract; an empty string when not given. About a third of questions have one.

### Per answer annotation

A question can have multiple answer annotations from different workers, listed in `answers`. Each annotation includes `annotation_id`, `worker_id`, and an `answer` object with:

- `unanswerable`: whether the question cannot be answered from the paper
- `extractive_spans`: list of answer spans copied from the paper. The official evaluator joins them with `", "`. About 97% occur verbatim (or after whitespace normalization) in the full text; the rest do not.
- `free_form_answer`: a written, free-form answer (empty string otherwise). It is usually a paraphrase and is rarely found verbatim in the paper.
- `yes_no`: `true` = Yes, `false` = No, and `null` for any annotation that is not a yes/no answer. Test for `is not None`, not truthiness.
- `evidence`: list of whole paragraphs or selected figures/tables (see below)
- `highlighted_evidence`: the sentences the answer provider actually selected. These can be partial sentences, can cross paragraph boundaries, and can include section headings in the form `"Section ::: Sub\ntext"`.

Unanswerable answers use `unanswerable: true`. Other answers have exactly one of `extractive_spans`, `free_form_answer`, or `yes_no` set. Version 0.3 corrected about 0.6% of v0.2 annotations that had conflicting answer types; no conflicting annotation remains in v0.3.

### How evidence maps to the paper

| Evidence string kind | Train | Dev | Test |
|---|---:|---:|---:|
| Total `evidence` strings | 4,209 | 2,808 | 5,744 |
| Exactly equal to a `full_text` paragraph | 3,534 | 2,349 | 4,855 |
| Equal to a paragraph only after whitespace normalization (usually trailing or leading spaces or newlines) | 142 | 77 | 208 |
| `FLOAT SELECTED: <caption>` | 386 | 253 | 459 |
| Equal to a section heading (`section_name`), not a paragraph | 147 | 129 | 222 |
| Matches nothing else | 0 | 0 | 0 |

- Figure/table evidence always begins with the exact prefix `"FLOAT SELECTED: "`, followed by text that exactly matches a `caption` in that paper's `figures_and_tables`. The same string almost always also appears in `highlighted_evidence` (1 exception, in test).
- Textual evidence is never taken from the abstract or title.
- `evidence` is empty for every unanswerable annotation, and also for some answerable ones (train: 83 yes/no and 3 others). A few unanswerable annotations still have non-empty `highlighted_evidence`, and some answerable annotations have empty `highlighted_evidence`.
- A few annotations list the same evidence paragraph twice.

## Evaluation

The included `qasper_evaluator.py` reports **Answer F1** and **Evidence F1**, including Answer F1 by answer type (`extractive`, `abstractive`, `boolean`, `none`). It takes predictions as JSONL with `question_id`, `predicted_answer` and `predicted_evidence`. For each question it uses the maximum score over all annotations; missing predictions score 0. Answer F1 is SQuAD-style token F1 after normalization. Unanswerable references have gold answer `"Unanswerable"` and empty evidence. Evidence F1 compares paragraph strings exactly, so predicted evidence must reproduce the gold strings verbatim, including `FLOAT SELECTED: ` captions and any stray whitespace. The optional `--text_evidence_only` flag drops gold evidence that contains `FLOAT SELECTED`.

## Running Qwen evaluation

Install the Python dependencies if needed:

```bash
python -m pip install -U "torch==2.8.0" "transformers>=4.57.0" qwen-vl-utils accelerate scikit-learn
```

The script indexes text from all 888 training papers with TF-IDF, retrieves candidate passages, and uses `Qwen/Qwen3-VL-Reranker-8B` to rerank them. A separate answer model then receives the top passages and the question. Gold answers are used only for scoring; they are not included in either model's prompt. Predictions are checkpointed as JSONL so an interrupted run can resume.

```bash
bash /home/priyank/QA_Corpus/Qwen.sh --limit 3
bash /home/priyank/QA_Corpus/Qwen.sh
```

The reranker defaults to `Qwen/Qwen3-VL-Reranker-8B`; the answer generator defaults to `Qwen/Qwen3.6-7B`. Override them with `--reranker-model-id` and `--model-id` as needed. The script writes predictions and Answer F1, Evidence F1, and highlighted-evidence F1 metrics under `/data/priyank/synthetic/Qasper`.

## Building an answer-location sheet

Run the separate scraper to map each answer annotation, evidence paragraph, and highlighted sentence to its location in the question's source paper:

```bash
python /home/priyank/QA_Corpus/answer_sheet_scraper.py
```

It writes `/data/priyank/synthetic/Qasper/qasper-train-answer-reference.csv`, with one row per answer annotation. The CSV is written with a UTF-8 BOM, so read it with `encoding="utf-8-sig"`. The train sheet has 2,675 rows. Its columns are:

- `paper_id`, `question_id`, `question`, `annotation_id`, `worker_id`
- `question_index`: a running 1-based question number over the whole file (1 to 2,593), not a per-paper number
- `annotation_index`: the 1-based annotation number within the question
- `answer_type`: `extractive`, `free_form`, `yes`, `no`, or `unanswerable`
- `ground_truth_answer`: the extractive spans joined with `", "`, the free-form text, `Yes`/`No`, or empty for unanswerable
- `answer_text_locations`, `evidence_references`, `highlighted_evidence_references`: JSON lists with one record per reference string. Each record has `reference`, `status` (`found`/`not found`), `total_locations`, `locations_truncated`, and `locations`.
  - Each location has `source_type` (`paragraph`, `figure/table`, `abstract`, `title`), `section`, `section_index` and `paragraph_index` (1-based raw indices into `full_text` and `paragraphs`), `item_index` (1-based into `figures_and_tables`), `file`, `start_char`/`end_char` (zero-based, end exclusive), `match_type` (`exact`, `whitespace-normalized`, or `case-insensitive`), and `locator`.
  - Answer text is searched only for extractive spans and free-form answers. Yes/no and unanswerable annotations have `[]`.
- `reference_list`: a human-readable summary of the same locators

Pitfalls:

- Offsets refer to the reference after `.strip()`. For a figure or table, they refer to the caption without the `FLOAT SELECTED: ` prefix.
- Case-insensitive matches can be spurious.
- Answer text is not found for 588 of 622 free-form answers and 46 of 2,557 extractive spans.
- Evidence not found (132) is entirely section-heading evidence. Another 15 section-heading strings are reported as `found` only because the heading text also occurs inside some paragraph.
- 344 of 3,579 highlighted-evidence strings are not found.
- 53 references are truncated at 20 locations. The sheet records the total match count for each reference.

A byte-identical copy of the sheet is stored in this project folder.

## Evaluating retrieval accuracy

After running the Qwen pipeline and generating its JSONL predictions, compare its pre-reranking TF-IDF candidates and Qwen-reranked passages against the answer-location sheet:

```bash
python /home/priyank/QA_Corpus/evaluate_qasper_retrieval.py
```

By default, this writes summary metrics at `qwen-retrieval-accuracy.json` and per-question hit results at `qwen-retrieval-accuracy-per-question.csv` under `/data/priyank/synthetic/Qasper`. It evaluates only answerable questions with at least one located answer or evidence reference, and reports Hit Rate, Precision, Recall, and MRR at K.
