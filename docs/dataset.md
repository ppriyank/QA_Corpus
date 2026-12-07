# QASPER dataset

Data lives in `/data/priyank/synthetic/Qasper` (read-only; override with `QASPER_DIR`).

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

## Official evaluator (`qasper_evaluator.py`)

The included `qasper_evaluator.py` reports **Answer F1** and **Evidence F1**, including Answer F1 by answer type (`extractive`, `abstractive`, `boolean`, `none`). It takes predictions as JSONL with `question_id`, `predicted_answer` and `predicted_evidence`. For each question it uses the maximum score over all annotations; missing predictions score 0. Answer F1 is SQuAD-style token F1 after normalization. Unanswerable references have gold answer `"Unanswerable"` and empty evidence. Evidence F1 compares paragraph strings exactly, so predicted evidence must reproduce the gold strings verbatim, including `FLOAT SELECTED: ` captions and any stray whitespace. The optional `--text_evidence_only` flag drops gold evidence that contains `FLOAT SELECTED`.
