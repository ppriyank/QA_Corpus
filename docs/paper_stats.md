# Paper statistics (`qasper_paper_stats.py`)

Use the stats script to write a JSON report for a split or a single paper:

```bash
python /home/priyank/QA_Corpus/qasper_paper_stats.py \
  --dataset /data/priyank/synthetic/Qasper/qasper-train-v0.3.json \
  --paper-id 1909.00694 \
  --output paper-stats.json
```

The report includes word, character and whitespace counts for the title, abstract, body, captions and combined text; sections, paragraphs, questions and answer-annotation counts; figure/table captions; and ground-truth answer types. Pass `--assets-dir` with an extracted figure/table image directory to include local image file sizes and pixel dimensions (Pillow is needed for dimensions). Page counts, bibliography counts and peer-review opinions are reported as unavailable because they are not included in the QASPER JSON. Dataset-worker answer annotations are reported separately as ground truth.

## Verification

- An independent recount matched `paper-stats.json` exactly on all three splits.
- Nested ` ::: ` headings are counted as written, so parent names are counted again under each child. This adds about 5,216 words to the train body counts.

## Hidden-prompt scan

All 407,060 text fields were scanned across the three splits: titles, abstracts, headings, paragraphs, captions, questions, answers and evidence. The dataset files and project scripts were scanned too. **No text aimed at an AI model was found.** Harmless oddities:

- `1909.12440`: the body is the paper's posted peer reviews.
- `1903.00172`, `1902.09393`: the body is conference author-template instructions.
- A few papers contain garbled Chinese or Arabic characters, and quoted tweets with zero-width spaces.

