# Qwen prediction (`evaluate_qasper_qwen.py`, `Qwen.sh`)

`evaluate_qasper_qwen.py` tests whether `Qwen/Qwen3-VL-Reranker-8B` can find where a question is answered when it is given **only the question**. It has access to the whole corpus (all 888 training papers) and decides by itself which paper, section, paragraph or figure answers it. There is no TF-IDF or keyword pre-filter and no separate answer model.

## How the model works

1. **Input is the question only.** For every model call, the only question-specific text is the question string. The paper id, title, question id, answers and evidence are never put in a prompt.
2. **Stage 1: the model picks the paper.** The reranker scores the question against a card for **every** paper in the split: `Title: … / Abstract: …`, truncated to `--max-paper-tokens` (default 384). All 888 papers are ranked by score and the top `--paper-k` (default 3) are kept.
3. **Stage 2: the model picks the location.** The reranker scores the question against every searchable unit of those papers and ranks them. The units are the title, the abstract, each non-empty paragraph and each figure/table caption (as `FLOAT SELECTED: <caption>`), truncated to `--max-passage-tokens` (default 512).
4. **The prediction is the top-ranked location:** paper id and title, section name and index, paragraph index or figure/table item and file, plus the passage text and its score. The top `--top-k` (default 10) locations are also written, for hit@k scoring.

**Scoring.** Each (question, document) pair is formatted exactly as the model's own reranker chat template does it: a fixed system prompt, then `<Instruct>: …<Query>:<question>\n<Document>:<text>`. The relevance score is `sigmoid(logit("yes") − logit("no"))`, taken from the hidden state of the last token. A different instruction is used for each stage:

- Stage 1: *"Given a question about an NLP research paper, retrieve the paper (title and abstract) that the question is asking about."*
- Stage 2: *"Given a question about an NLP research paper, retrieve the passage, figure caption or table caption of the paper that answers the question."*

**No generated answer.** A reranker outputs relevance scores, not text, so the "answer" is the retrieved location and its passage text. Answer F1 is not computed. Only retrieval quality is scored, by `evaluate_qasper_retrieval.py`.

**Gold data is used only after inference.** `gold_paper_id` and `gold_paper_rank` are written to each record for analysis, after the model has scored all papers.

**What to expect.** Many QASPER questions were written while the annotator looked at one specific paper, and they do not identify that paper on their own ("What are the results?", "Which datasets do they use?"). The paper-level score therefore has a natural ceiling well below 100% in this setting. In a 2-question smoke test, "What is the seed lexicon?" ranked its paper 1st of 888 and picked the correct paragraph. "What are the results?" ranked its paper 432nd.

## Output record (one JSON line per question)

| Field | Meaning |
|---|---|
| `question_id`, `question` | The question (the only thing the model saw) |
| `prediction.paper` | Stage-1 top paper: id, title, score |
| `prediction.section` | Top section in stage 2 (its best unit's score), with `units_scored` and `mean_score` |
| `prediction.location` | Top unit: paper, section, paragraph or figure/table index, file, score, full `text` and `text_shown_to_model` |
| `paper_ranking` | Top `--papers-to-record` (default 50) papers: rank, id, title, score, `chosen_for_stage2` |
| `all_paper_scores` | Score of every paper in the corpus (888 for train) |
| `chosen_papers` | The `--paper-k` papers scored in stage 2, each with its stage-1 rank and score, best section and best unit |
| `section_ranking` | Every section of the chosen papers, ranked |
| `retrieved_passages` | Top `--top-k` units with text, token counts and truncation flags. This is what the retrieval scorer reads. Each also has a `caption` field when the unit is a figure/table, and a `references` field (below). |
| `all_scored_passages` | Every unit scored in stage 2, ranked (no text) |
| `model_input` | The query (the question), both instructions, and the exact prompt for the top unit |
| `gold_paper_*` | Analysis only: the true paper, its rank and score, and whether it was chosen |
| `stats` | Units scored, truncations, and seconds spent in each stage |
| `reranker_model_id`, `model_revision`, `settings`, `timestamp` | Run details |

Each record is about 110 KB, so the full train run is about 280 MB. Each launch also appends to `<output>.run.json`: the command, host, GPU, library versions, model snapshot, all flags, the system prompt and the prompt template.

`prediction.paper` (best title and abstract) can differ from the paper of `prediction.location` (best unit in stage 2). Both are kept.

What each passage cites (tables, figures, cited work) and how markers are resolved: see [references.md](references.md).

Section, paragraph and item indices are 1-based and identical to `answer_sheet_scraper.py`.

## Running it

The `QA_Corpus` conda environment already has the required packages (Python 3.11, torch 2.8, transformers 5.x), and the model is cached locally.

```bash
conda activate QA_Corpus
cd ~/QA_Corpus

# quick test: 20 questions on GPU 0
GPUS="0" bash Qwen.sh --limit 20

# full train split: one shard per GPU, then retrieval scoring
nohup bash Qwen.sh > outputs/qwen-run.log 2>&1 &
tail -f outputs/qwen-shard*.log
```

`Qwen.sh` builds `outputs/qasper-train-answer-reference.csv` if it is missing. It then runs `evaluate_qasper_qwen.py` once per GPU (`--num-shards/--shard-id`) and finally runs `evaluate_qasper_retrieval.py` on all shard files. Extra arguments are passed through to the Qwen script. Re-running resumes from the finished question ids; add `--overwrite` to start over.

**Cost.** About 43 s per question on one RTX A6000, almost all of it in stage 1 (888 paper cards). That is roughly 15–16 h for all 2,593 train questions on two GPUs. `--max-paper-tokens 192` roughly halves this, at the cost of shorter abstracts. Lower `--max-batch-tokens` (default 32768) if you run out of GPU memory.

All outputs go to `~/QA_Corpus/outputs/`. `/data/priyank/synthetic/Qasper` is read-only, and the scripts refuse to write there.
