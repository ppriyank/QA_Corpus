#!/usr/bin/env python3
"""Question-only QASPER retrieval with Qwen/Qwen3-VL-Reranker-8B.

The model is given ONLY the question text. It has access to the whole corpus
(all papers of the chosen split, 888 for train) and decides by itself:

  Stage 1 (paper choice):   the reranker scores the question against EVERY
                            paper (title + abstract) and keeps the top
                            --paper-k papers. No lexical / TF-IDF pre-filter.
  Stage 2 (location choice): the reranker scores the question against every
                            paragraph, figure/table caption, title and abstract
                            of those papers and ranks them.

The top-ranked location is the model's prediction (paper, section, paragraph,
figure/table). Nothing else about the question (paper id, title, question id,
answers, evidence) is ever placed in a prompt; the gold paper id is used only
to write the `gold_paper_id` field AFTER inference, for analysis.

A reranker outputs relevance scores, not free text, so there is no generated
answer: the prediction is the retrieved location (and its text).
"""

from __future__ import annotations

import argparse
import os
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from qasper_refs import build_float_map, extract_references


PROJECT_DIR = Path(__file__).resolve().parent
# Dataset folder; override with the QASPER_DIR environment variable.
QASPER_DIR = Path(os.environ.get("QASPER_DIR", "/data/priyank/synthetic/Qasper"))
DEFAULT_DATASET = QASPER_DIR / "qasper-train-v0.3.json"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "qwen3-vl-reranker-train-predictions.jsonl"
DEFAULT_RERANKER = "Qwen/Qwen3-VL-Reranker-8B"
READ_ONLY_DATA_DIR = QASPER_DIR.resolve()

PAPER_INSTRUCTION = (
    "Given a question about an NLP research paper, retrieve the paper "
    "(title and abstract) that the question is asking about."
)
PASSAGE_INSTRUCTION = (
    "Given a question about an NLP research paper, retrieve the passage, "
    "figure caption or table caption of the paper that answers the question."
)
# Same text the model's own reranker chat template (additional_chat_templates/
# reranker.jinja) produces for a text-only query/document pair.
SYSTEM_PROMPT = (
    'Judge whether the Document meets the requirements based on the Query and '
    'the Instruct provided. Note that the answer can only be "yes" or "no".'
)


def format_pair(instruction: str, query: str, document: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n<Instruct>: {instruction}<Query>:{query}"
        f"\n<Document>:{document}<|im_end|>\n<|im_start|>assistant\n"
    )


@dataclass(frozen=True)
class Passage:
    paper_id: str
    source_type: str
    section: str
    text: str
    section_index: Optional[int] = None
    paragraph_index: Optional[int] = None
    item_index: Optional[int] = None
    file: str = ""


def build_passages(paper_id: str, paper: dict[str, Any]) -> list[Passage]:
    """Searchable units of one paper. Indices are 1-based and identical to
    answer_sheet_scraper.py so evaluate_qasper_retrieval.py can match them."""
    passages: list[Passage] = []
    title = paper.get("title") or ""
    abstract = paper.get("abstract") or ""
    if title.strip():
        passages.append(Passage(paper_id, "title", "Title", title))
    if abstract.strip():
        passages.append(Passage(paper_id, "abstract", "Abstract", abstract))
    for section_index, section in enumerate(paper.get("full_text") or [], start=1):
        section_name = section.get("section_name") or "Unlabeled section"
        for paragraph_index, paragraph in enumerate(
            section.get("paragraphs") or [], start=1
        ):
            if paragraph and paragraph.strip():
                passages.append(
                    Passage(
                        paper_id,
                        "paragraph",
                        section_name,
                        paragraph,
                        section_index,
                        paragraph_index,
                    )
                )
    for item_index, item in enumerate(paper.get("figures_and_tables") or [], start=1):
        caption = item.get("caption") or ""
        if caption.strip():
            passages.append(
                Passage(
                    paper_id,
                    "figure/table",
                    "Figure/table",
                    f"FLOAT SELECTED: {caption}",
                    item_index=item_index,
                    file=item.get("file", ""),
                )
            )
    return passages


def passage_reference(passage: Passage, score: float) -> dict[str, Any]:
    return {
        "paper_id": passage.paper_id,
        "source_type": passage.source_type,
        "section": passage.section,
        "section_index": passage.section_index,
        "paragraph_index": passage.paragraph_index,
        "item_index": passage.item_index,
        "file": passage.file,
        "score": round(score, 6),
    }


class QwenVLReranker:
    """Text-only scorer: P(yes) from the last-token hidden state."""

    def __init__(self, model_id: str, device: str) -> None:
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=device
        )
        model.eval()
        self.model = model
        self.device = model.get_input_embeddings().weight.device
        snapshot = Path(getattr(model.config, "_name_or_path", "") or "")
        try:
            from huggingface_hub import snapshot_download

            snapshot = Path(snapshot_download(model_id, local_files_only=True))
        except Exception:
            pass
        self.revision = snapshot.name if snapshot.name else None
        self.snapshot_path = str(snapshot)
        vocabulary = self.tokenizer.get_vocab()
        yes_id, no_id = vocabulary["yes"], vocabulary["no"]
        weights = model.get_output_embeddings().weight
        self.score_delta = (weights[yes_id] - weights[no_id]).detach().float()

    def truncate(self, text: str, max_tokens: int) -> tuple[str, int, bool]:
        """(text shown to the model, original token count, was it truncated)."""
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= max_tokens:
            return text, len(ids), False
        return self.tokenizer.decode(ids[:max_tokens]), len(ids), True

    def score(
        self, instruction: str, query: str, documents: list[str], max_batch_tokens: int
    ) -> list[float]:
        texts = [format_pair(instruction, query, document) for document in documents]
        encoded = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
        order = sorted(range(len(texts)), key=lambda i: len(encoded[i]))
        scores = [0.0] * len(texts)
        start = 0
        while start < len(order):
            # Length-sorted dynamic batches bounded by padded token count.
            end = start + 1
            while (
                end < len(order)
                and len(encoded[order[end]]) * (end - start + 1) <= max_batch_tokens
            ):
                end += 1
            batch = order[start:end]
            width = len(encoded[batch[-1]])
            pad = self.tokenizer.pad_token_id
            input_ids = torch.full((len(batch), width), pad, dtype=torch.long)
            attention = torch.zeros((len(batch), width), dtype=torch.long)
            for row, i in enumerate(batch):
                ids = encoded[i]
                input_ids[row, width - len(ids) :] = torch.tensor(ids)
                attention[row, width - len(ids) :] = 1
            with torch.inference_mode():
                hidden = self.model.model(
                    input_ids=input_ids.to(self.device),
                    attention_mask=attention.to(self.device),
                    use_cache=False,
                ).last_hidden_state[:, -1, :]
                logits = hidden.float() @ self.score_delta.to(hidden.device)
                batch_scores = torch.sigmoid(logits).cpu().tolist()
            for i, value in zip(batch, batch_scores):
                scores[i] = value
            start = end
        return scores


def write_run_metadata(
    args: argparse.Namespace, reranker: "QwenVLReranker", n_papers: int, n_questions: int
) -> None:
    """Append one entry per launch to <output>.run.json (resumed runs add entries)."""
    import platform
    import sys

    import transformers

    path = args.output.with_suffix(".run.json")
    runs = json.loads(path.read_text()) if path.exists() and not args.overwrite else []
    runs.append({
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "command": [sys.executable, *sys.argv],
        "host": platform.node(),
        "gpu": torch.cuda.get_device_name(reranker.device) if reranker.device.type == "cuda" else None,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "reranker_model_id": args.reranker_model_id,
        "model_revision": reranker.revision,
        "model_path": reranker.snapshot_path,
        "dtype": "bfloat16",
        "dataset": str(args.dataset),
        "papers_in_corpus": n_papers,
        "questions_in_shard": n_questions,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "system_prompt": SYSTEM_PROMPT,
        "stage1_instruction": PAPER_INSTRUCTION,
        "stage2_instruction": PASSAGE_INSTRUCTION,
        "prompt_template": format_pair("{instruction}", "{question}", "{document}"),
        "stage1_document_template": "Title: {title}\nAbstract: {abstract}",
    })
    path.write_text(json.dumps(runs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_done(path: Path, model_id: str, num_shards: int, shard_id: int) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("reranker_model_id") != model_id:
                raise ValueError(
                    f"{path}:{line_number} came from another model; "
                    "use --overwrite or another --output."
                )
            sharding = (record.get("settings") or {}).get("sharding")
            if sharding and sharding != [shard_id, num_shards]:
                raise ValueError(
                    f"{path}:{line_number} was written as shard {sharding[0]} of "
                    f"{sharding[1]}, but this run is shard {shard_id} of {num_shards}. "
                    "Mixing shard layouts duplicates questions across files: "
                    "use --overwrite, or delete the old shard files first."
                )
            done.add(record["question_id"])
    return done


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--reranker-model-id", default=DEFAULT_RERANKER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--paper-k", type=int, default=3,
        help="Papers kept from stage 1 (each is fully scored in stage 2).",
    )
    parser.add_argument(
        "--top-k", type=int, default=10, help="Ranked locations written per question."
    )
    parser.add_argument(
        "--papers-to-record", type=int, default=50,
        help="Papers written with titles in paper_ranking (all papers' scores "
        "are always kept in all_paper_scores).",
    )
    parser.add_argument("--max-paper-tokens", type=int, default=384,
                        help="Title+abstract token budget per paper in stage 1.")
    parser.add_argument("--max-passage-tokens", type=int, default=512)
    parser.add_argument("--max-batch-tokens", type=int, default=32768)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Only the first N questions.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for name in ("paper_k", "top_k", "papers_to_record", "max_paper_tokens",
                 "max_passage_tokens", "max_batch_tokens", "num_shards"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    if not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard-id must be in [0, --num-shards).")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")
    output = args.output.resolve()
    for data_dir in {READ_ONLY_DATA_DIR, args.dataset.resolve().parent}:
        if output == data_dir or data_dir in output.parents:
            parser.error(f"{data_dir} is read-only; choose another --output.")
    return args


def main() -> None:
    args = parse_args()
    with args.dataset.open(encoding="utf-8") as file:
        papers: dict[str, dict[str, Any]] = json.load(file)

    questions = [
        (paper_id, qa["question_id"], qa["question"])
        for paper_id, paper in papers.items()
        for qa in paper["qas"]
    ]
    if args.limit is not None:
        questions = questions[: args.limit]
    questions = questions[args.shard_id :: args.num_shards]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set() if args.overwrite else load_done(
        args.output, args.reranker_model_id, args.num_shards, args.shard_id
    )
    todo = [q for q in questions if q[1] not in done]
    print(f"{len(papers)} papers in corpus; {len(questions)} questions in shard; "
          f"{len(todo)} to run.", flush=True)

    reranker = QwenVLReranker(args.reranker_model_id, args.device)
    write_run_metadata(args, reranker, len(papers), len(questions))

    paper_ids = list(papers)
    paper_position = {p: i for i, p in enumerate(paper_ids)}
    # (text shown to the model, original token count, truncated?)
    paper_cards = [
        reranker.truncate(
            f"Title: {papers[p].get('title') or ''}\n"
            f"Abstract: {papers[p].get('abstract') or ''}",
            args.max_paper_tokens,
        )
        for p in paper_ids
    ]
    passages_by_paper = {p: build_passages(p, papers[p]) for p in paper_ids}
    float_maps = {p: build_float_map(papers[p]) for p in paper_ids}
    passage_docs = {
        p: [reranker.truncate(x.text, args.max_passage_tokens) for x in items]
        for p, items in passages_by_paper.items()
    }

    with args.output.open("w" if args.overwrite else "a", encoding="utf-8") as out:
        for count, (gold_paper_id, question_id, question) in enumerate(todo, start=1):
            t0 = time.time()
            # ---- Stage 1: the model scores EVERY paper. The ONLY question-
            # specific input to the model, in both stages, is `question`.
            paper_scores = reranker.score(
                PAPER_INSTRUCTION, question, [c[0] for c in paper_cards],
                args.max_batch_tokens,
            )
            paper_rank = sorted(
                range(len(paper_ids)), key=lambda i: paper_scores[i], reverse=True
            )
            rank_of_paper = {paper_ids[i]: r for r, i in enumerate(paper_rank, start=1)}
            chosen = [paper_ids[i] for i in paper_rank[: args.paper_k]]
            t1 = time.time()

            # ---- Stage 2: the model scores every unit of the chosen papers.
            candidates: list[Passage] = []
            docs: list[tuple[str, int, bool]] = []
            for p in chosen:
                candidates.extend(passages_by_paper[p])
                docs.extend(passage_docs[p])
            passage_scores = reranker.score(
                PASSAGE_INSTRUCTION, question, [d[0] for d in docs], args.max_batch_tokens
            )
            t2 = time.time()
            order = sorted(
                range(len(candidates)), key=lambda i: passage_scores[i], reverse=True
            )

            def located(i: int, rank: int, with_text: bool) -> dict[str, Any]:
                entry = {"rank": rank, **passage_reference(candidates[i], passage_scores[i])}
                entry["paper_title"] = papers[candidates[i].paper_id].get("title")
                entry["tokens"], entry["truncated"] = docs[i][1], docs[i][2]
                if with_text:
                    entry["text"] = candidates[i].text
                    entry["text_shown_to_model"] = docs[i][0]
                    c = candidates[i]
                    if c.source_type == "figure/table":
                        entry["caption"] = c.text[len("FLOAT SELECTED: "):]
                    entry["references"] = extract_references(
                        c.text, float_maps[c.paper_id]
                    )
                return entry

            retrieved = [located(i, r, True) for r, i in enumerate(order[: args.top_k], 1)]
            all_passages = [located(i, r, False) for r, i in enumerate(order, 1)]

            # Tables/figures: the model scores every caption of the chosen
            # papers in stage 2, so each table a passage cites also gets the
            # model's own score and rank for that caption.
            float_units = {
                (e["paper_id"], e["item_index"]): e
                for e in all_passages
                if e["source_type"] == "figure/table"
            }

            def caption_of(paper_id: str, item_index: Optional[int]) -> Optional[str]:
                items = papers[paper_id].get("figures_and_tables") or []
                if item_index is None or not 1 <= item_index <= len(items):
                    return None
                return items[item_index - 1].get("caption")

            for e in retrieved:
                enriched = []
                for f in e["references"]["figures_tables"]:
                    unit = float_units.get((e["paper_id"], f.get("item_index")))
                    enriched.append({
                        **f,
                        "model_score": unit["score"] if unit else None,
                        "model_rank": unit["rank"] if unit else None,
                    })
                e["references"]["figures_tables"] = enriched
            referenced_floats: dict[tuple, dict[str, Any]] = {}
            for e in retrieved:
                for f in e["references"]["figures_tables"]:
                    entry = referenced_floats.setdefault(
                        (e["paper_id"], f["marker"]),
                        {"paper_id": e["paper_id"], **f, "cited_by_ranks": []},
                    )
                    entry["cited_by_ranks"].append(e["rank"])
            top_float = next(
                (e for e in all_passages if e["source_type"] == "figure/table"), None
            )
            if top_float:
                top_float = {**top_float,
                             "caption": caption_of(top_float["paper_id"], top_float["item_index"])}

            # Section ranking: a section's score is its best unit's score.
            # Title, abstract and the figure/table block count as one section
            # each (same grouping as evaluate_qasper_retrieval.py).
            sections: dict[tuple, dict[str, Any]] = {}
            for i in order:
                c = candidates[i]
                key = (c.paper_id, c.source_type, c.section_index)
                s = sections.get(key)
                if s is None:
                    s = sections[key] = {
                        "paper_id": c.paper_id,
                        "paper_title": papers[c.paper_id].get("title"),
                        "source_type": c.source_type,
                        "section": c.section,
                        "section_index": c.section_index,
                        "score": round(passage_scores[i], 6),
                        "best_unit": {"paragraph_index": c.paragraph_index,
                                      "item_index": c.item_index, "file": c.file},
                        "_scores": [],
                    }
                s["_scores"].append(passage_scores[i])
            section_ranking = []
            for r, s in enumerate(sections.values(), start=1):
                scores = s.pop("_scores")
                s.update(rank=r, units_scored=len(scores),
                         mean_score=round(sum(scores) / len(scores), 6))
                section_ranking.append(s)

            chosen_papers = []
            for p in chosen:
                best_section = next(s for s in section_ranking if s["paper_id"] == p)
                best_unit = next(e for e in all_passages if e["paper_id"] == p)
                chosen_papers.append({
                    "paper_id": p,
                    "title": papers[p].get("title"),
                    "stage1_rank": rank_of_paper[p],
                    "stage1_score": round(paper_scores[paper_position[p]], 6),
                    "units_scored": len(passages_by_paper[p]),
                    "best_section": {k: best_section[k] for k in
                                     ("section", "section_index", "source_type", "score", "rank")},
                    "best_unit": {k: best_unit[k] for k in
                                  ("source_type", "section", "section_index",
                                   "paragraph_index", "item_index", "file", "score", "rank")},
                })

            top_paper = paper_ids[paper_rank[0]]
            gold_position = paper_position[gold_paper_id]
            record = {
                "question_id": question_id,
                "question": question,
                # The model's answer: which paper, section and unit.
                "prediction": {
                    "paper": {
                        "paper_id": top_paper,
                        "title": papers[top_paper].get("title"),
                        "score": round(paper_scores[paper_rank[0]], 6),
                    },
                    "section": section_ranking[0] if section_ranking else None,
                    "location": retrieved[0] if retrieved else None,
                    # Tables/figures cited by the predicted unit (inferred
                    # marker mapping), each with the model's score and rank.
                    "referenced_figures_tables": (
                        retrieved[0]["references"]["figures_tables"] if retrieved else []
                    ),
                    # The figure/table caption the model itself scored highest.
                    "figure_table": top_float,
                },
                # Every table/figure cited by any of the top-k units.
                "referenced_figures_tables": sorted(
                    referenced_floats.values(),
                    key=lambda f: (f["model_rank"] is None, f["model_rank"] or 0),
                ),
                "paper_ranking": [
                    {
                        "rank": r,
                        "paper_id": paper_ids[i],
                        "title": papers[paper_ids[i]].get("title"),
                        "score": round(paper_scores[i], 6),
                        "chosen_for_stage2": r <= args.paper_k,
                        "card_truncated": paper_cards[i][2],
                    }
                    for r, i in enumerate(paper_rank[: args.papers_to_record], start=1)
                ],
                "all_paper_scores": {
                    paper_ids[i]: round(paper_scores[i], 6) for i in paper_rank
                },
                "chosen_papers": chosen_papers,
                "section_ranking": section_ranking,
                "retrieved_passages": retrieved,
                "all_scored_passages": all_passages,
                "retrieved_paper_ids": list(dict.fromkeys(e["paper_id"] for e in retrieved)),
                # Exactly what the model received (question-only query).
                "model_input": {
                    "query": question,
                    "stage1_instruction": PAPER_INSTRUCTION,
                    "stage2_instruction": PASSAGE_INSTRUCTION,
                    "example_stage2_prompt": (
                        format_pair(PASSAGE_INSTRUCTION, question, docs[order[0]][0])
                        if order else None
                    ),
                },
                # Analysis only; never shown to the model.
                "gold_paper_id": gold_paper_id,
                "gold_paper_title": papers[gold_paper_id].get("title"),
                "gold_paper_rank": rank_of_paper[gold_paper_id],
                "gold_paper_score": round(paper_scores[gold_position], 6),
                "gold_paper_chosen": gold_paper_id in chosen,
                "stats": {
                    "papers_scored": len(paper_ids),
                    "units_scored": len(candidates),
                    "stage2_units_truncated": sum(d[2] for d in docs),
                    "stage1_seconds": round(t1 - t0, 2),
                    "stage2_seconds": round(t2 - t1, 2),
                },
                "reranker_model_id": args.reranker_model_id,
                "model_revision": reranker.revision,
                "settings": {
                    "dataset": str(args.dataset),
                    "paper_k": args.paper_k,
                    "top_k": args.top_k,
                    "max_paper_tokens": args.max_paper_tokens,
                    "max_passage_tokens": args.max_passage_tokens,
                    "sharding": [args.shard_id, args.num_shards],
                    "limit": args.limit,
                },
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[{count}/{len(todo)}] {question_id[:8]} gold paper rank "
                f"{record['gold_paper_rank']} ({time.time() - t0:.1f}s)",
                flush=True,
            )
    print(f"Predictions: {args.output}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# How to run
#
#   conda activate QA_Corpus
#   cd ~/QA_Corpus
#
#   # Smoke test: 3 questions on GPU 0
#   python evaluate_qasper_qwen.py --limit 3 \
#       --output outputs/smoke-predictions.jsonl --overwrite
#
#   # Full train split on both GPUs (one shard per GPU, run in parallel)
#   for i in 0 1; do
#     CUDA_VISIBLE_DEVICES=$i nohup python evaluate_qasper_qwen.py \
#         --num-shards 2 --shard-id $i \
#         --output outputs/qwen3-vl-reranker-train-predictions.shard$i.jsonl \
#         > outputs/qwen-shard$i.log 2>&1 &
#   done
#   # (or simply: bash Qwen.sh)
#
#   # Then score retrieval quality against the scraped ground truth:
#   python evaluate_qasper_retrieval.py --predictions \
#       outputs/qwen3-vl-reranker-train-predictions.shard0.jsonl \
#       outputs/qwen3-vl-reranker-train-predictions.shard1.jsonl
#
# Notes
#   * The model sees only the question; it ranks all papers itself.
#   * Re-running the same command resumes (finished question ids are skipped);
#     --overwrite starts over.
#   * /data/priyank/synthetic/Qasper is read-only; outputs go to ./outputs.
#   * Key flags: --paper-k (papers scored in stage 2), --top-k (locations
#     written), --max-paper-tokens / --max-passage-tokens (truncation),
#     --max-batch-tokens (lower it if you run out of GPU memory).
# ---------------------------------------------------------------------------
