#!/usr/bin/env python3
"""TF-IDF baseline for question-only QASPER retrieval.

Same task and same two stages as evaluate_qasper_qwen.py, with TF-IDF cosine
similarity instead of Qwen3-VL-Reranker-8B. Only the question text is used:

  Stage 1: rank EVERY paper by TF-IDF(question, title + abstract); keep the
           top --paper-k. (The full-text paper rank is also recorded.)
  Stage 2: rank every paragraph, caption, title and abstract of those papers
           by TF-IDF(question, unit) (IDF fitted on all units of the corpus).

Output records use the same fields as the Qwen predictions (prediction,
paper_ranking, retrieved_passages with references, gold_paper_rank, ...), so
evaluate_qasper_retrieval.py scores both systems identically. A paper-level
summary (hit@k, MRR, median rank) is written next to the predictions.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluate_qasper_qwen import (
    DEFAULT_DATASET,
    PROJECT_DIR,
    READ_ONLY_DATA_DIR,
    build_passages,
    passage_reference,
)
from qasper_refs import build_float_map, extract_references

DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "tfidf-baseline-train-predictions.jsonl"


def vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2),
                           sublinear_tf=True)


def full_text(paper: dict[str, Any]) -> str:
    sections = paper.get("full_text") or []
    return "\n".join(
        [paper.get("title") or "", paper.get("abstract") or ""]
        + [s.get("section_name") or "" for s in sections]
        + [p for s in sections for p in s.get("paragraphs") or []]
        + [f.get("caption") or "" for f in paper.get("figures_and_tables") or []]
    )


def rank_summary(ranks: list[int], ks: tuple[int, ...] = (1, 3, 5, 10)) -> dict[str, Any]:
    n = len(ranks)
    return {
        "questions": n,
        **{f"hit@{k}": round(sum(r <= k for r in ranks) / n, 4) for k in ks},
        "mrr": round(sum(1 / r for r in ranks) / n, 4),
        "median_rank": statistics.median(ranks),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--paper-k", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--papers-to-record", type=int, default=50)
    parser.add_argument("--limit", type=int, help="Only the first N questions.")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == READ_ONLY_DATA_DIR or READ_ONLY_DATA_DIR in output.parents:
        parser.error(f"{READ_ONLY_DATA_DIR} is read-only; choose another --output.")
    return args


def main() -> None:
    args = parse_args()
    papers: dict[str, dict[str, Any]] = json.loads(args.dataset.read_text(encoding="utf-8"))
    paper_ids = list(papers)
    position = {p: i for i, p in enumerate(paper_ids)}
    questions = [(pid, qa["question_id"], qa["question"])
                 for pid, paper in papers.items() for qa in paper["qas"]]
    if args.limit:
        questions = questions[: args.limit]
    texts = [q for _, _, q in questions]

    # Stage 1 (and the full-text variant, recorded for comparison).
    card_vec = vectorizer()
    cards = card_vec.fit_transform(
        f"{papers[p].get('title') or ''}\n{papers[p].get('abstract') or ''}" for p in paper_ids)
    card_scores = (card_vec.transform(texts) @ cards.T).toarray()
    full_vec = vectorizer()
    full = full_vec.fit_transform(full_text(papers[p]) for p in paper_ids)
    full_scores = (full_vec.transform(texts) @ full.T).toarray()

    # Stage 2 units; IDF over every unit in the corpus.
    passages = {p: build_passages(p, papers[p]) for p in paper_ids}
    float_maps = {p: build_float_map(papers[p]) for p in paper_ids}
    unit_vec = vectorizer()
    unit_vec.fit(x.text for p in paper_ids for x in passages[p])
    unit_matrix = {p: unit_vec.transform([x.text for x in passages[p]]) for p in paper_ids}
    question_units = unit_vec.transform(texts)

    def rank_of(scores: np.ndarray, gold: str) -> int:
        return int((scores > scores[position[gold]]).sum()) + 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    card_ranks, full_ranks = [], []
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with args.output.open("w", encoding="utf-8") as out:
        for row, (gold, question_id, question) in enumerate(questions):
            scores = card_scores[row]
            order = np.argsort(-scores, kind="stable")
            chosen = [paper_ids[i] for i in order[: args.paper_k]]

            candidates = []
            for p in chosen:
                unit_scores = (unit_matrix[p] @ question_units[row].T).toarray().ravel()
                candidates += list(zip(passages[p], unit_scores))
            candidates.sort(key=lambda x: -x[1])
            retrieved = []
            for rank, (unit, score) in enumerate(candidates[: args.top_k], start=1):
                entry = {"rank": rank, **passage_reference(unit, float(score)),
                         "paper_title": papers[unit.paper_id].get("title"),
                         "text": unit.text,
                         "references": extract_references(unit.text, float_maps[unit.paper_id])}
                retrieved.append(entry)

            card_rank, full_rank = rank_of(scores, gold), rank_of(full_scores[row], gold)
            card_ranks.append(card_rank)
            full_ranks.append(full_rank)
            top = paper_ids[order[0]]
            record = {
                "question_id": question_id,
                "question": question,
                "system": "tfidf",
                "prediction": {
                    "paper": {"paper_id": top, "title": papers[top].get("title"),
                              "score": round(float(scores[order[0]]), 6)},
                    "location": retrieved[0] if retrieved else None,
                },
                "paper_ranking": [
                    {"rank": r, "paper_id": paper_ids[i], "title": papers[paper_ids[i]].get("title"),
                     "score": round(float(scores[i]), 6), "chosen_for_stage2": r <= args.paper_k}
                    for r, i in enumerate(order[: args.papers_to_record], start=1)
                ],
                "retrieved_passages": retrieved,
                "retrieved_paper_ids": list(dict.fromkeys(e["paper_id"] for e in retrieved)),
                "gold_paper_id": gold,
                "gold_paper_rank": card_rank,
                "gold_paper_rank_full_text": full_rank,
                "settings": {"dataset": str(args.dataset), "paper_k": args.paper_k,
                             "top_k": args.top_k, "limit": args.limit},
                "timestamp": stamp,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    summary = {
        "papers_in_corpus": len(paper_ids),
        "paper_retrieval": {
            "title_abstract (stage 1)": rank_summary(card_ranks),
            "full_text": rank_summary(full_ranks),
        },
        "predictions": str(args.output),
    }
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Score it like Qwen:\n  python evaluate_qasper_retrieval.py --predictions "
          f"{args.output} --metrics-output outputs/tfidf-retrieval-accuracy.json "
          "--details-output outputs/tfidf-retrieval-accuracy-per-question.csv")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# How to run
#
#   conda activate QA_Corpus
#   cd ~/QA_Corpus
#   python tfidf_baseline.py                      # ~1 min on CPU, no GPU needed
#   python evaluate_qasper_retrieval.py \
#       --predictions outputs/tfidf-baseline-train-predictions.jsonl \
#       --metrics-output outputs/tfidf-retrieval-accuracy.json \
#       --details-output outputs/tfidf-retrieval-accuracy-per-question.csv
#
# Outputs:
#   outputs/tfidf-baseline-train-predictions.jsonl          same format as Qwen
#   outputs/tfidf-baseline-train-predictions.summary.json   paper hit@k / MRR
#   outputs/tfidf-retrieval-accuracy*.{json,csv}            0/1 + hit@k (scorer)
# ---------------------------------------------------------------------------
