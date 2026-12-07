#!/usr/bin/env python3
"""Score Qwen's retrieved passages against QASPER answer-location references."""

from __future__ import annotations

import argparse
import csv
import json
import time
import sys
from pathlib import Path
from typing import Any, Optional, Tuple


OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
DEFAULT_ANSWER_SHEET = OUTPUT_DIR / "qasper-train-answer-reference.csv"
# Every shard file of the train run (one per GPU), whatever the GPU count.
DEFAULT_PREDICTIONS = sorted(OUTPUT_DIR.glob("qwen3-vl-reranker-train-predictions.shard*.jsonl"))
DEFAULT_METRICS = OUTPUT_DIR / "qwen-retrieval-accuracy.json"
DEFAULT_DETAILS = OUTPUT_DIR / "qwen-retrieval-accuracy-per-question.csv"
REFERENCE_FIELDS = {
    "answer_text": "answer_text_locations",
    "evidence": "evidence_references",
    "highlighted_evidence": "highlighted_evidence_references",
}

LocationKey = Tuple[str, str, str, str, str, str]
# Granularity of a match: the whole paper, a section (paragraph section index,
# title, abstract, or the figure/table block), or the exact passage.
LEVELS = {
    "paper": lambda key: key[:1],
    # A gold "section_heading" reference (no paragraph) is credited by any passage in that section.
    "section": lambda key: (key[0], "paragraph" if key[1] == "section_heading" else key[1], key[2]),
    "passage": lambda key: key,
}


def location_key(paper_id: str, location: dict[str, Any]) -> LocationKey:
    def index_value(name: str) -> str:
        value = location.get(name)
        return "" if value is None else str(value)

    return (
        paper_id,
        location.get("source_type", ""),
        index_value("section_index"),
        index_value("paragraph_index"),
        index_value("item_index"),
        location.get("file", ""),
    )


def load_available_references(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], int, dict[str, int]]:
    csv.field_size_limit(10_000_000)
    questions: dict[str, dict[str, Any]] = {}
    seen_question_ids: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            question_id = row["question_id"]
            question = questions.setdefault(
                question_id,
                {
                    "paper_id": row["paper_id"],
                    "question": row["question"],
                    "annotations": 0,
                    "answerable": False,
                    "locations": {
                        "answer_text": {},
                        "evidence": {},
                        "highlighted_evidence": {},
                    },
                },
            )
            if question["paper_id"] != row["paper_id"]:
                raise ValueError(
                    f"Question {question_id} is associated with multiple papers."
                )
            question["annotations"] += 1
            seen_question_ids.add(question_id)

            if row["answer_type"] in {"unanswerable", "unspecified"}:
                continue
            question["answerable"] = True
            for category, field in REFERENCE_FIELDS.items():
                records = json.loads(row[field] or "[]")
                for record in records:
                    if record.get("status") not in ("found", "partially found"):
                        continue
                    for location in record.get("locations", []):
                        key = location_key(row["paper_id"], location)
                        question["locations"][category].setdefault(key, location)

    available = {}
    excluded = {"unanswerable_only": 0, "answerable_without_located_reference": 0}
    for question_id, question in questions.items():
        question["locations"]["figure_table"] = {
            key: location
            for key, location in question["locations"]["evidence"].items()
            if key[1] == "figure/table"
        }
        all_locations = set().union(
            *(set(items) for items in question["locations"].values())
        )
        if all_locations:
            question["locations"]["combined"] = {
                key: next(
                    locations[key]
                    for category, locations in question["locations"].items()
                    if category != "combined" and key in locations
                )
                for key in all_locations
            }
            available[question_id] = question
        elif question["answerable"]:
            excluded["answerable_without_located_reference"] += 1
        else:
            excluded["unanswerable_only"] += 1
    return available, len(seen_question_ids), excluded


DUPLICATES_DROPPED: list[dict[str, str]] = []


def load_predictions(paths: list[Path]) -> dict[str, dict[str, Any]]:
    """Load prediction files. A question repeated WITHIN one file is an error.
    A question found in several files (e.g. leftovers from an earlier run
    with a different GPU count) keeps its newest record (by `timestamp`,
    else the file's modification time), and each drop is reported."""
    if not paths:
        raise SystemExit("No prediction files given or found (expected outputs/"
                         "qwen3-vl-reranker-train-predictions.shard*.jsonl).")
    predictions: dict[str, dict[str, Any]] = {}
    for path in paths:
        for question_id, prediction in load_prediction_file(path).items():
            old = predictions.get(question_id)
            if old is not None:
                keep_new = prediction["_written"] >= old["_written"]
                kept, dropped = (prediction, old) if keep_new else (old, prediction)
                DUPLICATES_DROPPED.append({
                    "question_id": question_id,
                    "kept": kept["_source"],
                    "dropped": dropped["_source"],
                })
                prediction = kept
            predictions[question_id] = prediction
    if DUPLICATES_DROPPED:
        print(f"WARNING: {len(DUPLICATES_DROPPED)} question(s) appear in more than one "
              "prediction file; the newest record of each is used "
              "(listed under duplicate_predictions_dropped). Old shard files from "
              "earlier runs are the usual cause.", file=sys.stderr)
    return predictions


def load_prediction_file(path: Path) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
    file_time = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(path.stat().st_mtime))
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            prediction = json.loads(line)
            question_id = prediction["question_id"]
            if not isinstance(prediction.get("retrieved_passages"), list):
                raise ValueError(
                    f"{path}:{line_number} has no retrieved_passages metadata. "
                    "Regenerate predictions with the updated Qwen evaluation script."
                )
            if question_id in predictions:
                raise ValueError(
                    f"{path}:{line_number} repeats question {question_id} "
                    "within the same file."
                )
            prediction["_source"] = f"{path}:{line_number}"
            # Records from older runs have no timestamp: use the file's
            # modification time (same format, so strings compare in time order).
            prediction["_written"] = prediction.get("timestamp") or file_time
            predictions[question_id] = prediction
    return predictions


def ranked_location_keys(
    prediction: Optional[dict[str, Any]], field: str
) -> list[LocationKey]:
    if prediction is None:
        return []
    passages = prediction.get(field)
    if not isinstance(passages, list):
        return []
    keys = []
    for passage in passages:
        if not isinstance(passage, dict) or not passage.get("paper_id"):
            raise ValueError(
                f"Invalid {field} entry for question {prediction['question_id']}."
            )
        keys.append(location_key(passage["paper_id"], passage))
    return list(dict.fromkeys(keys))


def metric_summary(
    questions: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    reference_category: str,
    prediction_field: str,
    ks: list[int],
    level: str = "passage",
) -> dict[str, Any]:
    project = LEVELS[level]
    eligible = [
        (question_id, question)
        for question_id, question in questions.items()
        if question["locations"].get(reference_category)
    ]
    metrics: dict[str, Any] = {"questions": len(eligible)}
    for k in ks:
        hit_count = 0
        reciprocal_ranks = []
        total_precision = 0.0
        total_recall = 0.0
        for question_id, question in eligible:
            relevant = {project(key) for key in question["locations"][reference_category]}
            ranked = ranked_location_keys(predictions.get(question_id), prediction_field)
            top = list(dict.fromkeys(project(key) for key in ranked))[:k]
            hits = [index for index, key in enumerate(top, start=1) if key in relevant]
            hit_count += bool(hits)
            reciprocal_ranks.append(1 / hits[0] if hits else 0.0)
            total_precision += len(set(top) & relevant) / k
            total_recall += len(set(top) & relevant) / len(relevant)
        denominator = len(eligible) or 1
        metrics[f"hit_rate@{k}"] = hit_count / denominator
        metrics[f"precision@{k}"] = total_precision / denominator
        metrics[f"recall@{k}"] = total_recall / denominator
        metrics[f"mrr@{k}"] = sum(reciprocal_ranks) / denominator
    return metrics


def section_given_paper(
    questions: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    reference_category: str,
    prediction_field: str,
    ks: list[int],
) -> dict[str, Any]:
    """Section hit@k among questions whose gold paper is in the top-k passages."""
    metrics: dict[str, Any] = {}
    for k in ks:
        paper_hits = section_hits = 0
        for question_id, question in questions.items():
            gold = question["locations"].get(reference_category)
            if not gold:
                continue
            top = ranked_location_keys(predictions.get(question_id), prediction_field)[:k]
            if {key[:1] for key in top} & {key[:1] for key in gold}:
                paper_hits += 1
                section_hits += bool({key[:3] for key in top} & {key[:3] for key in gold})
        metrics[f"questions_with_paper_hit@{k}"] = paper_hits
        metrics[f"section_hit_rate_given_paper@{k}"] = section_hits / (paper_hits or 1)
    return metrics


def serialize_location(key: LocationKey, location: dict[str, Any]) -> dict[str, Any]:
    return {
        "paper_id": key[0],
        "source_type": key[1],
        "section_index": location.get("section_index"),
        "paragraph_index": location.get("paragraph_index"),
        "item_index": location.get("item_index"),
        "file": location.get("file", ""),
        "locator": location.get("locator", ""),
    }


TOP1_FIELDS = (
    "paper_correct",
    "section_correct",
    "paragraph_correct",
    "figure_caption_correct",
    "figure_caption_correct_incl_references",
)


def top1_scores(
    question: dict[str, Any], prediction: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """0/1 scores for the model's single prediction (its top-ranked unit)
    against the gold EVIDENCE locations, pooled over annotators.

    "" means not applicable: section needs gold evidence, paragraph needs a
    gold evidence paragraph, figure/caption needs gold figure/table evidence.
    figure_caption_correct: the predicted unit IS a gold figure/table.
    ..._incl_references: also 1 if the predicted paragraph cites a gold
    figure/table (marker mapping from evaluate_qasper_qwen.py, inferred).
    A missing prediction scores 0 wherever applicable.
    """
    gold = question["locations"]["evidence"]
    passages = (prediction or {}).get("retrieved_passages") or []
    top = passages[0] if passages else None
    top_key = location_key(top["paper_id"], top) if top else None

    def score(applicable: bool, correct: bool) -> Any:
        return "" if not applicable else int(bool(top_key) and correct)

    gold_paragraphs = {k for k in gold if k[1] == "paragraph"}
    gold_floats = {k for k in gold if k[1] == "figure/table"}
    referenced = set()
    if top:
        for f in (top.get("references") or {}).get("figures_tables", []):
            if f.get("item_index") is not None:
                referenced.add((top["paper_id"], "figure/table", str(f["item_index"])))
    return {
        "paper_correct": score(True, top_key is not None and top_key[0] == question["paper_id"]),
        "section_correct": score(
            bool(gold),
            top_key is not None
            and LEVELS["section"](top_key) in {LEVELS["section"](k) for k in gold},
        ),
        "paragraph_correct": score(bool(gold_paragraphs), top_key in gold_paragraphs),
        "figure_caption_correct": score(bool(gold_floats), top_key in gold_floats),
        "figure_caption_correct_incl_references": score(
            bool(gold_floats),
            top_key in gold_floats
            or bool(referenced & {(k[0], k[1], k[4]) for k in gold_floats}),
        ),
    }


def top1_summary(
    questions: dict[str, dict[str, Any]], predictions: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    rows = [top1_scores(q, predictions.get(qid)) for qid, q in questions.items()]
    summary = {}
    for field in TOP1_FIELDS:
        values = [r[field] for r in rows if r[field] != ""]
        summary[field] = {
            "correct": sum(values),
            "scored_questions": len(values),
            "accuracy": sum(values) / len(values) if values else None,
        }
    return summary


def write_question_details(
    path: Path,
    questions: dict[str, dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    max_k: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "question_id",
        "paper_id",
        "question",
        "answer_annotations",
        "gold_location_count",
        "missing_prediction",
        *TOP1_FIELDS,
        "tfidf_hit_at_k",
        "qwen_paper_hit_at_k",
        "qwen_section_hit_at_k",
        "qwen_hit_at_k",
        "first_qwen_relevant_rank",
        "qwen_matched_locations",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for question_id, question in questions.items():
            relevant = question["locations"]["combined"]
            prediction = predictions.get(question_id)
            qwen_ranked = ranked_location_keys(prediction, "retrieved_passages")
            tfidf_ranked = ranked_location_keys(prediction, "candidate_passages")
            qwen_top = qwen_ranked[:max_k]
            tfidf_top = tfidf_ranked[:max_k]
            matched = set(qwen_top) & set(relevant)
            ranks = [
                index
                for index, key in enumerate(qwen_top, start=1)
                if key in relevant
            ]
            writer.writerow(
                {
                    "question_id": question_id,
                    "paper_id": question["paper_id"],
                    "question": question["question"],
                    "answer_annotations": question["annotations"],
                    "gold_location_count": len(relevant),
                    "missing_prediction": prediction is None
                    or not isinstance(prediction.get("retrieved_passages"), list),
                    **top1_scores(question, prediction),
                    "tfidf_hit_at_k": bool(set(tfidf_top) & set(relevant)),
                    "qwen_paper_hit_at_k": bool(
                        {key[:1] for key in qwen_top} & {key[:1] for key in relevant}
                    ),
                    "qwen_section_hit_at_k": bool(
                        {key[:3] for key in qwen_top} & {key[:3] for key in relevant}
                    ),
                    "qwen_hit_at_k": bool(matched),
                    "first_qwen_relevant_rank": ranks[0] if ranks else "",
                    "qwen_matched_locations": json.dumps(
                        [
                            serialize_location(key, relevant[key])
                            for key in qwen_top
                            if key in matched
                        ],
                        ensure_ascii=False,
                    ),
                }
            )


def parse_ks(value: str) -> list[int]:
    try:
        ks = sorted({int(item.strip()) for item in value.split(",")})
    except ValueError as error:
        raise argparse.ArgumentTypeError("K values must be comma-separated integers.") from error
    if not ks or ks[0] < 1:
        raise argparse.ArgumentTypeError("K values must be positive.")
    return ks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer-sheet", type=Path, default=DEFAULT_ANSWER_SHEET)
    parser.add_argument(
        "--predictions", type=Path, nargs="+", default=DEFAULT_PREDICTIONS,
        help="One or more prediction JSONL files (e.g. one per GPU shard).",
    )
    parser.add_argument("--metrics-output", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--details-output", type=Path, default=DEFAULT_DETAILS)
    parser.add_argument("--ks", type=parse_ks, default=parse_ks("1,3,5,8"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    questions, total_answer_sheet_questions, excluded = load_available_references(
        args.answer_sheet
    )
    predictions = load_predictions(args.predictions)

    max_k = max(args.ks)
    systems = {}
    system_fields = [("qwen_reranked", "retrieved_passages")]
    # Older search-then-answer prediction files also carry a TF-IDF baseline.
    if any(isinstance(p.get("candidate_passages"), list) for p in predictions.values()):
        system_fields.insert(0, ("tfidf_candidates", "candidate_passages"))
    for system_name, prediction_field in system_fields:
        systems[system_name] = {}
        for category in (
            "answer_text",
            "evidence",
            "highlighted_evidence",
            "figure_table",
            "combined",
        ):
            systems[system_name][category] = {
                level: metric_summary(
                    questions, predictions, category, prediction_field, args.ks, level
                )
                for level in LEVELS
            }
            systems[system_name][category]["section_given_paper"] = section_given_paper(
                questions, predictions, category, prediction_field, args.ks
            )

    missing_predictions = sum(
        question_id not in predictions
        or not isinstance(
            predictions[question_id].get("retrieved_passages"), list
        )
        for question_id in questions
    )
    result = {
        "answer_sheet_questions": total_answer_sheet_questions,
        "questions_with_locatable_answer_or_evidence": len(questions),
        "questions_excluded": total_answer_sheet_questions - len(questions),
        "questions_excluded_breakdown": excluded,
        "prediction_records": len(predictions),
        "missing_retrieval_predictions": missing_predictions,
        "prediction_files": [str(p) for p in args.predictions],
        "duplicate_predictions_dropped": DUPLICATES_DROPPED,
        "answer_generator_model_ids": sorted(
            {
                prediction.get("model_id")
                for prediction in predictions.values()
                if prediction.get("model_id")
            }
        ),
        "reranker_model_ids": sorted(
            {
                prediction.get("reranker_model_id")
                for prediction in predictions.values()
                if prediction.get("reranker_model_id")
            }
        ),
        # 0/1 per question for the top-1 prediction; per-question values are
        # in the details CSV. Gold = evidence locations.
        "top1_prediction": top1_summary(questions, predictions),
        "k_values": args.ks,
        "systems": systems,
        "notes": [
            "Only answerable questions with at least one located answer, evidence, or highlighted-evidence reference are scored.",
            "A hit requires the retrieved passage to match a gold source location (paper and section/paragraph or figure/table index).",
            "qwen_reranked scores the model's own ranked locations (retrieved_passages). tfidf_candidates appears only for old prediction files that contain candidate_passages.",
            "Levels: paper = gold paper id; section = paper + source type + section index (title, abstract, and the figure/table block are one section each); passage = exact paragraph or figure/table item. Top-k is taken over distinct units at each level.",
            "section_given_paper reports section hit@k only over questions whose gold paper appears in the top-k passages.",
            "figure_table uses only figure/table evidence locations. Gold locations are pooled across annotators; a hit means any annotator's location was retrieved, and recall is over the pooled set.",
            "Missing predictions are scored as misses and remain in every denominator.",
        ],
    }
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_question_details(args.details_output, questions, predictions, max_k)
    print(json.dumps(result, indent=2))
    print(f"Metrics: {args.metrics_output}")
    print(f"Per-question results: {args.details_output}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# How to run
#
#   conda activate QA_Corpus
#   cd ~/QA_Corpus
#
#   # 1) ground-truth answer sheet (once):
#   python answer_sheet_scraper.py --output outputs/qasper-train-answer-reference.csv
#   # 2) Qwen predictions (see the end of evaluate_qasper_qwen.py / Qwen.sh)
#   # 3) score retrieval only (no answer scoring):
#   python evaluate_qasper_retrieval.py \
#       --answer-sheet outputs/qasper-train-answer-reference.csv \
#       --predictions outputs/qwen3-vl-reranker-train-predictions.shard0.jsonl \
#                     outputs/qwen3-vl-reranker-train-predictions.shard1.jsonl \
#       --ks 1,3,5,10
#
# Outputs (default ./outputs):
#   qwen-retrieval-accuracy.json               summary metrics
#   qwen-retrieval-accuracy-per-question.csv   one row per scored question
#
# Headline numbers: systems.qwen_reranked.evidence.{paper,section,passage}
#   .hit_rate@k, plus .section_given_paper. Questions with no prediction count
#   as misses (missing_retrieval_predictions), so partial runs score low.
# ---------------------------------------------------------------------------
