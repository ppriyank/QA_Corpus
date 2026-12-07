#!/usr/bin/env python3
"""Score Qwen's retrieved passages against QASPER answer-location references."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Optional, Tuple


DATASET_DIR = Path("/data/priyank/synthetic/Qasper")
DEFAULT_ANSWER_SHEET = DATASET_DIR / "qasper-train-answer-reference.csv"
DEFAULT_PREDICTIONS = DATASET_DIR / "qwen3-vl-reranker-train-predictions.jsonl"
DEFAULT_METRICS = DATASET_DIR / "qwen-retrieval-accuracy.json"
DEFAULT_DETAILS = DATASET_DIR / "qwen-retrieval-accuracy-per-question.csv"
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
    "section": lambda key: key[:3],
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
                    if record.get("status") != "found":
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


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    predictions: dict[str, dict[str, Any]] = {}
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
            if not isinstance(prediction.get("candidate_passages"), list):
                raise ValueError(
                    f"{path}:{line_number} has no candidate_passages metadata. "
                    "Regenerate predictions with the updated Qwen evaluation script."
                )
            if question_id in predictions:
                raise ValueError(
                    f"{path}:{line_number} repeats question {question_id}."
                )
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
    parser.add_argument("--predictions", type=Path, default=DEFAULT_PREDICTIONS)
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
    for system_name, prediction_field in (
        ("tfidf_candidates", "candidate_passages"),
        ("qwen_reranked", "retrieved_passages"),
    ):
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
        "k_values": args.ks,
        "systems": systems,
        "notes": [
            "Only answerable questions with at least one located answer, evidence, or highlighted-evidence reference are scored.",
            "A hit requires the retrieved passage to match a gold source location (paper and section/paragraph or figure/table index).",
            "TF-IDF candidate metrics are the pre-reranking baseline; Qwen metrics use the reranked passages.",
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
