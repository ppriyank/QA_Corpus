#!/usr/bin/env python3
"""Map QASPER train answers and evidence to locations in their source papers."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any


DEFAULT_DATASET = Path("/data/priyank/synthetic/Qasper/qasper-train-v0.3.json")
DEFAULT_OUTPUT = Path(
    "/data/priyank/synthetic/Qasper/qasper-train-answer-reference.csv"
)
FLOAT_PREFIX = re.compile(r"^FLOAT SELECTED\s*:?\s*", re.IGNORECASE)
MAX_LOCATIONS_PER_REFERENCE = 20

CSV_COLUMNS = [
    "paper_id",
    "paper_title",
    "question_index",
    "question_id",
    "question",
    "annotation_index",
    "annotation_id",
    "worker_id",
    "answer_type",
    "ground_truth_answer",
    "answer_text_locations",
    "evidence_references",
    "highlighted_evidence_references",
    "reference_list",
]


def build_segments(paper: dict[str, Any]) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    for source_type in ("title", "abstract"):
        text = paper.get(source_type, "")
        if text:
            segments.append(
                {
                    "source_type": source_type,
                    "section": source_type.title(),
                    "section_index": None,
                    "paragraph_index": None,
                    "item_index": None,
                    "file": "",
                    "text": text,
                }
            )

    for section_index, section in enumerate(paper.get("full_text", []), start=1):
        section_name = section.get("section_name") or "Unlabeled section"
        if section.get("section_name"):
            # Some QASPER evidence entries are section headings, not paragraphs.
            segments.append(
                {
                    "source_type": "section_heading",
                    "section": section_name,
                    "section_index": section_index,
                    "paragraph_index": None,
                    "item_index": None,
                    "file": "",
                    "text": section_name,
                }
            )
        for paragraph_index, paragraph in enumerate(
            section.get("paragraphs", []), start=1
        ):
            if paragraph:
                segments.append(
                    {
                        "source_type": "paragraph",
                        "section": section_name,
                        "section_index": section_index,
                        "paragraph_index": paragraph_index,
                        "item_index": None,
                        "file": "",
                        "text": paragraph,
                    }
                )

    for item_index, item in enumerate(paper.get("figures_and_tables", []), start=1):
        caption = item.get("caption", "")
        if caption:
            segments.append(
                {
                    "source_type": "figure/table",
                    "section": "Figure/table",
                    "section_index": None,
                    "paragraph_index": None,
                    "item_index": item_index,
                    "file": item.get("file", ""),
                    "text": caption,
                }
            )
    return segments


def make_locator(segment: dict[str, Any], start: int, end: int) -> str:
    if segment["source_type"] == "paragraph":
        location = f'{segment["section"]} > paragraph {segment["paragraph_index"]}'
    elif segment["source_type"] == "section_heading":
        location = f'{segment["section"]} > section heading'
    elif segment["source_type"] == "figure/table":
        location = f'figure/table {segment["item_index"]}'
        if segment["file"]:
            location += f' ({segment["file"]})'
    else:
        location = segment["section"]

    if start == 0 and end == len(segment["text"]):
        return f"{location} (whole text)"
    return f"{location} (characters {start}-{end}, end exclusive)"


def find_matches(
    value: str, segments: list[dict[str, Any]], prefer_whole: bool = False
) -> tuple[list[dict[str, Any]], int]:
    if not value or not value.strip():
        return [], 0

    search_value = value.strip()
    segment_pool = [
        segment for segment in segments if segment["source_type"] != "section_heading"
    ]
    float_match = FLOAT_PREFIX.match(search_value)
    if float_match:
        search_value = search_value[float_match.end() :].strip()
        segment_pool = [
            segment
            for segment in segments
            if segment["source_type"] == "figure/table"
        ]
    if not search_value:
        return [], 0

    whitespace_pattern = re.compile(
        r"\s+".join(re.escape(part) for part in search_value.split())
    )
    whole_segments: list[dict[str, Any]] = []
    if prefer_whole:
        # Evidence is a whole paragraph, caption or section heading. When a
        # segment matches it entirely, report only those segments instead of
        # every incidental substring hit elsewhere in the paper.
        normalized_value = " ".join(search_value.split())
        whole_pool = segments if not float_match else segment_pool
        whole_segments = [
            segment
            for segment in whole_pool
            if " ".join(segment["text"].split()) == normalized_value
        ]
    locations: list[dict[str, Any]] = []
    total_matches = 0
    for segment in whole_segments or segment_pool:
        text = segment["text"]
        matches: list[tuple[int, int, str]] = []
        exact_start = text.find(search_value)
        if exact_start >= 0:
            start = exact_start
            while start >= 0:
                matches.append((start, start + len(search_value), "exact"))
                start = text.find(search_value, start + max(1, len(search_value)))
        else:
            for match in whitespace_pattern.finditer(text):
                matches.append((match.start(), match.end(), "whitespace-normalized"))
            if not matches:
                insensitive_pattern = re.compile(
                    whitespace_pattern.pattern, re.IGNORECASE
                )
                for match in insensitive_pattern.finditer(text):
                    matches.append((match.start(), match.end(), "case-insensitive"))

        for start, end, match_type in matches:
            total_matches += 1
            if len(locations) >= MAX_LOCATIONS_PER_REFERENCE:
                continue
            location = {
                key: segment[key]
                for key in (
                    "source_type",
                    "section",
                    "section_index",
                    "paragraph_index",
                    "item_index",
                    "file",
                )
            }
            location.update(
                {
                    "start_char": start,
                    "end_char": end,
                    "match_type": match_type,
                    "locator": make_locator(segment, start, end),
                }
            )
            locations.append(location)
    return locations, total_matches


def answer_details(annotation: dict[str, Any]) -> tuple[str, str, list[str]]:
    answer = annotation["answer"]
    if answer["unanswerable"]:
        return "unanswerable", "", []
    if answer["extractive_spans"]:
        spans = answer["extractive_spans"]
        return "extractive", ", ".join(spans), spans
    if answer["free_form_answer"]:
        free_form = answer["free_form_answer"]
        return "free_form", free_form, [free_form]
    if answer["yes_no"] is True:
        return "yes", "Yes", []
    if answer["yes_no"] is False:
        return "no", "No", []
    return "unspecified", "", []


def reference_records(
    values: list[str], segments: list[dict[str, Any]], prefer_whole: bool = False
) -> list[dict[str, Any]]:
    records = []
    for value in values:
        locations, total_matches = find_matches(value, segments, prefer_whole)
        records.append(
            {
                "reference": value,
                "status": "found" if locations else "not found",
                "total_locations": total_matches,
                "locations_truncated": total_matches > len(locations),
                "locations": locations,
            }
        )
    return records


def format_reference_list(
    answer_type: str,
    answer_records: list[dict[str, Any]],
    evidence_records: list[dict[str, Any]],
    highlighted_records: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    if answer_type in {"yes", "no", "unanswerable"}:
        lines.append(
            f"{answer_type} answer: use the evidence references below for its source."
        )
    for label, records in (
        ("Answer text", answer_records),
        ("Evidence", evidence_records),
        ("Highlighted evidence", highlighted_records),
    ):
        for index, record in enumerate(records, start=1):
            locations = record["locations"]
            if locations:
                rendered = "; ".join(location["locator"] for location in locations)
                if record["locations_truncated"]:
                    rendered += (
                        f"; showing first {len(locations)} of "
                        f'{record["total_locations"]} matches'
                    )
                lines.append(f"{label} {index}: {rendered}")
            else:
                lines.append(f"{label} {index}: not found in the source paper")
    return "\n".join(lines)


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def scrape(dataset_path: Path, output_path: Path) -> dict[str, int]:
    with dataset_path.open(encoding="utf-8") as file:
        papers = json.load(file)
    if not isinstance(papers, dict):
        raise ValueError(f"Expected a paper-id keyed JSON object in {dataset_path}.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {
        "questions": 0,
        "annotation_rows": 0,
        "answer_references_found": 0,
        "answer_references_total": 0,
        "evidence_references_found": 0,
        "evidence_references_total": 0,
        "highlighted_references_found": 0,
        "highlighted_references_total": 0,
    }
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for paper_id, paper in papers.items():
            segments = build_segments(paper)
            for question in paper.get("qas", []):
                counts["questions"] += 1
                for annotation_index, annotation in enumerate(
                    question.get("answers", []), start=1
                ):
                    answer_type, ground_truth, searchable_answers = answer_details(
                        annotation
                    )
                    answer_records = reference_records(searchable_answers, segments)
                    answer = annotation["answer"]
                    evidence_records = reference_records(
                        answer.get("evidence", []), segments, prefer_whole=True
                    )
                    highlighted_records = reference_records(
                        answer.get("highlighted_evidence", []), segments
                    )
                    for prefix, records in (
                        ("answer_references", answer_records),
                        ("evidence_references", evidence_records),
                        ("highlighted_references", highlighted_records),
                    ):
                        counts[f"{prefix}_found"] += sum(
                            record["status"] == "found" for record in records
                        )
                        counts[f"{prefix}_total"] += len(records)
                    reference_list = format_reference_list(
                        answer_type,
                        answer_records,
                        evidence_records,
                        highlighted_records,
                    )
                    writer.writerow(
                        {
                            "paper_id": paper_id,
                            "paper_title": paper.get("title", ""),
                            "question_index": counts["questions"],
                            "question_id": question["question_id"],
                            "question": question["question"],
                            "annotation_index": annotation_index,
                            "annotation_id": annotation.get("annotation_id", ""),
                            "worker_id": annotation.get("worker_id", ""),
                            "answer_type": answer_type,
                            "ground_truth_answer": ground_truth,
                            "answer_text_locations": json_cell(answer_records),
                            "evidence_references": json_cell(evidence_records),
                            "highlighted_evidence_references": json_cell(
                                highlighted_records
                            ),
                            "reference_list": reference_list,
                        }
                    )
                    counts["annotation_rows"] += 1
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    counts = scrape(args.dataset, args.output)
    print(f"Questions processed: {counts['questions']:,}")
    print(f"Answer annotation rows written: {counts['annotation_rows']:,}")
    print(
        "Answer text references found: "
        f"{counts['answer_references_found']:,}/{counts['answer_references_total']:,}"
    )
    print(
        "Evidence references found: "
        f"{counts['evidence_references_found']:,}/{counts['evidence_references_total']:,}"
    )
    print(
        "Highlighted evidence references found: "
        f"{counts['highlighted_references_found']:,}/"
        f"{counts['highlighted_references_total']:,}"
    )
    print(f"Answer sheet: {args.output}")


if __name__ == "__main__":
    main()
