#!/usr/bin/env python3
"""Map QASPER answers to their exact locations in the source papers.

For every answer annotation it combines all ground-truth signals:
  answer_type / ground_truth_answer  -> what to look for
  evidence                           -> whole paragraphs, captions, headings
  highlighted_evidence               -> sentences / spans (may join several
                                        pieces with newlines)
  answer text                        -> extractive spans (exact), free-form
                                        answers (closest evidence sentence)
and merges them into one gold location list (paper -> section -> paragraph ->
figure/caption), plus the figures/tables those paragraphs cite.
"""

from __future__ import annotations

import argparse
import os
import csv
import json
import re
from pathlib import Path
from typing import Any

from qasper_refs import build_float_map, extract_references


# Dataset folder; override with the QASPER_DIR environment variable.
QASPER_DIR = Path(os.environ.get("QASPER_DIR", "/data/priyank/synthetic/Qasper"))
DEFAULT_DATASET = QASPER_DIR / "qasper-train-v0.3.json"
DEFAULT_OUTPUT = (
    Path(__file__).resolve().parent / "outputs" / "qasper-train-answer-reference.csv"
)
FLOAT_PREFIX = re.compile(r"^FLOAT SELECTED\s*:?\s*", re.IGNORECASE)
MAX_LOCATIONS_PER_REFERENCE = 20
# Free-form answers paraphrase the paper; accept the closest sentence only if
# its token F1 with the answer reaches this (inside evidence) / the stricter
# value (anywhere in the paper, when the annotation has no evidence).
FUZZY_MIN_F1_IN_EVIDENCE = 0.4
FUZZY_MIN_F1_ANYWHERE = 0.6
STOPWORDS = set(
    "a an the of and or in on to for with by is are was were be been it its this "
    "that these those as at from we our they their which".split()
)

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
    "ground_truth_spans",
    "answer_text_locations",
    "evidence_references",
    "highlighted_evidence_references",
    "gold_locations",
    "gold_sections",
    "gold_paragraphs",
    "gold_figures_tables",
    "referenced_figures_tables",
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


def _alnum_index(text: str) -> tuple[str, list[int]]:
    """Lower-cased letters/digits only, with a map back to original offsets."""
    chars, offsets = [], []
    for i, ch in enumerate(text):
        if ch.isalnum():
            chars.append(ch.lower())
            offsets.append(i)
    return "".join(chars), offsets


def location_of(segment: dict[str, Any], start: int, end: int, match_type: str) -> dict[str, Any]:
    location = {
        key: segment[key]
        for key in ("source_type", "section", "section_index", "paragraph_index", "item_index", "file")
    }
    location.update(
        start_char=start,
        end_char=end,
        match_type=match_type,
        locator=make_locator(segment, start, end),
    )
    return location


def find_matches(
    value: str,
    segments: list[dict[str, Any]],
    prefer_whole: bool = False,
    include_headings: bool = False,
) -> list[dict[str, Any]]:
    """All locations of `value`, trying in order: whole-segment match
    (evidence), exact, whitespace-normalized, case-insensitive, and finally
    punctuation/spacing-insensitive (letters and digits only)."""
    if not value or not value.strip():
        return []
    search_value = value.strip()
    segment_pool = [
        s for s in segments if include_headings or s["source_type"] != "section_heading"
    ]
    float_match = FLOAT_PREFIX.match(search_value)
    if float_match:
        search_value = search_value[float_match.end() :].strip()
        segment_pool = [s for s in segments if s["source_type"] == "figure/table"]
    if not search_value:
        return []

    if prefer_whole:
        # Evidence is a whole paragraph, caption or section heading. When a
        # segment matches it entirely, report only those segments instead of
        # every incidental substring hit elsewhere in the paper.
        normalized_value = " ".join(search_value.split())
        whole_pool = segments if not float_match else segment_pool
        whole = [
            location_of(s, 0, len(s["text"]), "whole")
            for s in whole_pool
            if " ".join(s["text"].split()) == normalized_value
        ]
        if whole:
            return whole

    whitespace_pattern = re.compile(r"\s+".join(re.escape(part) for part in search_value.split()))
    insensitive_pattern = re.compile(whitespace_pattern.pattern, re.IGNORECASE)
    for match_type in ("exact", "whitespace-normalized", "case-insensitive"):
        locations = []
        for segment in segment_pool:
            text = segment["text"]
            if match_type == "exact":
                start = text.find(search_value)
                while start >= 0:
                    locations.append(location_of(segment, start, start + len(search_value), match_type))
                    start = text.find(search_value, start + max(1, len(search_value)))
            else:
                pattern = whitespace_pattern if match_type == "whitespace-normalized" else insensitive_pattern
                for m in pattern.finditer(text):
                    locations.append(location_of(segment, m.start(), m.end(), match_type))
        if locations:
            return locations

    needle, _ = _alnum_index(search_value)
    if len(needle) < 8:  # too short to match safely without punctuation
        return []
    locations = []
    for segment in segment_pool:
        hay, offsets = _alnum_index(segment["text"])
        start = hay.find(needle)
        while start >= 0:
            locations.append(
                location_of(segment, offsets[start], offsets[start + len(needle) - 1] + 1,
                            "punctuation-insensitive")
            )
            start = hay.find(needle, start + 1)
    return locations


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def _token_f1(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    common = sum(min(a.count(t), b.count(t)) for t in set(a) & set(b))
    if not common:
        return 0.0
    precision, recall = common / len(a), common / len(b)
    return 2 * precision * recall / (precision + recall)


def closest_sentence(
    value: str, segments: list[dict[str, Any]], anchor_keys: set[tuple]
) -> list[dict[str, Any]]:
    """For a paraphrased (free-form) answer: the sentence with the highest
    token F1, searched inside the evidence when there is any."""
    answer = _tokens(value)
    if not answer:
        return []
    pool = [s for s in segments if segment_key(s) in anchor_keys] if anchor_keys else []
    threshold = FUZZY_MIN_F1_IN_EVIDENCE if pool else FUZZY_MIN_F1_ANYWHERE
    pool = pool or [s for s in segments if s["source_type"] in ("paragraph", "figure/table", "abstract")]
    best = None
    for segment in pool:
        for m in re.finditer(r"[^.!?\n]+[.!?]?", segment["text"]):
            f1 = _token_f1(answer, _tokens(m.group()))
            if best is None or f1 > best[0]:
                best = (f1, segment, m.start(), m.end())
    if best is None or best[0] < threshold:
        return []
    f1, segment, start, end = best
    location = location_of(segment, start, end, "closest-sentence")
    location["similarity"] = round(f1, 3)
    return [location]


def segment_key(item: dict[str, Any]) -> tuple:
    return (item["source_type"], item["section_index"], item["paragraph_index"], item["item_index"])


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


def make_record(value: str, locations: list[dict[str, Any]], anchor_keys: set[tuple],
                status: str = "") -> dict[str, Any]:
    for location in locations:
        location["in_evidence"] = segment_key(location) in anchor_keys
    # Locations inside the annotator's evidence first, then document order.
    locations = sorted(locations, key=lambda l: not l["in_evidence"])
    return {
        "reference": value,
        "status": status or ("found" if locations else "not found"),
        "total_locations": len(locations),
        "locations_truncated": len(locations) > MAX_LOCATIONS_PER_REFERENCE,
        "locations": locations[:MAX_LOCATIONS_PER_REFERENCE],
    }


def evidence_records(values: list[str], segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [make_record(v, find_matches(v, segments, prefer_whole=True), set()) for v in values]


def match_pieces(value: str, segments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Text joining a heading and sentences, or several paragraphs, with
    newlines is located piece by piece. Returns (locations, status)."""
    pieces = [p for p in value.split("\n") if p.strip()]
    if len(pieces) < 2:
        return [], ""
    locations, found = [], 0
    for piece in pieces:
        piece_locations = find_matches(piece, segments, prefer_whole=True, include_headings=True)
        found += bool(piece_locations)
        locations.extend(piece_locations)
    if not found:
        return [], ""
    return locations, "found" if found == len(pieces) else "partially found"


def highlighted_records(
    values: list[str], segments: list[dict[str, Any]], anchor_keys: set[tuple]
) -> list[dict[str, Any]]:
    records = []
    for value in values:
        locations = find_matches(value, segments, include_headings=True)
        status = ""
        if not locations:
            locations, status = match_pieces(value, segments)
        records.append(make_record(value, locations, anchor_keys, status))
    return records


def answer_records(
    answer_type: str, values: list[str], segments: list[dict[str, Any]], anchor_keys: set[tuple]
) -> list[dict[str, Any]]:
    records = []
    for value in values:
        locations = find_matches(value, segments, include_headings=True)
        status = ""
        if not locations:
            locations, status = match_pieces(value, segments)
        if anchor_keys and any(segment_key(l) in anchor_keys for l in locations):
            # The answer occurs inside the evidence: drop incidental hits elsewhere.
            locations = [l for l in locations if segment_key(l) in anchor_keys]
        if not locations and answer_type == "free_form":
            locations = closest_sentence(value, segments, anchor_keys)
        records.append(make_record(value, locations, anchor_keys, status if locations else ""))
    return records


def gold_summary(
    paper_id: str,
    sources: dict[str, list[dict[str, Any]]],
    segments: list[dict[str, Any]],
    float_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Merge evidence, highlighted evidence and answer-text locations into one
    gold list. Each unit records which signals point to it."""
    by_key: dict[tuple, dict[str, Any]] = {}
    for source, records in sources.items():
        for record in records:
            if record["status"] == "not found":
                continue
            for location in record["locations"]:
                if source == "answer_text" and not location["in_evidence"] and len(record["locations"]) > 1:
                    continue  # ambiguous answer string outside the evidence
                key = segment_key(location)
                entry = by_key.setdefault(key, {
                    "paper_id": paper_id,
                    **{k: location[k] for k in ("source_type", "section", "section_index",
                                                 "paragraph_index", "item_index", "file")},
                    "sources": [],
                })
                if source not in entry["sources"]:
                    entry["sources"].append(source)
    text_of = {segment_key(s): s["text"] for s in segments}
    gold = list(by_key.values())
    sections = list(dict.fromkeys(
        (g["section_index"], g["section"]) for g in gold if g["section_index"] is not None
    ))
    paragraphs = [g for g in gold if g["source_type"] == "paragraph"]
    floats = []
    for g in gold:
        if g["source_type"] == "figure/table":
            floats.append({**g, "caption": text_of.get(segment_key(g), "")})
    referenced = {}
    for g in paragraphs:
        for f in extract_references(text_of.get(segment_key(g), ""), float_map)["figures_tables"]:
            entry = referenced.setdefault(f["marker"], {**f, "cited_in": []})
            entry["cited_in"].append({"section_index": g["section_index"],
                                      "paragraph_index": g["paragraph_index"]})
    return {
        "gold_locations": gold,
        "gold_sections": [{"section_index": i, "section": n} for i, n in sections],
        "gold_paragraphs": [{k: g[k] for k in ("section", "section_index", "paragraph_index", "sources")}
                            for g in paragraphs],
        "gold_figures_tables": floats,
        "referenced_figures_tables": list(referenced.values()),
    }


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


def format_gold(paper_id: str, summary: dict[str, Any]) -> list[str]:
    lines = [f"GOLD paper: {paper_id}"]
    for g in summary["gold_locations"]:
        if g["source_type"] == "paragraph":
            where = f'{g["section"]} > paragraph {g["paragraph_index"]}'
        elif g["source_type"] == "figure/table":
            where = f'figure/table {g["item_index"]} ({g["file"]})'
        elif g["source_type"] == "section_heading":
            where = f'{g["section"]} > section heading'
        else:
            where = g["section"]
        lines.append(f"GOLD {where}  [from: {', '.join(g['sources'])}]")
    for f in summary["referenced_figures_tables"]:
        lines.append(f'GOLD paragraph cites {f["marker"]} -> {f.get("file") or "unresolved"} (inferred)')
    if len(lines) == 1:
        lines.append("GOLD: no location (unanswerable or evidence not given)")
    return lines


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
        "annotations_with_gold": 0,
    }
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for paper_id, paper in papers.items():
            segments = build_segments(paper)
            float_map = build_float_map(paper)
            for question in paper.get("qas", []):
                counts["questions"] += 1
                for annotation_index, annotation in enumerate(
                    question.get("answers", []), start=1
                ):
                    answer_type, ground_truth, searchable_answers = answer_details(
                        annotation
                    )
                    answer = annotation["answer"]
                    ev_records = evidence_records(answer.get("evidence", []), segments)
                    anchor_keys = {
                        segment_key(l) for r in ev_records for l in r["locations"]
                    }
                    hl_records = highlighted_records(
                        answer.get("highlighted_evidence", []), segments, anchor_keys
                    )
                    anchor_keys |= {
                        segment_key(l) for r in hl_records for l in r["locations"]
                    }
                    ans_records = answer_records(
                        answer_type, searchable_answers, segments, anchor_keys
                    )
                    for prefix, records in (
                        ("answer_references", ans_records),
                        ("evidence_references", ev_records),
                        ("highlighted_references", hl_records),
                    ):
                        counts[f"{prefix}_found"] += sum(
                            record["status"] != "not found" for record in records
                        )
                        counts[f"{prefix}_total"] += len(records)
                    summary = gold_summary(
                        paper_id,
                        {"evidence": ev_records, "highlighted_evidence": hl_records,
                         "answer_text": ans_records},
                        segments,
                        float_map,
                    )
                    counts["annotations_with_gold"] += bool(summary["gold_locations"])
                    reference_list = "\n".join(
                        format_gold(paper_id, summary)
                        + [format_reference_list(answer_type, ans_records, ev_records, hl_records)]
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
                            "ground_truth_spans": json_cell(
                                answer["extractive_spans"] if answer_type == "extractive" else []
                            ),
                            "answer_text_locations": json_cell(ans_records),
                            "evidence_references": json_cell(ev_records),
                            "highlighted_evidence_references": json_cell(hl_records),
                            **{k: json_cell(v) for k, v in summary.items()},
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
    print(
        "Annotations with a gold location: "
        f"{counts['annotations_with_gold']:,}/{counts['annotation_rows']:,}"
    )
    print(f"Answer sheet: {args.output}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# How to run
#
#   conda activate QA_Corpus
#   cd ~/QA_Corpus
#   python answer_sheet_scraper.py \
#       --dataset /data/priyank/synthetic/Qasper/qasper-train-v0.3.json \
#       --output outputs/qasper-train-answer-reference.csv
#
# One CSV row per answer annotation (read with encoding="utf-8-sig"):
#   answer_type, ground_truth_answer, ground_truth_spans
#   answer_text_locations / evidence_references / highlighted_evidence_references
#   gold_locations   merged gold units, each with the signals that support it
#   gold_sections / gold_paragraphs / gold_figures_tables / referenced_figures_tables
#   reference_list   readable summary (GOLD ... lines first)
# Needs qasper_refs.py next to it. /data/priyank/synthetic/Qasper is
# read-only, so the output goes under ./outputs.
# ---------------------------------------------------------------------------
