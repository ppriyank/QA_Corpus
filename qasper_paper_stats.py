#!/usr/bin/env python3
"""Report paper and annotation statistics from a QASPER JSON split."""

from __future__ import annotations

import argparse
import os
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional


# Dataset folder; override with the QASPER_DIR environment variable.
QASPER_DIR = Path(os.environ.get("QASPER_DIR", "/data/priyank/synthetic/Qasper"))
DEFAULT_DATASET = QASPER_DIR / "qasper-train-v0.3.json"
# The dataset directory is read-only; reports go next to this script by default.
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "paper-stats.json"
FIGURE_PATTERN = re.compile(r"^\s*(?:figure|fig\.?)\s*\d*", re.IGNORECASE)
TABLE_PATTERN = re.compile(r"^\s*table\s*\d*", re.IGNORECASE)


def text_stats(text: str) -> dict[str, int]:
    return {
        "characters": len(text),
        "words": len(text.split()),
        "whitespace_characters": sum(character.isspace() for character in text),
    }


def answer_type(answer: dict[str, Any]) -> str:
    if answer.get("unanswerable"):
        return "unanswerable"
    if answer.get("extractive_spans"):
        return "extractive"
    if answer.get("free_form_answer"):
        return "free_form"
    if answer.get("yes_no") is True:
        return "yes"
    if answer.get("yes_no") is False:
        return "no"
    return "unspecified"


def asset_stats(
    asset: dict[str, Any], assets_dir: Optional[Path], pillow_available: bool
) -> dict[str, Any]:
    filename = asset.get("file", "")
    caption = asset.get("caption", "")
    if FIGURE_PATTERN.match(caption):
        kind = "figure"
    elif TABLE_PATTERN.match(caption):
        kind = "table"
    else:
        kind = "unclassified"

    result: dict[str, Any] = {
        "kind": kind,
        "file": filename,
        "caption": caption,
        "caption_stats": text_stats(caption),
        "file_size_bytes": None,
        "image_width_pixels": None,
        "image_height_pixels": None,
        "asset_status": "not_checked",
    }
    if assets_dir is None:
        return result

    candidates = [assets_dir / filename, assets_dir / Path(filename).name]
    asset_path = next((path for path in candidates if path.is_file()), None)
    if asset_path is None:
        result["asset_status"] = "file_not_found"
        return result

    result["file_size_bytes"] = asset_path.stat().st_size
    if not pillow_available:
        result["asset_status"] = "dimensions_unavailable_pillow_not_installed"
        return result

    from PIL import Image

    with Image.open(asset_path) as image:
        result["image_width_pixels"], result["image_height_pixels"] = image.size
    result["asset_status"] = "measured"
    return result


def paper_stats(
    paper_id: str,
    paper: dict[str, Any],
    assets_dir: Optional[Path],
    pillow_available: bool,
) -> dict[str, Any]:
    sections = paper.get("full_text", [])
    body_parts: list[str] = []
    section_stats: list[dict[str, Any]] = []
    paragraph_count = 0
    nonempty_paragraph_count = 0
    for section in sections:
        name = section.get("section_name") or ""
        paragraphs = section.get("paragraphs", [])
        paragraph_count += len(paragraphs)
        nonempty_paragraph_count += sum(bool(paragraph.strip()) for paragraph in paragraphs)
        section_text = "\n".join(part for part in [name, *paragraphs] if part)
        body_parts.append(section_text)
        section_stats.append(
            {
                "section_name": section.get("section_name"),
                "paragraph_count": len(paragraphs),
                "nonempty_paragraph_count": sum(
                    bool(paragraph.strip()) for paragraph in paragraphs
                ),
                "text_stats": text_stats(section_text),
            }
        )

    title = paper.get("title", "")
    abstract = paper.get("abstract", "")
    body = "\n".join(body_parts)
    assets = [
        asset_stats(asset, assets_dir, pillow_available)
        for asset in paper.get("figures_and_tables", [])
    ]
    captions = "\n".join(asset["caption"] for asset in assets if asset["caption"])
    complete_text = "\n".join(part for part in (title, abstract, body, captions) if part)

    answer_types: Counter[str] = Counter()
    evidence_count = 0
    highlighted_evidence_count = 0
    annotation_count = 0
    for question in paper.get("qas", []):
        for annotation in question.get("answers", []):
            annotation_count += 1
            answer = annotation.get("answer", {})
            answer_types[answer_type(answer)] += 1
            evidence_count += len(answer.get("evidence", []))
            highlighted_evidence_count += len(answer.get("highlighted_evidence", []))

    questions = paper.get("qas", [])
    figure_counts = Counter(asset["kind"] for asset in assets)
    return {
        "paper_id": paper_id,
        "title": title,
        "text_stats": {
            "title": text_stats(title),
            "abstract": text_stats(abstract),
            "body_including_section_headings": text_stats(body),
            "figure_table_captions": text_stats(captions),
            "all_available_text": text_stats(complete_text),
        },
        "structure": {
            "sections": len(sections),
            "paragraphs": paragraph_count,
            "nonempty_paragraphs": nonempty_paragraph_count,
            "questions": len(questions),
            "answer_annotations": annotation_count,
            "evidence_strings": evidence_count,
            "highlighted_evidence_strings": highlighted_evidence_count,
        },
        "figures_and_tables": {
            "total": len(assets),
            "figures": figure_counts["figure"],
            "tables": figure_counts["table"],
            "unclassified": figure_counts["unclassified"],
            "assets_checked": sum(asset["asset_status"] != "not_checked" for asset in assets),
            "assets_found": sum(
                asset["asset_status"] in {"measured", "dimensions_unavailable_pillow_not_installed"}
                for asset in assets
            ),
            "items": assets,
        },
        "ground_truth_answer_annotation_types": dict(sorted(answer_types.items())),
        "section_stats": section_stats,
        "availability": {
            "page_count": {
                "value": None,
                "reason": "The QASPER JSON contains extracted text, not page layout or PDF files.",
            },
            "bibliography_reference_count": {
                "value": None,
                "reason": "The QASPER paper record has no bibliography/reference-list field.",
            },
            "reviewer_opinions": {
                "value": None,
                "reason": (
                    "QASPER contains QA answer annotations from dataset workers, "
                    "not peer-review reports or reviewer opinions."
                ),
            },
            "ground_truth_qa_annotations": "available",
        },
    }


def aggregate_stats(papers: list[dict[str, Any]]) -> dict[str, Any]:
    totals = Counter()
    answer_types: Counter[str] = Counter()
    for paper in papers:
        for key in (
            "sections",
            "paragraphs",
            "nonempty_paragraphs",
            "questions",
            "answer_annotations",
            "evidence_strings",
            "highlighted_evidence_strings",
        ):
            totals[key] += paper["structure"][key]
        for key, value in paper["text_stats"]["all_available_text"].items():
            totals[f"text_{key}"] += value
        totals["figure_table_items"] += paper["figures_and_tables"]["total"]
        answer_types.update(paper["ground_truth_answer_annotation_types"])

    paper_count = len(papers)
    return {
        "paper_count": paper_count,
        "totals": dict(totals),
        "averages_per_paper": {
            key: round(value / paper_count, 2) if paper_count else 0
            for key, value in totals.items()
        },
        "ground_truth_answer_annotation_types": dict(sorted(answer_types.items())),
    }


def load_report(
    dataset_path: Path, paper_id: Optional[str], assets_dir: Optional[Path]
) -> dict[str, Any]:
    with dataset_path.open(encoding="utf-8") as file:
        dataset = json.load(file)
    if not isinstance(dataset, dict):
        raise ValueError(f"Expected a paper-id keyed JSON object in {dataset_path}.")
    if paper_id is not None:
        if paper_id not in dataset:
            raise ValueError(f"Paper ID {paper_id!r} was not found in {dataset_path}.")
        selected = [(paper_id, dataset[paper_id])]
    else:
        selected = list(dataset.items())

    try:
        import PIL  # noqa: F401
    except ImportError:
        pillow_available = False
    else:
        pillow_available = True

    papers = [
        paper_stats(identifier, record, assets_dir, pillow_available)
        for identifier, record in selected
    ]
    return {
        "dataset": str(dataset_path),
        "assets_directory": str(assets_dir) if assets_dir else None,
        "summary": aggregate_stats(papers),
        "papers": papers,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--paper-id", help="Report one paper instead of the full split.")
    parser.add_argument(
        "--assets-dir",
        type=Path,
        help="Optional directory containing the extracted figure/table image files.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help=f"JSON report path (default: {DEFAULT_OUTPUT}); use '-' for stdout.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = load_report(args.dataset, args.paper_id, args.assets_dir)
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output == "-":
        sys.stdout.write(rendered)
        return
    output = Path(args.output).resolve()
    dataset_dir = args.dataset.resolve().parent
    if output == dataset_dir or dataset_dir in output.parents:
        sys.exit(f"Refusing to write into the read-only dataset directory {dataset_dir}.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")
    print(f"Paper statistics written to {output}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------
# How to run
#   conda activate QA_Corpus
#   cd ~/QA_Corpus
#   python qasper_paper_stats.py --help
#   python qasper_paper_stats.py --dataset /data/priyank/synthetic/Qasper/qasper-train-v0.3.json --output paper-stats.json
#   python qasper_paper_stats.py --paper-id 1909.00694 --output -     (one paper, print to stdout)
#   (--dataset also accepts qasper-dev-v0.3.json / qasper-test-v0.3.json;
#    --assets-dir DIR adds image file sizes/dimensions if figure images are extracted)
# Output: JSON report with a split-level "summary" (paper_count, totals,
#   averages_per_paper, answer-type counts) and per-paper "papers" entries
#   (text/structure stats, figure/table items, section_stats). Default path is
#   ~/QA_Corpus/paper-stats.json; writing inside the read-only dataset
#   directory /data/priyank/synthetic/Qasper is refused.
# Notes: words = whitespace-split tokens; characters = Unicode code points.
#   Nested headings ("Parent ::: Child") are counted as written, so ":::"
#   separators and repeated parent names add to body word counts.
# ---------------------------------------------------------------
