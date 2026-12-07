#!/usr/bin/env python3
"""Split correct vs wrong top-1 Qwen predictions by annotation, paper and
figure features.

One row per answer annotation (from the answer sheet) whose question has a
prediction. Each row gets 0/1 scores for the model's top-1 prediction
against THAT annotation's evidence: paper / section / paragraph /
figure-caption (same definitions as evaluate_qasper_retrieval.py; blank =
not applicable). Features come from qasper_paper_stats.py plus reference
counts, paper position, figure position and per-category section sizes
(introduction, related work, proposed work, results, conclusion,
acknowledgments, appendix). The report compares the correct and wrong groups
for each feature. (The TF-IDF baseline is a separate script: tfidf_baseline.py.)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import evaluate_qasper_retrieval as retrieval
import qasper_paper_stats as paper_stats_module

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
TARGETS = ("paper_correct", "section_correct", "paragraph_correct", "figure_caption_correct")
CATEGORICAL = ("annotation_index", "worker_id", "annotation_id")
NUMERIC = (
    "title_characters", "title_words", "title_whitespace_characters",
    "paper_size_bytes",
    "abstract_characters", "abstract_words",
    "figures", "tables", "figures_and_tables",
    "sections", "paragraphs",
    "body_characters", "body_words",
    "captions_characters", "captions_words",
    "all_text_characters", "all_text_words",
    "paper_reference_count", "section_reference_count",
    "paragraph_reference_count", "figure_reference_count",
    "gold_units",
    "paper_position", "paper_position_fraction",
    "figure_item_index", "figure_position_fraction", "figure_page",
    "figure_file_size_bytes", "figure_width_pixels", "figure_height_pixels",
    *[f"{c}_{u}" for c in ("introduction", "related_work", "proposed_work", "results",
                           "conclusion", "acknowledgments", "appendix", "other_sections")
      for u in ("words", "characters")],
    "has_appendix",
)


# Section categories from the top-level heading (before " ::: "), first
# matching rule wins. Unmatched headings (e.g. "Datasets") are "other_sections".
SECTION_RULES = (
    ("acknowledgments", r"acknowledg"),
    ("appendix", r"appendi|supplement"),
    ("conclusion", r"conclu|future work|summary|closing remarks"),
    ("related_work", r"related work|background|prior work|previous work|literature|related research"),
    ("introduction", r"introduc|motivation"),
    ("results", r"result|experiment|evaluat|discussion|analys|ablation|finding|case stud|"
                r"validation|benchmark|error|comparison|performance"),
    ("proposed_work", r"method|model|approach|framework|architecture|system|proposed|"
                      r"our |formulation|preliminar|implementation|training|algorithm|design"),
)


def section_category(name: Optional[str]) -> str:
    top = (name or "").split(":::")[0].strip().lower()
    top = re.sub(r"^[0-9ivx]+[.)]?\s+", "", top)
    for category, pattern in SECTION_RULES:
        if re.search(pattern, top):
            return category
    return "other_sections"


def section_sizes(paper: dict[str, Any]) -> dict[str, Any]:
    sizes = {f"{c}_{u}": 0 for c, _ in SECTION_RULES for u in ("words", "characters")}
    sizes.update(other_sections_words=0, other_sections_characters=0)
    full_text = paper.get("full_text") or []
    named = [section_category(sec.get("section_name")) for sec in full_text]
    for index, section in enumerate(full_text):
        category = named[index]
        if category == "other_sections":
            # Topic-named headings ("FlowSeq", "Datasets"): infer from position
            # between the nearest named sections.
            before = next((c for c in reversed(named[:index]) if c != "other_sections"), None)
            after = next((c for c in named[index + 1:] if c != "other_sections"), None)
            if before in ("conclusion", "acknowledgments", "appendix"):
                category = "appendix"
            elif before == "results" and after in ("results", "conclusion", "acknowledgments", None):
                category = "results"
            elif before in ("introduction", "related_work", "proposed_work") and after in (
                "proposed_work", "results", "related_work", "conclusion"
            ):
                category = "proposed_work"
        text = "\n".join(p for p in section.get("paragraphs") or [] if p)
        sizes[f"{category}_words"] += len(text.split())
        sizes[f"{category}_characters"] += len(text)
    sizes["has_appendix"] = int(sizes["appendix_words"] > 0)
    return sizes


def unit_keys(locations: dict[tuple, Any]) -> dict[str, set[tuple]]:
    """Group gold location keys by level (same grouping as the scorer)."""
    return {
        "section": {retrieval.LEVELS["section"](k) for k in locations},
        "paragraph": {k for k in locations if k[1] == "paragraph"},
        "figure": {k for k in locations if k[1] == "figure/table"},
    }


def load_annotations(path: Path) -> list[dict[str, Any]]:
    csv.field_size_limit(10**9)
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            evidence: dict[tuple, dict[str, Any]] = {}
            for record in json.loads(row["evidence_references"] or "[]"):
                if record.get("status") in ("found", "partially found"):
                    for location in record["locations"]:
                        evidence.setdefault(retrieval.location_key(row["paper_id"], location), location)
            rows.append({**row, "evidence": evidence})
    return rows


def page_of(file: str) -> Optional[int]:
    m = re.match(r"(\d+)-", Path(file or "").name)
    return int(m.group(1)) if m else None


def build_rows(
    papers: dict[str, Any],
    stats: dict[str, dict[str, Any]],
    annotations: list[dict[str, Any]],
    predictions: dict[str, dict[str, Any]],
    sections: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    paper_ids = list(papers)
    position = {p: i for i, p in enumerate(paper_ids, start=1)}

    # How often each paper / section / paragraph / figure is referenced by
    # annotations across the whole answer sheet.
    counts = {level: Counter() for level in ("paper", "section", "paragraph", "figure")}
    for a in annotations:
        counts["paper"][a["paper_id"]] += 1
        for level, keys in unit_keys(a["evidence"]).items():
            counts[level].update(keys)

    rows, skipped = [], 0
    for a in annotations:
        prediction = predictions.get(a["question_id"])
        if prediction is None:
            skipped += 1
            continue
        pid = a["paper_id"]
        s = stats[pid]
        text = s["text_stats"]
        question = {"paper_id": pid, "locations": {"evidence": a["evidence"]}}
        scores = retrieval.top1_scores(question, prediction)
        keys = unit_keys(a["evidence"])

        row: dict[str, Any] = {
            "question_id": a["question_id"],
            "paper_id": pid,
            "question": a["question"],
            "answer_type": a["answer_type"],
            "annotation_index": a["annotation_index"],
            "annotation_id": a["annotation_id"],
            "worker_id": a["worker_id"],
            **{t: scores[t] for t in TARGETS},
            "figure_caption_correct_incl_references": scores["figure_caption_correct_incl_references"],
            "title_characters": text["title"]["characters"],
            "title_words": text["title"]["words"],
            "title_whitespace_characters": text["title"]["whitespace_characters"],
            # "size of paper" = bytes of the paper's record in the dataset JSON
            "paper_size_bytes": len(json.dumps(papers[pid], ensure_ascii=False).encode("utf-8")),
            "abstract_characters": text["abstract"]["characters"],
            "abstract_words": text["abstract"]["words"],
            "figures": s["figures_and_tables"]["figures"],
            "tables": s["figures_and_tables"]["tables"],
            "figures_and_tables": s["figures_and_tables"]["total"],
            "sections": s["structure"]["sections"],
            "paragraphs": s["structure"]["paragraphs"],
            "body_characters": text["body_including_section_headings"]["characters"],
            "body_words": text["body_including_section_headings"]["words"],
            "captions_characters": text["figure_table_captions"]["characters"],
            "captions_words": text["figure_table_captions"]["words"],
            "all_text_characters": text["all_available_text"]["characters"],
            "all_text_words": text["all_available_text"]["words"],
            "paper_reference_count": counts["paper"][pid],
            "section_reference_count": max((counts["section"][k] for k in keys["section"]), default=""),
            "paragraph_reference_count": max((counts["paragraph"][k] for k in keys["paragraph"]), default=""),
            "figure_reference_count": max((counts["figure"][k] for k in keys["figure"]), default=""),
            "gold_units": len(a["evidence"]),
            "paper_position": position[pid],
            "paper_position_fraction": round(position[pid] / len(paper_ids), 4),
            "predicted_paper_id": ((prediction.get("retrieved_passages") or [{}])[0]).get("paper_id", ""),
            "gold_paper_rank": prediction.get("gold_paper_rank", ""),
            **sections[pid],
        }
        # Gold figure/table (first one if several): position, page, file.
        figure = {"figure_item_index": "", "figure_position_fraction": "", "figure_page": "",
                  "figure_kind": "", "figure_file": "", "figure_file_size_bytes": "",
                  "figure_width_pixels": "", "figure_height_pixels": ""}
        if keys["figure"]:
            item_index = int(sorted(keys["figure"], key=lambda k: int(k[4]))[0][4])
            items = s["figures_and_tables"]["items"]
            item = items[item_index - 1] if 1 <= item_index <= len(items) else {}
            figure.update(
                figure_item_index=item_index,
                figure_position_fraction=round(item_index / len(items), 4) if items else "",
                figure_page=page_of(item.get("file", "")) or "",
                figure_kind=item.get("kind", ""),
                figure_file=item.get("file", ""),
                figure_file_size_bytes=item.get("file_size_bytes") or "",
                figure_width_pixels=item.get("image_width_pixels") or "",
                figure_height_pixels=item.get("image_height_pixels") or "",
            )
        row.update(figure)
        rows.append(row)
    return rows, skipped


def describe(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None}
    return {"n": len(values), "mean": round(statistics.fmean(values), 3),
            "median": statistics.median(values)}


def summarize(rows: list[dict[str, Any]], bins: int, min_group: int) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for target in TARGETS:
        scored = [r for r in rows if r[target] != ""]
        result: dict[str, Any] = {
            "scored_annotations": len(scored),
            "accuracy": round(sum(r[target] for r in scored) / len(scored), 4) if scored else None,
            "numeric": {},
            "categorical": {},
        }
        for feature in NUMERIC:
            pairs = [(float(r[feature]), r[target]) for r in scored if r[feature] != ""]
            if not pairs:
                continue
            correct = [v for v, y in pairs if y == 1]
            wrong = [v for v, y in pairs if y == 0]
            # Accuracy within quantile bins of the feature.
            ordered = sorted(pairs)
            quantiles = []
            for b in range(bins):
                chunk = ordered[b * len(ordered) // bins:(b + 1) * len(ordered) // bins]
                if chunk:
                    quantiles.append({
                        "range": [chunk[0][0], chunk[-1][0]],
                        "n": len(chunk),
                        "accuracy": round(sum(y for _, y in chunk) / len(chunk), 4),
                    })
            result["numeric"][feature] = {
                "correct": describe(correct), "wrong": describe(wrong), "quantile_bins": quantiles,
            }
        for feature in CATEGORICAL:
            groups: dict[str, list[int]] = defaultdict(list)
            for r in scored:
                groups[str(r[feature])].append(r[target])
            kept = {g: v for g, v in groups.items() if len(v) >= min_group}
            result["categorical"][feature] = {
                "groups": len(groups),
                "groups_shown": len(kept),
                "by_group": {
                    g: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)}
                    for g, v in sorted(kept.items(), key=lambda x: -len(x[1]))
                },
            }
        summary[target] = result
    return summary


def write_report(path: Path, summary: dict[str, Any], meta: dict[str, Any],
                 sections: dict[str, Any]) -> None:
    lines = ["# Correct vs wrong top-1 predictions", ""]
    lines += [f"- {k}: {v}" for k, v in meta.items()] + [""]
    lines += ["Share of body words by section category: "
              + ", ".join(f"{k} {v}" for k, v in sections["section_category_coverage"].items())
              + f"; papers with an appendix: {sections['papers_with_appendix']}", ""]
    for target, result in summary.items():
        lines += [f"## {target}: accuracy {result['accuracy']} "
                  f"over {result['scored_annotations']} annotations", "",
                  "| Feature | Correct n | Correct mean | Correct median | Wrong n | Wrong mean | Wrong median |",
                  "|---|---|---|---|---|---|---|"]
        for feature, d in result["numeric"].items():
            c, w = d["correct"], d["wrong"]
            lines.append(f"| {feature} | {c['n']} | {c['mean']} | {c['median']} | "
                         f"{w['n']} | {w['mean']} | {w['median']} |")
        for feature, d in result["categorical"].items():
            shown = list(d["by_group"].items())[:15]
            lines += ["", f"**By {feature}** ({d['groups']} groups, "
                      f"{d['groups_shown']} with enough annotations; largest shown)", "",
                      "| Group | n | Accuracy |", "|---|---|---|"]
            lines += [f"| {g} | {v['n']} | {v['accuracy']} |" for g, v in shown]
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=paper_stats_module.DEFAULT_DATASET)
    parser.add_argument("--answer-sheet", type=Path, default=retrieval.DEFAULT_ANSWER_SHEET)
    parser.add_argument("--predictions", type=Path, nargs="+", default=retrieval.DEFAULT_PREDICTIONS)
    parser.add_argument("--assets-dir", type=Path,
                        help="Folder with the figure/table PNGs (QASPER does not ship them); "
                             "enables file size and resolution.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "analysis")
    parser.add_argument("--bins", type=int, default=4, help="Quantile bins per numeric feature.")
    parser.add_argument("--min-group", type=int, default=5,
                        help="Smallest worker/annotation group shown in the report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    papers = json.loads(args.dataset.read_text(encoding="utf-8"))
    try:
        import PIL  # noqa: F401
        pillow = True
    except ImportError:
        pillow = False
    stats = {
        pid: paper_stats_module.paper_stats(pid, paper, args.assets_dir, pillow)
        for pid, paper in papers.items()
    }
    annotations = load_annotations(args.answer_sheet)
    predictions = retrieval.load_predictions(args.predictions)
    sections = {pid: section_sizes(paper) for pid, paper in papers.items()}
    rows, skipped = build_rows(papers, stats, annotations, predictions, sections)

    section_summary = {
        "section_category_coverage": {
            c: round(sum(s[f"{c}_words"] for s in sections.values())
                     / max(1, sum(v for s in sections.values() for k, v in s.items()
                                  if k.endswith("_words"))), 4)
            for c in [*dict(SECTION_RULES), "other_sections"]
        },
        "papers_with_appendix": sum(s["has_appendix"] for s in sections.values()),
    }
    if not rows:
        raise SystemExit("No annotation has a prediction; check --predictions.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0])
    with (args.output_dir / "per-annotation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, args.bins, args.min_group)
    meta = {
        "papers_in_corpus": len(papers),
        "annotations_analysed": len(rows),
        "annotations_without_prediction_skipped": skipped,
        "predictions": [str(p) for p in args.predictions],
        "figure_images": str(args.assets_dir) if args.assets_dir else
        "not provided (file size / resolution empty)",
        "note": "annotation_id is unique per annotation, so its groups have one row each.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "sections": section_summary, "targets": summary},
                   indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(args.output_dir / "report.md", summary, meta, section_summary)
    print(json.dumps(meta, indent=2))
    for target, result in summary.items():
        print(f"{target}: accuracy {result['accuracy']} over {result['scored_annotations']}")
    print(f"Outputs: {args.output_dir}/per-annotation.csv, summary.json, report.md")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# How to run (after Qwen.sh has produced predictions)
#
#   conda activate QA_Corpus
#   cd ~/QA_Corpus
#   python analyze_qasper_predictions.py \
#       --predictions outputs/qwen3-vl-reranker-train-predictions.shard0.jsonl \
#                     outputs/qwen3-vl-reranker-train-predictions.shard1.jsonl
#   # optional: --assets-dir /path/to/qasper/figures  (PNG size + resolution)
#
# Outputs (outputs/analysis/):
#   per-annotation.csv  one row per annotation: 0/1 paper/section/paragraph/
#                       figure-caption + every feature
#   summary.json        correct vs wrong mean/median and quantile-bin accuracy
#                       per feature; accuracy per annotation_index / worker_id
#   report.md           the same as readable tables
#
# Uses qasper_paper_stats.py (paper features), evaluate_qasper_retrieval.py
# (0/1 definitions) and the answer sheet from answer_sheet_scraper.py.
# Annotations of questions without a prediction are skipped, not counted wrong.
# ---------------------------------------------------------------------------
