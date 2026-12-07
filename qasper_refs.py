"""Resolve the anonymous reference markers QASPER puts in paper text.

QASPER replaces "Table 3", "Figure 2", "[12]", "Section 4" with ids such as
TABREF23, FIGREF5, BIBREF12, SECREF4. Shared by evaluate_qasper_qwen.py and
answer_sheet_scraper.py (no heavy dependencies).
"""

from __future__ import annotations

import re
from typing import Any, Optional


FLOAT_MARKERS = {"TABREF": "Table", "FIGREF": "Figure"}
MARKER = re.compile(r"\b([A-Z]*BIBREF|TABREF|FIGREF|SECREF|EQREF|FOOTREF|UNKREF)(\d+)\b")


ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
ABBREVIATION = {"Table": "Tab", "Figure": "Fig"}


def _number(token: str) -> Optional[int]:
    if token.isdigit():
        return int(token)
    token = token.upper()
    if not token or any(ch not in ROMAN for ch in token):
        return None
    total = 0
    for ch, nxt in zip(token, token[1:] + " "):
        value = ROMAN[ch]
        total += -value if nxt in ROMAN and ROMAN[nxt] > value else value
    return total


def float_number(kind: str, caption: str, file: str) -> Optional[int]:
    """Number of a figure/table from its caption ("Table 3", "TABLE V",
    "Fig. 2") or, failing that, its file name ("18-TableV-1.png")."""
    names = f"{kind}|{ABBREVIATION[kind]}\\.?"
    m = re.match(rf"\s*(?:{names})\s*([0-9]+|[IVXLC]+)\b", caption, re.IGNORECASE)
    if not m:
        m = re.search(rf"{kind}([0-9]+|[IVXLC]+)-", file)
    return _number(m.group(1)) if m else None


def build_float_map(paper: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map TABREF<n>/FIGREF<n> markers to figures_and_tables items.

    QASPER replaces "Table 3" with an anonymous id like TABREF23. The ids are
    numbered in document order, so the k-th smallest distinct TABREF id is
    Table k (likewise FIGREF -> Figure k). Checked on all splits against
    annotations that select a citing paragraph and one caption together:
    tables 188/210 (90%), figures 27/31 (87%). Hence mapping="inferred".
    """
    paragraphs = [x for s in paper.get("full_text") or [] for x in s.get("paragraphs") or []]
    mapping: dict[str, dict[str, Any]] = {}
    for marker, kind in FLOAT_MARKERS.items():
        numbered: dict[int, tuple[int, dict[str, Any]]] = {}
        for item_index, item in enumerate(paper.get("figures_and_tables") or [], start=1):
            caption, file = item.get("caption") or "", item.get("file") or ""
            number = float_number(kind, caption, file)
            if number is not None:
                numbered.setdefault(number, (item_index, item))
        ids = sorted({int(n) for x in paragraphs for n in re.findall(rf"\b{marker}(\d+)\b", x)})
        for k, marker_id in enumerate(ids, start=1):
            if k in numbered:
                item_index, item = numbered[k]
                mapping[f"{marker}{marker_id}"] = {
                    "kind": kind.lower(),
                    "number": k,
                    "item_index": item_index,
                    "file": item.get("file"),
                    "caption": item.get("caption"),
                    "mapping": "inferred",
                }
    return mapping


def extract_references(text: str, float_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Figures/tables, cited works and other markers referenced by a passage."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    floats: dict[str, dict[str, Any]] = {}
    citations: dict[str, list[str]] = {}
    other: dict[str, list[str]] = {}
    for sentence in sentences:
        for prefix, number in MARKER.findall(sentence):
            marker = f"{prefix}{number}"
            if prefix in FLOAT_MARKERS:
                floats.setdefault(marker, {"marker": marker, **float_map.get(
                    marker, {"kind": FLOAT_MARKERS[prefix].lower(), "mapping": "unresolved"})})
            elif prefix.endswith("BIBREF"):
                citations.setdefault(marker, []).append(sentence)
            else:
                other.setdefault(prefix, []).append(marker)
    return {
        "figures_tables": list(floats.values()),
        # QASPER has no bibliography, so a cited work is only its marker and
        # the sentence that cites it.
        "cited_works": [
            {"marker": m, "context": list(dict.fromkeys(ctx))} for m, ctx in citations.items()
        ],
        "other_markers": {k: list(dict.fromkeys(v)) for k, v in other.items()},
    }
