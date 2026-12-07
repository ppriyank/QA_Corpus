# Reference markers (`qasper_refs.py`)

Shared by `evaluate_qasper_qwen.py` (what a predicted passage cites) and `answer_sheet_scraper.py` (what a gold paragraph cites).

In the Qwen dump, `references` appears on `retrieved_passages` and `prediction.location`:

- **`figures_tables`:** each `TABREF<n>`/`FIGREF<n>` marker with the figure or table it points to: kind, number, `item_index`, `file`, `caption`. QASPER replaces "Table 3" with an anonymous id. The k-th smallest distinct id in a paper is Table k (or Figure k), so these mappings are marked `"mapping": "inferred"`. Annotations that select a citing paragraph together with one caption agree with the rule for 90% of tables (188/210) and 87% of figures (27/31). Roman numerals and "Fig."/"TABLE" captions are handled. About 9% of markers stay `"unresolved"`, because the paper has fewer numbered captions than markers. Only figure file names exist in QASPER, not the images.
- **`cited_works`:** each `BIBREF<n>` marker with the sentence(s) that cite it. QASPER has no bibliography, so the cited paper cannot be named.
- **`other_markers`:** `SECREF`, `EQREF`, `FOOTREF` and `UNKREF` markers, unresolved.
