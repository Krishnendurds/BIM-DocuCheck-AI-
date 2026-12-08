"""BIM DocuCheck AI — Backend Facade (main.py)."""

from __future__ import annotations

from engine.cell_reader import (
    _cells_touch,
    _detect_cells,
    _extract_tb_items,
    _fields_from_items,
    _find_rev_table,
    _find_title_block,
    _ink_bbox,
    _join_units,
    _ocr_regions,
    _page_units,
    _render_page_bgr,
    _rows_of,
    _sig_same,
)
from engine.compare import (
    _compare_field,
    _compare_items,
    _compare_pair,
    _item_display,
    _pick_reference,
    _sort_results,
    apply_manual_match,
    compute_missing_baselines,
    run_batch_qa_detailed,
)
from engine.labels import (
    _canon_for_label,
    _clean_field_value,
    _containing_box,
    _group_lines,
    _in_box,
    _is_label_text,
    _is_val_tok,
    _is_valid_value,
    _join_cell_tokens,
    _label_model,
    _norm_label,
    classify_label_ml,
)
from engine.matching import (
    _clean_stem,
    _compute_tfidf_sims,
    _filename_match_score,
    _norm_code,
    _pair_one_to_one,
    _score_pair,
    pair_batches_ml,
)
from engine.models import (
    CANONICAL_FIELDS,
    DRAWING_NO_RE,
    DrawingComparisonResult,
    ExtractedTitleBlock,
    FIELD_PROTOTYPES,
    FieldComparison,
    INLINE_LABEL_PATS,
    MANDATORY_FIELDS,
    MatchCandidate,
    REV_LINE_RE,
    REV_SPLIT_RE,
    TextToken,
    TitleBlockBox,
    TitleBlockItem,
    _parse_rev,
)
from engine.ocr_cv import (
    _cluster_ocr_words,
    _detect_tb_boxes,
    _enhance_bgr_for_ocr,
    _hybrid_enrich_title_block,
    _ocr_bgr_words,
    _render_pdf_to_bgr,
    _run_winrt,
)
from engine.pdf_extractor import (
    _CACHE,
    _LOCK,
    _extract_tokens,
    _nearest_value,
    _nearest_value_unboxed,
    _parse_title_block,
    _rev_row_key,
    extract_drawing_cached,
)

if __name__ == "__main__":
    from frontent import run_app
    run_app()
