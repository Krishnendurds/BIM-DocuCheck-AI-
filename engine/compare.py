"""Title block comparison, manual match resolution, and batch QA orchestration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import time
from typing import Any

from rapidfuzz import fuzz

from engine.cell_reader import _sig_same
from engine.labels import _label_model
from engine.matching import _filename_match_score, _norm_code, _pair_one_to_one
from engine.models import (
    CANONICAL_FIELDS,
    DrawingComparisonResult,
    ExtractedTitleBlock,
    FieldComparison,
    MANDATORY_FIELDS,
    MatchCandidate,
    _parse_rev,
)
from engine.pdf_extractor import extract_drawing_cached


def _compare_field(fn: str, pval: str, cval: str) -> FieldComparison:
    sim = round(SequenceMatcher(None, pval.lower(), cval.lower()).ratio() * 100.0, 1)
    if not cval:
        return FieldComparison(fn, pval or "—", "— (Blank)", False, "Missing", f"{fn} missing", 0.0)
    if fn in {"Rev", "Latest Revision Entry"}:
        if pval.strip().upper() == cval.strip().upper():
            return FieldComparison(fn, pval, cval, True, "Match", "Exact match", 100.0)
        if fn == "Rev":
            pr, cr = _parse_rev(pval), _parse_rev(cval)
            if pr and cr and pr[0] == cr[0] and cr[1] < pr[1]:
                return FieldComparison(fn, pval, cval, False, "Mismatch", f"Revision regressed ({pval} -> {cval})", sim)
        # a different revision is a difference, never a match: only identical values are shown green
        return FieldComparison(fn, pval or "—", cval, False, "Revision Changed", f"Revision changed ({pval or '—'} -> {cval})", sim)
    if pval.lower() == cval.lower() or (fn in {"Drawn", "Design", "Checked"} and not pval):
        return FieldComparison(fn, pval or "—", cval, True, "Match", "Exact match", 100.0)
    return FieldComparison(fn, pval or "—", cval, False, "Mismatch", f"Difference detected ({sim}% similarity)", sim)


def _item_display(it: Any) -> str:
    if it.kind == "image":
        return f"[Logo, read from image] {it.value}" if it.value else "[Graphic — no text, compared as image]"
    return it.value


def _compare_items(prev_items: list[Any], curr_items: list[Any]) -> list[FieldComparison]:
    """Compare every title block label of the new drawing against the same label of the previous drawing."""
    pmap = {it.label.lower(): it for it in prev_items}
    diffs, used = [], set()
    for it in curr_items:
        key, cval = it.label.lower(), _item_display(it)
        p = pmap.get(key)
        if p is None and it.label.startswith("Revision table – Rev "):
            diffs.append(FieldComparison(it.label, "— (Not in previous drawing)", cval or "— (Blank)", False, "New Revision", "Revision row added in the new drawing", 0.0))
            continue
        if p is None:
            diffs.append(FieldComparison(it.label, "— (Not in previous drawing)", cval or "— (Blank)", False, "New Field", "Label not present in previous title block", 0.0))
            continue
        used.add(key)
        pval = _item_display(p)
        if it.kind == "image" or p.kind == "image":
            same = it.kind == p.kind and _sig_same(p.sig, it.sig, 0.8 if it.label.startswith("Revision table") else 7.0)
            diffs.append(FieldComparison(it.label, pval, cval, same, "Match" if same else "Mismatch", "Image identical" if same else "Logo / graphic differs", 100.0 if same else 0.0))
        elif not it.value and not p.value:
            bad = it.canon in MANDATORY_FIELDS
            diffs.append(FieldComparison(it.label, "— (Blank)", "— (Blank)", not bad, "Missing" if bad else "Match", f"{it.label} missing" if bad else "Blank in both drawings", 0.0 if bad else 100.0))
        else:
            fc = _compare_field(it.canon or it.label, p.value, it.value)
            fc.field_name, fc.note = it.label, fc.note.replace(f"{it.canon} missing", f"{it.label} missing") if it.canon else fc.note
            diffs.append(fc)
    cur_keys = {it.label.lower() for it in curr_items}
    diffs += [FieldComparison(p.label, _item_display(p) or "— (Blank)", "— (Missing in new drawing)", False, "Missing", "Label not present in new title block", 0.0) for p in prev_items if p.label.lower() not in cur_keys]
    return diffs


def _compare_pair(
    curr: ExtractedTitleBlock,
    prev: ExtractedTitleBlock | None,
    conf: float,
    method: str,
    curr_index: int = 0,
    prev_index: int | None = None,
    match_status: str = "AUTO_MATCHED",
    suggested_prev_index: int | None = None,
    suggested_prev_file: str | None = None,
    candidate_matches: list[MatchCandidate] | None = None,
    ref_prev: ExtractedTitleBlock | None = None,
    ref_prev_index: int | None = None,
) -> DrawingComparisonResult:
    cands = candidate_matches or []
    if prev is None and ref_prev is not None:
        if curr.items and ref_prev.items:
            diffs = _compare_items(ref_prev.items, curr.items)
        else:
            has_text = bool(curr.raw_lines or ref_prev.raw_lines)
            diffs = [_compare_field(fn, ref_prev.fields.get(fn, "").strip(), curr.fields.get(fn, "").strip()) for fn in CANONICAL_FIELDS if ref_prev.fields.get(fn, "").strip() or curr.fields.get(fn, "").strip() or (has_text and fn in MANDATORY_FIELDS)]
        red_c, green_c = sum(1 for d in diffs if not d.is_match), sum(1 for d in diffs if d.is_match)
        return DrawingComparisonResult(curr.filename, None, curr.fields.get("Drawing No.") or curr.filename, curr.fields.get("Drawing Title") or "—", conf, method, "NEEDS_CONFIRMATION" if match_status == "NEEDS_CONFIRMATION" else "UNPAIRED", red_c, green_c, 65.0 if red_c else 35.0, diffs, [], None, curr, curr_index, None, match_status, suggested_prev_index, suggested_prev_file, cands, ref_prev_index, ref_prev.filename)
    if prev is None and curr.items:
        diffs = [
            FieldComparison(
                it.label, "— (No Confirmed Baseline)", _item_display(it) or "— (Blank)", bool(_item_display(it)) or it.canon not in MANDATORY_FIELDS,
                "Extracted" if _item_display(it) else ("Missing" if it.canon in MANDATORY_FIELDS else "Blank"),
                "Extracted only (awaiting match)" if _item_display(it) else ("Mandatory field missing" if it.canon in MANDATORY_FIELDS else "Blank on drawing"), 100.0 if _item_display(it) else 0.0,
            )
            for it in curr.items
        ]
        red_c = sum(1 for d in diffs if not d.is_match)
        return DrawingComparisonResult(curr.filename, None, curr.fields.get("Drawing No.") or curr.filename, curr.fields.get("Drawing Title") or "—", conf, method, "NEEDS_CONFIRMATION" if match_status == "NEEDS_CONFIRMATION" else "UNPAIRED", red_c, 0, 65.0 if red_c else 35.0, diffs, [], None, curr, curr_index, None, match_status, suggested_prev_index, suggested_prev_file, cands)
    if prev is None:
        diffs = [
            FieldComparison(fn, "— (No Confirmed Baseline)", curr.fields.get(fn) or "— (Missing)", bool(curr.fields.get(fn)), "Extracted" if curr.fields.get(fn) else "Missing", "Extracted only (awaiting match)" if curr.fields.get(fn) else "Mandatory field missing", 100.0 if curr.fields.get(fn) else 0.0)
            for fn in CANONICAL_FIELDS if curr.fields.get(fn) or fn in {"Drawing No.", "Drawing Title", "Rev", "Status", "Checked"}
        ]
        red_c = sum(1 for d in diffs if not d.is_match)
        return DrawingComparisonResult(curr.filename, None, curr.fields.get("Drawing No.") or curr.filename, curr.fields.get("Drawing Title") or "—", conf, method, "NEEDS_CONFIRMATION" if match_status == "NEEDS_CONFIRMATION" else "UNPAIRED", red_c, 0, 65.0 if red_c else 35.0, diffs, [], None, curr, curr_index, None, match_status, suggested_prev_index, suggested_prev_file, cands)

    has_text = bool(curr.raw_lines or prev.raw_lines)
    if curr.items and prev.items:
        diffs = _compare_items(prev.items, curr.items)
    else:
        diffs = [_compare_field(fn, prev.fields.get(fn, "").strip(), curr.fields.get(fn, "").strip()) for fn in CANONICAL_FIELDS if prev.fields.get(fn, "").strip() or curr.fields.get(fn, "").strip() or (has_text and fn in MANDATORY_FIELDS)]

    p_set = {l for l in prev.raw_lines if len(l) >= 3}
    c_set = {l for l in curr.raw_lines if len(l) >= 3}
    extra = [
        (l, l, True) if l in p_set else ((bp if fuzz.ratio(bp, l) >= 45 else "— (New / Changed Line)", l, False) if (bp := (max(p_set, key=lambda p: fuzz.ratio(p, l)) if p_set else "")) else ("— (New / Changed Line)", l, False))
        for l in curr.raw_lines if len(l) >= 3
    ]
    matched_p = {p for p, _, _ in extra}
    extra += [(l, "— (Missing in New Drawing)", False) for l in prev.raw_lines if len(l) >= 3 and l not in c_set and l not in matched_p]

    red_c, green_c = sum(1 for d in diffs if not d.is_match), sum(1 for d in diffs if d.is_match)
    total_red = red_c if diffs else sum(1 for _, _, ok in extra if not ok)
    return DrawingComparisonResult(
        curr.filename, prev.filename,
        curr.fields.get("Drawing No.") or prev.fields.get("Drawing No.") or curr.filename,
        curr.fields.get("Drawing Title") or prev.fields.get("Drawing Title") or "—",
        conf, method, "PASS" if total_red == 0 else "DIFF", total_red, green_c, min(100.0, round(total_red * 22.5, 1)),
        diffs, extra, prev, curr, curr_index, prev_index, match_status, suggested_prev_index, suggested_prev_file, cands,
    )


def _sort_results(results: list[DrawingComparisonResult]) -> list[DrawingComparisonResult]:
    order = {"DIFF": 0, "NEEDS_CONFIRMATION": 1, "UNPAIRED": 2, "PASS": 3}
    return sorted(results, key=lambda r: (order.get(r.overall_status, 9), -r.red_count, r.curr_index))


def _pick_reference(curr: ExtractedTitleBlock, prev_docs: list[ExtractedTitleBlock], claimed: set[int], preferred: list[int | None]) -> int | None:
    """Previous drawing to display beside an unconfirmed new drawing: suggested one first, else the closest unused one."""
    for j in preferred:
        if j is not None and 0 <= j < len(prev_docs) and j not in claimed:
            return j
    free = [j for j in range(len(prev_docs)) if j not in claimed]
    if not free:
        return None

    def closeness(j: int) -> float:
        p = prev_docs[j]
        return (
            fuzz.ratio(_norm_code(p.fields.get("Drawing No.", "")), _norm_code(curr.fields.get("Drawing No.", "")))
            + fuzz.token_sort_ratio(p.fields.get("Drawing Title", "").lower(), curr.fields.get("Drawing Title", "").lower())
            + _filename_match_score(p.filename, curr.filename)
        )

    return max(free, key=closeness)


def compute_missing_baselines(prev_docs: list[ExtractedTitleBlock], results: list[DrawingComparisonResult]) -> list[ExtractedTitleBlock]:
    claimed = {r.prev_index for r in results if r.prev_index is not None}
    return [prev_docs[j] for j in range(len(prev_docs)) if j not in claimed]


def apply_manual_match(
    results: list[DrawingComparisonResult],
    prev_docs: list[ExtractedTitleBlock],
    curr_index: int,
    chosen_prev_index: int | None,
) -> tuple[list[DrawingComparisonResult], list[ExtractedTitleBlock]]:
    if chosen_prev_index is not None:
        if not (0 <= chosen_prev_index < len(prev_docs)):
            raise ValueError("Invalid baseline drawing selection.")
        for r in results:
            if r.curr_index != curr_index and r.prev_index == chosen_prev_index:
                raise ValueError(f"Baseline '{prev_docs[chosen_prev_index].filename}' is already paired with '{r.new_file}'.")
    claimed = {r.prev_index for r in results if r.prev_index is not None and r.curr_index != curr_index}
    if chosen_prev_index is not None:
        claimed.add(chosen_prev_index)

    def unconfirmed(r: DrawingComparisonResult, method: str, status: str, sug_idx: int | None, sug_file: str | None) -> DrawingComparisonResult:
        ref = _pick_reference(r.curr_data, prev_docs, claimed, [r.ref_prev_index, sug_idx] + [c.prev_index for c in r.candidate_matches])
        return _compare_pair(r.curr_data, None, r.pair_confidence if status == "NEEDS_CONFIRMATION" else 0.0, method, r.curr_index, None, status, sug_idx, sug_file, r.candidate_matches, prev_docs[ref] if ref is not None else None, ref)

    updated = []
    for r in results:
        if r.curr_index != curr_index:
            stale = r.prev_index is None and r.ref_prev_index is not None and r.ref_prev_index in claimed
            updated.append(unconfirmed(r, r.pair_method, r.match_status, r.suggested_prev_index, r.suggested_prev_file) if stale else r)
        elif chosen_prev_index is None:
            updated.append(unconfirmed(r, "Marked Unpaired by User", "UNPAIRED", None, None))
        else:
            p = prev_docs[chosen_prev_index]
            conf = next((c.confidence for c in r.candidate_matches if c.prev_index == chosen_prev_index), r.pair_confidence or 100.0)
            updated.append(_compare_pair(r.curr_data, p, conf, "Manual Confirmation", r.curr_index, chosen_prev_index, "CONFIRMED", chosen_prev_index, p.filename, r.candidate_matches))
    res = _sort_results(updated)
    return res, compute_missing_baselines(prev_docs, res)


def run_batch_qa_detailed(
    prev_files: list[tuple[str, bytes]],
    curr_files: list[tuple[str, bytes]],
    progress_cb: Any = None,
) -> tuple[list[DrawingComparisonResult], list[ExtractedTitleBlock], list[ExtractedTitleBlock], list[ExtractedTitleBlock], float]:
    t0, total, done = time.perf_counter(), len(prev_files) + len(curr_files), 0
    _label_model()
    prev_docs, curr_docs = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(lambda item: extract_drawing_cached(item[0], item[1]), prev_files):
            prev_docs.append(res); done += 1
            if progress_cb: progress_cb(done, total, f"Indexed baseline: {res.filename}")
        for res in pool.map(lambda item: extract_drawing_cached(item[0], item[1]), curr_files):
            curr_docs.append(res); done += 1
            if progress_cb: progress_cb(done, total, f"Extracted submission: {res.filename}")

    decisions = _pair_one_to_one(prev_docs, curr_docs)
    claimed = {d.prev_index for d in decisions if d.match_status == "AUTO_MATCHED" and d.prev_index is not None}
    results = []
    for dec in decisions:
        curr = curr_docs[dec.curr_index]
        p = prev_docs[dec.prev_index] if (dec.match_status == "AUTO_MATCHED" and dec.prev_index is not None) else None
        sp_idx = dec.prev_index if dec.prev_index is not None and dec.match_status in {"AUTO_MATCHED", "NEEDS_CONFIRMATION"} else None
        sp_file = prev_docs[sp_idx].filename if sp_idx is not None else None
        ref = None if p else _pick_reference(curr, prev_docs, claimed, [sp_idx] + [c.prev_index for c in dec.candidates])
        results.append(_compare_pair(curr, p, dec.confidence, dec.method, dec.curr_index, dec.prev_index if p else None, dec.match_status, sp_idx, sp_file, dec.candidates, prev_docs[ref] if ref is not None else None, ref))
    results = _sort_results(results)
    return results, compute_missing_baselines(prev_docs, results), prev_docs, curr_docs, round(time.perf_counter() - t0, 2)
