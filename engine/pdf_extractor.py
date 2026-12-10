"""PDF token extraction, fallback title block parsing, and cached extraction entry point."""

from __future__ import annotations

from hashlib import sha256
import io
import os
import re
import threading
import time
from typing import Any

from pypdf import PdfReader

from engine.cell_reader import _extract_tb_items, _fields_from_items
from engine.labels import (
    _clean_field_value,
    _containing_box,
    _group_lines,
    _in_box,
    _is_label_text,
    _is_val_tok,
    _is_valid_value,
    _join_cell_tokens,
    classify_label_ml,
)
from engine.models import (
    CANONICAL_FIELDS,
    DRAWING_NO_RE,
    ExtractedTitleBlock,
    INLINE_LABEL_PATS,
    MANDATORY_FIELDS,
    REV_LINE_RE,
    REV_SPLIT_RE,
    TextToken,
    TitleBlockBox,
    _IGNORED_HEADER_RE,
    _parse_rev,
)
from engine.ocr_cv import (
    _cluster_ocr_words,
    _detect_tb_boxes,
    _enhance_bgr_for_ocr,
    _fix_ocr_code,
    _hybrid_enrich_title_block,
    _ocr_bgr_words,
    _read_short_cell_values,
    _render_pdf_to_bgr,
)

_NAME_FIELDS = {"Project", "Client", "Architect", "Contractors", "Drawing Title"}
_CACHE: dict[tuple[str, str], ExtractedTitleBlock] = {}
_LOCK = threading.Lock()


def _extract_tokens(page: Any) -> list[TextToken]:
    box = page.cropbox or page.mediabox
    left, bottom, w, h = float(box.left), float(box.bottom), max(float(box.width), 1.0), max(float(box.height), 1.0)
    rot = int(page.get("/Rotate") or 0) % 360
    tokens: list[TextToken] = []

    def visitor(txt: str, cm: list[float], tm: list[float], *_args: Any) -> None:
        if not txt or not isinstance(txt, str):
            return
        cleaned = " ".join(txt.split())
        if not cleaned or not cm or not tm or len(cm) < 6 or len(tm) < 6:
            return
        nx = (cm[0] * tm[4] + cm[2] * tm[5] + cm[4] - left) / w
        ny = (cm[1] * tm[4] + cm[3] * tm[5] + cm[5] - bottom) / h
        if rot == 90:
            nx, ny = ny, 1.0 - nx
        elif rot == 180:
            nx, ny = 1.0 - nx, 1.0 - ny
        elif rot == 270:
            nx, ny = 1.0 - ny, nx
        if -0.05 <= nx <= 1.05 and -0.05 <= ny <= 1.05:
            if tokens and abs(tokens[-1].x - nx) < 1e-6 and abs(tokens[-1].y - ny) < 1e-6:
                tokens[-1].text += cleaned
            else:
                tokens.append(TextToken(nx, ny, cleaned))

    page.extract_text(visitor_text=visitor)
    return tokens


def _nearest_value_unboxed(tok: TextToken, tb_tokens: list[TextToken], field_name: str = "") -> str:
    right = sorted([(c.x - tok.x, c) for c in tb_tokens if _is_val_tok(c, tok) and abs(c.y - tok.y) <= 0.006 and 0.008 <= (c.x - tok.x) <= 0.22], key=lambda i: i[0])
    if right:
        chosen = [right[0][1]]
        for _, nxt in right[1:]:
            est_end = chosen[-1].x + min(0.12, len(chosen[-1].text) * 0.0032)
            if nxt.x - chosen[-1].x <= (0.032 if field_name == "Drawing No." else 0.025) or (field_name == "Drawing No." and nxt.x - est_end <= 0.015):
                chosen.append(nxt)
            else:
                break
        return _join_cell_tokens(chosen, field_name)

    max_dy, max_dx = (0.11, 0.085) if field_name == "Rev" else (0.055, 0.055)
    for dy_dir, sign in ((0.004, -1), (0.004, 1)):
        cands = [
            ((tok.y - c.y if sign < 0 else c.y - tok.y) + abs(c.x - tok.x) * 0.5, c)
            for c in tb_tokens
            if _is_val_tok(c, tok) and abs(c.x - tok.x) <= max_dx
            and dy_dir <= (tok.y - c.y if sign < 0 else c.y - tok.y) <= max_dy
            and not any(
                o is not tok and o is not c and abs(o.x - tok.x) <= max_dx
                and (c.y < o.y < tok.y if sign < 0 else tok.y < o.y < c.y)
                and classify_label_ml(o.text, 0.72)
                for o in tb_tokens
            )
        ]
        if not cands:
            continue
        cands.sort(key=lambda i: i[0])
        anchor = cands[0][1]
        if field_name == "Rev":
            rc = [c for _, c in cands if abs(c.x - anchor.x) <= 0.025 and _is_valid_value("Rev", c.text)]
            if rc:
                anchor = min(rc, key=lambda c: c.y) if sign < 0 else max(rc, key=lambda c: c.y)
        if sign > 0:
            return anchor.text.strip()

        row_toks = sorted([c for c in tb_tokens if _is_val_tok(c, tok) and abs(c.y - anchor.y) <= 0.005 and (field_name == "Drawing No." or abs(c.x - tok.x) <= max_dx)], key=lambda c: c.x)
        ai = row_toks.index(anchor)
        kept = [anchor]
        for idx, step in ((range(ai - 1, -1, -1), -1), (range(ai + 1, len(row_toks)), 1)):
            cur = anchor
            for i in idx:
                cand = row_toks[i]
                if step < 0 and anchor.x >= tok.x - 0.012 and cand.x < tok.x - 0.012:
                    break
                gap = (cur.x - cand.x) if step < 0 else (cand.x - cur.x)
                est = (cand.x if step < 0 else cur.x) + min(0.12, len((cand if step < 0 else cur).text) * 0.0032)
                end_gap = (cur.x - est) if step < 0 else (cand.x - est)
                if gap <= 0.022 or (field_name == "Drawing No." and end_gap <= 0.015):
                    kept.insert(0, cand) if step < 0 else kept.append(cand)
                    cur = cand
                else:
                    break
        joined = _join_cell_tokens(kept, field_name)
        if field_name == "Drawing No." and (joined.endswith("-") or re.search(r"-\d{1,2}$", joined)):
            wrap = sorted(
                [(anchor.y - c.y, c) for c in tb_tokens if _is_val_tok(c, tok) and 0.004 <= (anchor.y - c.y) <= 0.022 and abs(c.x - anchor.x) <= 0.035 and re.fullmatch(r"[A-Z0-9]+(?:-[A-Z0-9]+)*", c.text.strip(), re.I)],
                key=lambda item: item[0],
            )
            if wrap:
                joined = _join_cell_tokens(kept + [wrap[0][1]], field_name)
        return joined
    return ""


def _nearest_value(tok: TextToken, tb_tokens: list[TextToken], field_name: str = "", boxes: list[TitleBlockBox] | None = None) -> str:
    """Resolve a label's value strictly inside its OpenCV grid cell when available."""
    if not boxes:
        return _nearest_value_unboxed(tok, tb_tokens, field_name)
    tok_box = _containing_box(tok, boxes)
    if tok_box is None:
        return _nearest_value_unboxed(tok, tb_tokens, field_name)

    same_toks = [c for c in tb_tokens if c is not tok and _in_box(c, tok_box)]
    same_vals = [c for c in same_toks if _is_val_tok(c, tok)]
    if same_vals:
        val = _nearest_value_unboxed(tok, [tok] + same_toks, field_name)
        if val:
            return val
        ordered = sorted(same_vals, key=lambda c: (-c.y, c.x))
        return _join_cell_tokens(ordered, field_name) if field_name == "Drawing No." else " ".join(_group_lines(ordered)).strip()

    adj_list = [
        b for b in boxes
        if b is not tok_box and (
            (0 <= b.x1 - tok_box.x2 <= 0.015 and min(b.y2, tok_box.y2) - max(b.y1, tok_box.y1) >= 0.008)
            or (0 <= tok_box.y1 - b.y2 <= 0.015 and min(b.x2, tok_box.x2) - max(b.x1, tok_box.x1) >= 0.015)
        )
    ]
    for adj in sorted(adj_list, key=lambda b: abs(b.x1 - tok_box.x1) + abs(tok_box.y1 - b.y2)):
        adj_toks = [c for c in tb_tokens if _in_box(c, adj)]
        if adj_toks and not any(_IGNORED_HEADER_RE.search(c.text) or classify_label_ml(c.text, 0.72) for c in adj_toks):
            ordered = sorted(adj_toks, key=lambda c: (-c.y, c.x))
            return _join_cell_tokens(ordered, field_name) if field_name == "Drawing No." else " ".join(_group_lines(ordered)).strip()
    return ""


def _rev_row_key(row: str) -> tuple[tuple[int, int, int], tuple[str, int], str]:
    m_row = REV_LINE_RE.match(row)
    dt_key, rv_key = (0, 0, 0), ("", 0)
    if m_row:
        ds = m_row.group("date")
        if dm := re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$", ds):
            dt_key = (int(dm.group(1)), int(dm.group(2)), int(dm.group(3)))
        elif dm := re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$", ds):
            yr = int(dm.group(3))
            dt_key = (yr + 2000 if yr < 100 else yr, int(dm.group(2)), int(dm.group(1)))
        if pr := _parse_rev(m_row.group("rev")):
            rv_key = pr
    return (dt_key, rv_key, row)


def _parse_title_block(
    tb_tokens: list[TextToken],
    all_lines: list[str],
    filename: str,
    seed_fields: dict[str, str] | None = None,
    boxes: list[TitleBlockBox] | None = None,
) -> tuple[dict[str, str], list[str], list[str]]:
    fields = dict(seed_fields) if seed_fields else {k: "" for k in CANONICAL_FIELDS}
    tb_lines = _group_lines(tb_tokens)
    rev_rows = [c.strip() for ln in tb_lines + all_lines for c in REV_SPLIT_RE.split(ln.strip()) if REV_LINE_RE.match(c.strip())]

    rev_chk = ""
    if rev_rows and not fields["Rev"]:
        latest = sorted(set(rev_rows), key=_rev_row_key)[-1]
        fields["Latest Revision Entry"] = latest
        if m := REV_LINE_RE.match(latest):
            fields["Rev"], fields["Status"], rev_chk = m.group("rev"), m.group("desc").title(), m.group("chk") or ""

    ordered_tb = sorted(tb_tokens, key=lambda t: (t.y, -t.x))
    for tok in ordered_tb:
        if not tok.text.lower().startswith("bim 360://") and not classify_label_ml(tok.text):
            for fn, pat in INLINE_LABEL_PATS:
                if not fields[fn] and (m := pat.match(tok.text.strip())):
                    # A name field needs "Label: value"; "ARCHITECT SCOPE EDGE, REFER ..." is a drawing note that starts with the word
                    if fn in _NAME_FIELDS and ":" not in tok.text.strip()[:m.start(1)]:
                        continue
                    cand = _clean_field_value(fn, m.group(1))
                    if _is_valid_value(fn, cand):
                        fields[fn] = cand
                        break

    for tok in ordered_tb:
        canon = classify_label_ml(tok.text)
        if canon and not fields[canon]:
            cand = _clean_field_value(canon, _nearest_value(tok, tb_tokens, canon, boxes=boxes))
            if _is_valid_value(canon, cand):
                fields[canon] = cand

    tb_blob = "\n".join(tb_lines)
    if fields["Drawing No."]:
        cur_up = fields["Drawing No."].upper()
        for ln in reversed(tb_lines + all_lines):
            if "BIM 360://" in ln.upper():
                continue
            for m in DRAWING_NO_RE.finditer(ln.upper()):
                fc = m.group(1)
                if len(fc) > len(cur_up) and fc.startswith(cur_up) and any(ch.isdigit() for ch in fc):
                    fields["Drawing No."], cur_up = fc, fc
                    break
    if not fields["Drawing No."]:
        dwg = next((m.group(1) for ln in reversed(tb_lines) if "BIM 360://" not in ln.upper() and (m := DRAWING_NO_RE.search(ln.upper())) and any(ch.isdigit() for ch in m.group(1))), "")
        if not dwg and (fm := DRAWING_NO_RE.search(filename.upper())) and any(ch.isdigit() for ch in fm.group(1)):
            dwg = fm.group(1)
        fields["Drawing No."] = dwg
    if not fields["Rev"]:
        for ln in reversed(tb_lines):
            if rm := re.search(r"\bREV(?:ISION)?[\s.:#-]+([A-Z0-9]{1,3}(?:-[A-Z0-9]{1,2})?)\b", ln, re.I):
                if _is_valid_value("Rev", rm.group(1).strip()):
                    fields["Rev"] = rm.group(1).strip()
                    break
    if not fields["File"] and (fm := re.search(r"(BIM\s*360://[^\n]+|[^\s]+\.(?:rvt|dwg|dgn))", tb_blob, re.I)):
        fields["File"] = fm.group(1).strip()
    if not fields["Project No."]:
        fields["Project No."] = next((pm.group(1) for ln in tb_lines if fields["Drawing No."] not in ln and (pm := re.search(r"\b([A-Z]{1,4}\d{3,6}|PRJ-\d{3,6})\b", ln))), "")
    if not fields["Scale"] and (sm := re.search(r"\b(SCALE\s*1\s*:\s*\d+|1\s*:\s*\d+|AS\s+INDICATED|NTS)\b", tb_blob, re.I)):
        fields["Scale"] = sm.group(1)
    if not fields["Checked"] and rev_chk and not any(classify_label_ml(t.text, 0.75) == "Checked" for t in tb_tokens):
        fields["Checked"] = rev_chk
    for fn in CANONICAL_FIELDS:
        if fn != "Latest Revision Entry" and fields[fn] and _is_label_text(fields[fn]):
            fields[fn] = ""
    return fields, tb_lines, rev_rows


def _mandatory_ok(fields: dict[str, str]) -> int:
    return sum(1 for k in MANDATORY_FIELDS if _is_valid_value(k, fields.get(k, "")))


def extract_drawing_cached(filename: str, file_bytes: bytes) -> ExtractedTitleBlock:
    file_bytes = file_bytes or b""
    fhash = sha256(file_bytes).hexdigest()[:16]
    with _LOCK:
        if (filename, fhash) in _CACHE:
            return _CACHE[(filename, fhash)]

    t0, warnings, extraction_method = time.perf_counter(), [], "pypdf + OpenCV Grid"
    cell_res: ExtractedTitleBlock | None = None
    try:
        import pymupdf  # type: ignore
        with pymupdf.open(stream=file_bytes, filetype="pdf") as doc:
            got = _extract_tb_items(doc[0]) if len(doc) else None
            if got and len(got[0]) >= 4:
                items, tb_lines, used_ocr = got
                fields = _fields_from_items(items, filename)
                rev_rows = [it.value for it in items if it.label.startswith("Revision table")]
                res = ExtractedTitleBlock(
                    filename, fhash, len(doc), fields, tb_lines, rev_rows, " | ".join(tb_lines), round((time.perf_counter() - t0) * 1000, 1), [],
                    extraction_method="Title Block Cell Reader" + (" + Logo OCR" if used_ocr else ""), items=items,
                )
                cell_res = res
                if all(fields[k].strip() for k in MANDATORY_FIELDS):
                    with _LOCK:
                        _CACHE[(filename, fhash)] = res
                    return res
    except Exception:
        pass
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
        page_count = len(reader.pages)
        if not page_count:
            fields, tb_lines, rev_rows, extraction_method = {k: "" for k in CANONICAL_FIELDS}, [], [], "None"
            warnings.append("PDF has 0 pages.")
        else:
            page = reader.pages[0]
            tokens = _extract_tokens(page)
            plain_text = page.extract_text() or ""
            bgr = _render_pdf_to_bgr(file_bytes)
            boxes = _detect_tb_boxes(bgr) if bgr is not None else []

            if len(tokens) < 3 and len(plain_text.strip()) < 15:
                if bgr is not None:
                    ocr_toks = _cluster_ocr_words(_ocr_bgr_words(_enhance_bgr_for_ocr(bgr, upscale=1.5 if bgr.shape[1] < 3200 else 1.0)))
                else:
                    ocr_toks = []
                if ocr_toks:
                    # short values standing alone in a cell ("K1" under REVISION) are skipped by whole-page OCR
                    ocr_toks += _read_short_cell_values(bgr, boxes, ocr_toks) if boxes else []
                    for t in ocr_toks:
                        t.text = _fix_ocr_code(t.text)
                    tokens = ocr_toks
                    extraction_method = "OpenCV + WinRT OCR" if os.name == "nt" else "OpenCV + Tesseract OCR"
                elif plain_text.strip():
                    tokens = [TextToken(0.85, 0.15, ln.strip()) for ln in plain_text.splitlines() if ln.strip()][-40:]
                    extraction_method = "pypdf (Text Fallback)"
                else:
                    extraction_method = "None"
                    warnings.append("No embedded text layer found and OCR extracted no text.")
            elif bgr is not None and boxes:
                tokens, enriched = _hybrid_enrich_title_block(bgr, boxes, tokens)
                if enriched:
                    extraction_method = "pypdf + OpenCV Hybrid OCR"
            elif bgr is None:
                extraction_method = "pypdf (Digital Text)"

            if tokens:
                strict_tb = [t for t in tokens if t.x >= 0.84 and t.y <= 0.49]
                wide_tb = [t for t in tokens if t.x >= 0.52 and t.y <= 0.49] or tokens
                all_lines = _group_lines(tokens)
                primary = strict_tb if len(strict_tb) >= 6 else wide_tb
                fields, tb_lines, rev_rows = _parse_title_block(primary, all_lines, filename, boxes=boxes)
                for region in (wide_tb, [t for t in tokens if t.x >= 0.72], [t for t in tokens if t.y <= 0.32]):
                    if any(not fields[k] for k in ("Drawing No.", "Drawing Title", "Rev", "Project", "Project No.", "Client", "Architect", "Contractors")):
                        fields, _, reg_revs = _parse_title_block(region, all_lines, filename, seed_fields=fields, boxes=boxes)
                        rev_rows = rev_rows or reg_revs
                if not fields["Rev"] or not fields["Drawing No."]:
                    full_fields = _parse_title_block(tokens, all_lines, filename, seed_fields=fields, boxes=boxes)[0]
                    fields["Rev"] = fields["Rev"] or full_fields["Rev"]
                    fields["Drawing No."] = fields["Drawing No."] or full_fields["Drawing No."]
            else:
                fields, tb_lines, rev_rows = {k: "" for k in CANONICAL_FIELDS}, [], []
    except Exception as exc:
        page_count, fields, tb_lines, rev_rows, extraction_method = 0, {k: "" for k in CANONICAL_FIELDS}, [], [], "None"
        warnings.append(f"PDF parse error: {exc}")

    res = ExtractedTitleBlock(filename, fhash, page_count, fields, tb_lines, rev_rows, " | ".join(tb_lines), round((time.perf_counter() - t0) * 1000, 1), warnings, extraction_method=extraction_method)
    # The cell reader missed a mandatory field: keep its reading unless the text parser finds all of them.
    if cell_res is not None and _mandatory_ok(fields) < len(MANDATORY_FIELDS):
        res = cell_res
    with _LOCK:
        _CACHE[(filename, fhash)] = res
    return res
