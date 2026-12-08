"""BIM DocuCheck AI — Compact Backend Engine for Title Block QA (main.py)."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import re
import subprocess
import threading
import time
from typing import Any

import cv2
import numpy as np
from pypdf import PdfReader
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CANONICAL_FIELDS = [
    "Drawing No.", "Drawing Title", "Rev", "Status", "Project",
    "Project No.", "Client", "Architect", "Contractors", "Scale",
    "Drawn", "Design", "Checked", "Date", "File", "Latest Revision Entry",
]

FIELD_PROTOTYPES: dict[str, list[str]] = {
    "Drawing No.": ["drawing no", "drawing number", "sheet no", "sheet number", "dwg no", "drg no"],
    "Drawing Title": ["drawing title", "sheet title", "title", "description of drawing"],
    "Rev": ["rev", "revision", "rev no", "rev.", "rev:", "revision no", "revision code", "rev code", "rev / issue", "issue rev", "current revision"],
    "Status": ["status", "issue status", "purpose of issue", "suitability"],
    "Project": ["project", "project name", "scheme", "programme"],
    "Project No.": ["project no", "project number", "project code", "job no", "job number"],
    "Client": ["client", "client name", "employer", "authority", "owner", "developer"],
    "Architect": ["architect", "architects", "architecture", "lead architect", "design architect", "architectural consultant"],
    "Contractors": ["contractors", "contractor", "principal contractor", "general contractor", "main contractor", "consultant", "structural consultant", "mep consultant"],
    "Scale": ["scale", "scale @ a0", "scale @ a1", "scale @ a3", "sheet scale"],
    "Drawn": ["drawn", "drawn by", "author", "cad operator"],
    "Design": ["design", "designed by", "engineer"],
    "Checked": ["checked", "checked by", "chk", "verified by", "approved by"],
    "Date": ["date", "issue date", "drawn date", "plot date"],
    "File": ["file", "file path", "model file", "cad file", "revit file"],
}

DRAWING_NO_RE = re.compile(r"\b([A-Z0-9]{2,6}(?:-[A-Z0-9]{1,8}){2,8}|[A-Z]{1,3}-\d{1,4}(?:-[A-Z0-9]+)*)\b")
REV_LINE_RE = re.compile(
    r"^(?P<rev>[A-Z]{1,3}[-]?\d{1,2}|[A-Z]?\d{1,2}|[A-Z]{1,2})\s+(?P<desc>[A-Za-z][A-Za-z0-9\s/\-&,.()]{3,}?)"
    r"(?:\s+|(?<=[A-Za-z]))(?P<date>\d{2}[-/.]\d{2}[-/.]\d{2,4}|\d{4}[-/.]\d{2}[-/.]\d{2}|\d{1,2}[-\s]+[A-Za-z]{3}[-\s]+\d{2,4})"
    r"(?:\s+(?P<by>[A-Za-z]{2,5})(?:\s+(?P<chk>[A-Za-z]{2,5}))?)?$"
)
REV_SPLIT_RE = re.compile(r"(?=\b(?:0?\d{1,2})\s+(?:ISSUED|FOR|PRELIMINARY|AS\s+BUILT)\b)")
INLINE_LABEL_PATS = [
    (fn, re.compile(rf"^{re.escape(ph)}[\s.:@\-]+(.+)$", re.I))
    for fn, ph in sorted(
        [(f, p) for f, ps in FIELD_PROTOTYPES.items() for p in ps],
        key=lambda item: len(item[1]), reverse=True,
    )
]
_CACHE: dict[tuple[str, str], "ExtractedTitleBlock"] = {}
_LOCK = threading.Lock()


@dataclass
class TextToken:
    x: float
    y: float
    text: str


@dataclass(frozen=True)
class TitleBlockBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)


@dataclass
class ExtractedTitleBlock:
    filename: str
    file_hash: str
    page_count: int
    fields: dict[str, str]
    raw_lines: list[str]
    revision_rows: list[str]
    title_block_text: str
    extraction_ms: float
    warnings: list[str] = field(default_factory=list)
    extraction_method: str = "pypdf"


@dataclass
class FieldComparison:
    field_name: str
    previous_val: str
    current_val: str
    is_match: bool
    category: str
    note: str
    similarity: float


@dataclass
class MatchCandidate:
    prev_index: int
    prev_file: str
    confidence: float
    reason: str


@dataclass
class DrawingComparisonResult:
    new_file: str
    prev_file: str | None
    drawing_no: str
    drawing_title: str
    pair_confidence: float
    pair_method: str
    overall_status: str
    red_count: int
    green_count: int
    ai_risk_score: float
    field_diffs: list[FieldComparison]
    extra_line_diffs: list[tuple[str, str, bool]]
    prev_data: ExtractedTitleBlock | None
    curr_data: ExtractedTitleBlock
    curr_index: int = 0
    prev_index: int | None = None
    match_status: str = "UNPAIRED"
    suggested_prev_index: int | None = None
    suggested_prev_file: str | None = None
    candidate_matches: list[MatchCandidate] = field(default_factory=list)


@lru_cache(maxsize=1)
def _label_model() -> tuple[TfidfVectorizer, np.ndarray, list[str]]:
    corpus = [ph for ps in FIELD_PROTOTYPES.values() for ph in ps]
    labels = [fn for fn, ps in FIELD_PROTOTYPES.items() for _ in ps]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
    return vec, vec.fit_transform(corpus), labels


_IGNORED_HEADER_RE = re.compile(
    r"\b(arch\s+drawing|rfi\s+number|sl\.?\s*no|reference\s+drawings|ceiling\s+legend|key\s*plan|general\s+notes|building\s+tolerances|do\s+not\s+scale|zone\s+\d+)\b",
    re.I,
)
_LABEL_VOCAB = {
    w
    for ps in FIELD_PROTOTYPES.values()
    for ph in ps
    for w in re.findall(r"[a-z0-9]+", ph.lower())
} | {"by", "of", "for", "no", "code", "name", "current", "latest", "main", "lead"}


def classify_label_ml(text: str, threshold: float = 0.65) -> str | None:
    raw = text.strip()
    cleaned = re.sub(r"[:@.\-]+$", "", raw.lower())
    if not cleaned or len(cleaned) > 36 or _IGNORED_HEADER_RE.search(cleaned):
        return None
    words = re.findall(r"[a-z0-9]+", cleaned)
    if not words:
        return None
    if not raw.endswith(":") and any(w not in _LABEL_VOCAB for w in words):
        return None
    vec, mat, labels = _label_model()
    sims = cosine_similarity(vec.transform([cleaned]), mat)[0]
    idx = int(np.argmax(sims))
    return labels[idx] if sims[idx] >= threshold else None


_LABEL_FRAGMENTS = {
    "BY", "CHK", "DATE", "NO", "NO.", "REV", "DESCRIPTION", "SL.NO",
    "KEYPLAN", "KEY PLAN", "ZONE", "YES", "DESIGNER",
    "COLOR", "COLOUR", "LEGEND", "SYMBOL", "SYMBOLS", "NOTE", "NOTES",
}
_REV_INVALID_WORDS = {
    "A0", "A1", "A2", "A3", "A4", "BY", "CHK", "DATE", "REV", "NO", "PLAN",
    "NONE", "TITLE", "SCALE", "SHEET", "STATUS", "DRAWN", "DESIGN", "CHECKED",
}
_NOTE_SENTENCE_RE = re.compile(r"\b(tolerances?|shall\s+be|unless\s+noted|verify\s+on\s+site|all\s+dimensions|do\s+not\s+scale|refer\s+to)\b", re.I)
_FILE_VALUE_RE = re.compile(r"(BIM\s*360://|\\\\|/|\.(?:rvt|dwg|dgn|dxf|pdf|nwd|ifc)\b)", re.I)


def _is_valid_value(field_name: str, val: str) -> bool:
    """Reject obvious false-positive neighbors (e.g. 'Key plan', 'building tolerances.', notes, wrong File)."""
    v = val.strip()
    if not v or _IGNORED_HEADER_RE.search(v):
        return False
    up = v.upper()
    if up in _LABEL_FRAGMENTS:
        return False
    if re.match(r"^\d+\.\s+", v) or "SHALL BE" in up or "SUBMITTED SEPARATELY" in up or _NOTE_SENTENCE_RE.search(v):
        return False
    if field_name == "Drawing No.":
        if up in {"N/A", "NA", "NONE", "PAGE", "SHEET", "DRAWING", "TITLE"} or len(v) > 48 or len(v.split()) > 2:
            return False
        if (m := DRAWING_NO_RE.search(up)) and any(ch.isdigit() for ch in m.group(1)):
            return True
        return (" " not in v and (any(ch.isdigit() for ch in v) or "-" in v or (v.isalnum() and len(v) <= 8)))
    if field_name == "Project No.":
        return any(ch.isdigit() for ch in v) and len(v) <= 20
    if field_name == "Rev":
        return 1 <= len(v) <= 6 and up not in _REV_INVALID_WORDS and " " not in v
    if field_name == "Scale":
        return bool(re.search(r"(1\s*:\s*\d+|AS\s+INDICATED|NTS)", v, re.I))
    if field_name == "File":
        return bool(_FILE_VALUE_RE.search(v)) and len(v) <= 180
    if field_name == "Date":
        return any(ch.isdigit() for ch in v) and len(v) <= 24
    if field_name in {"Project", "Client", "Architect", "Contractors", "Drawing Title"}:
        if v.endswith(".") and sum(1 for w in v.split() if w.islower()) >= 1:
            return False
        return 2 <= len(v) <= 75 and len(v.split()) <= 10
    if field_name in {"Drawn", "Design", "Checked"}:
        return len(v) <= 24
    return True


def _clean_field_value(field_name: str, val: str) -> str:
    """Strip stray neighboring legend/label tokens that occasionally share a cell row."""
    cleaned = " ".join(val.split()).strip(" :|-")
    if field_name == "Drawing Title" and cleaned:
        cleaned = re.sub(r"^(?:COLOR|COLOUR)\s+(?=[A-Z0-9])", "", cleaned, flags=re.I).strip()
    elif field_name == "Drawing No." and " " in cleaned:
        parts = cleaned.split()
        best = max(
            (m.group(1) for p in parts if (m := DRAWING_NO_RE.search(p.upper())) and any(ch.isdigit() for ch in m.group(1))),
            key=len,
            default="",
        )
        if best:
            cleaned = best
    elif field_name == "Rev" and " " in cleaned:
        first = cleaned.split()[0].strip(" .:-")
        if _is_valid_value("Rev", first):
            cleaned = first
    return cleaned


def _extract_tokens(page: Any) -> list[TextToken]:
    box = page.mediabox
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
        tokens.append(TextToken(nx, ny, cleaned))

    page.extract_text(visitor_text=visitor)
    return tokens


def _group_lines(tokens: list[TextToken], y_tol: float = 0.0022) -> list[str]:
    rows: list[list[TextToken]] = []
    for tok in sorted(tokens, key=lambda t: (-t.y, t.x)):
        if not rows or abs(rows[-1][0].y - tok.y) > y_tol:
            rows.append([tok])
        else:
            rows[-1].append(tok)
    return [" ".join(t.text for t in sorted(r, key=lambda t: t.x)).strip() for r in rows if r]


def _join_cell_tokens(tokens: list[TextToken], field_name: str = "") -> str:
    if not tokens:
        return ""
    if field_name == "Drawing No.":
        out = tokens[0].text.strip()
        for nxt in tokens[1:]:
            nt = nxt.text.strip()
            if not nt:
                continue
            if out.endswith("-") or nt.startswith("-") or (re.search(r"-\d+$", out) and re.match(r"^\d+(?:-[A-Z0-9]+)*$", nt, re.I)):
                out += nt
            else:
                out += " " + nt
        return out.strip()
    return " ".join(c.text for c in tokens).strip()


def _in_box(tok: TextToken, box: TitleBlockBox, pad: float = 0.005) -> bool:
    return (box.x1 - pad) <= tok.x <= (box.x2 + pad) and (box.y1 - pad) <= tok.y <= (box.y2 + pad)


def _containing_box(tok: TextToken, boxes: list[TitleBlockBox]) -> TitleBlockBox | None:
    hits = [b for b in boxes if _in_box(tok, b)]
    return min(hits, key=lambda b: b.area) if hits else None


def _nearest_value_unboxed(tok: TextToken, tb_tokens: list[TextToken], field_name: str = "") -> str:
    """Find a label's value to its right, directly below, or directly above without crossing column gaps."""
    def _is_val_tok(c: TextToken) -> bool:
        up = c.text.strip().upper()
        return c is not tok and up not in _LABEL_FRAGMENTS and not _IGNORED_HEADER_RE.search(up) and not classify_label_ml(c.text, 0.72)

    right = sorted(
        [(c.x - tok.x, c) for c in tb_tokens if _is_val_tok(c) and abs(c.y - tok.y) <= 0.006 and 0.008 <= (c.x - tok.x) <= 0.22],
        key=lambda i: i[0],
    )
    if right:
        chosen = [right[0][1]]
        for _, nxt in right[1:]:
            est_end = chosen[-1].x + min(0.12, len(chosen[-1].text) * 0.0032)
            gap_limit = 0.032 if field_name == "Drawing No." else 0.025
            if nxt.x - chosen[-1].x <= gap_limit or (field_name == "Drawing No." and nxt.x - est_end <= 0.015):
                chosen.append(nxt)
            else:
                break
        return _join_cell_tokens(chosen, field_name)

    max_dy = 0.11 if field_name == "Rev" else 0.055
    max_dx = 0.085 if field_name == "Rev" else 0.055
    below = [
        (tok.y - c.y + abs(c.x - tok.x) * 0.5, c)
        for c in tb_tokens
        if _is_val_tok(c) and abs(c.x - tok.x) <= max_dx and 0.004 <= (tok.y - c.y) <= max_dy
        and not any(o is not tok and o is not c and abs(o.x - tok.x) <= max_dx and c.y < o.y < tok.y and classify_label_ml(o.text, 0.72) for o in tb_tokens)
    ]
    if below:
        below.sort(key=lambda i: i[0])
        anchor = below[0][1]
        if field_name == "Rev":
            rev_cands = [c for _, c in below if abs(c.x - anchor.x) <= 0.025 and _is_valid_value("Rev", c.text)]
            if rev_cands:
                anchor = min(rev_cands, key=lambda c: c.y)
        row_pool = [
            c for c in tb_tokens
            if _is_val_tok(c) and abs(c.y - anchor.y) <= 0.005
            and (field_name == "Drawing No." or abs(c.x - tok.x) <= max_dx)
        ]
        row_toks = sorted(row_pool, key=lambda c: c.x)
        anchor_i = row_toks.index(anchor)
        left_keep, right_keep = [anchor], []
        cur = anchor
        for idx in range(anchor_i - 1, -1, -1):
            cand = row_toks[idx]
            if anchor.x >= tok.x - 0.012 and cand.x < tok.x - 0.012:
                break
            est_cand_end = cand.x + min(0.12, len(cand.text) * 0.0032)
            if cur.x - cand.x <= 0.022 or (field_name == "Drawing No." and cur.x - est_cand_end <= 0.015):
                left_keep.insert(0, cand)
                cur = cand
            else:
                break
        cur = anchor
        for idx in range(anchor_i + 1, len(row_toks)):
            cand = row_toks[idx]
            est_cur_end = cur.x + min(0.12, len(cur.text) * 0.0032)
            if cand.x - cur.x <= 0.022 or (field_name == "Drawing No." and cand.x - est_cur_end <= 0.015):
                right_keep.append(cand)
                cur = cand
            else:
                break
        joined = _join_cell_tokens(left_keep + right_keep, field_name)
        if field_name == "Drawing No." and (joined.endswith("-") or re.search(r"-\d{1,2}$", joined)):
            wrap = sorted(
                [
                    (anchor.y - c.y, c) for c in tb_tokens
                    if _is_val_tok(c) and 0.004 <= (anchor.y - c.y) <= 0.022
                    and abs(c.x - anchor.x) <= 0.035 and re.fullmatch(r"[A-Z0-9]+(?:-[A-Z0-9]+)*", c.text.strip(), re.I)
                ],
                key=lambda item: item[0],
            )
            if wrap:
                joined = _join_cell_tokens(left_keep + right_keep + [wrap[0][1]], field_name)
        return joined

    above = [
        (c.y - tok.y + abs(c.x - tok.x) * 0.5, c)
        for c in tb_tokens
        if _is_val_tok(c) and abs(c.x - tok.x) <= max_dx and 0.004 <= (c.y - tok.y) <= (0.11 if field_name == "Rev" else 0.055)
        and not any(o is not tok and o is not c and abs(o.x - tok.x) <= max_dx and tok.y < o.y < c.y and classify_label_ml(o.text, 0.72) for o in tb_tokens)
    ]
    if above:
        above.sort(key=lambda i: i[0])
        anchor = above[0][1]
        if field_name == "Rev":
            rev_cands = [c for _, c in above if abs(c.x - anchor.x) <= 0.025 and _is_valid_value("Rev", c.text)]
            if rev_cands:
                anchor = max(rev_cands, key=lambda c: c.y)
        return anchor.text.strip()

    return ""


def _nearest_value(
    tok: TextToken,
    tb_tokens: list[TextToken],
    field_name: str = "",
    boxes: list[TitleBlockBox] | None = None,
) -> str:
    """Resolve a label's value strictly inside its OpenCV grid cell when detected, preventing cross-border bleed."""
    if boxes:
        tok_box = _containing_box(tok, boxes)
        if tok_box is not None:
            same_toks = [c for c in tb_tokens if c is not tok and _in_box(c, tok_box)]
            val = _nearest_value_unboxed(tok, [tok] + same_toks, field_name)
            if val:
                return val

            # If the label cell holds only the label (no other tokens), check at most one adjacent value box
            non_label_in_box = [
                c for c in same_toks
                if c.text.strip().upper() not in _LABEL_FRAGMENTS and not classify_label_ml(c.text, 0.72)
            ]
            if not non_label_in_box:
                adj_candidates = [
                    b for b in boxes
                    if b is not tok_box
                    and (
                        # Directly right sharing vertical overlap
                        (0 <= b.x1 - tok_box.x2 <= 0.015 and min(b.y2, tok_box.y2) - max(b.y1, tok_box.y1) >= 0.008)
                        # Directly below sharing horizontal overlap
                        or (0 <= tok_box.y1 - b.y2 <= 0.015 and min(b.x2, tok_box.x2) - max(b.x1, tok_box.x1) >= 0.015)
                    )
                ]
                for adj in sorted(adj_candidates, key=lambda b: (abs(b.x1 - tok_box.x1) + abs(tok_box.y1 - b.y2))):
                    adj_toks = [c for c in tb_tokens if _in_box(c, adj)]
                    if not adj_toks:
                        continue
                    if any(_IGNORED_HEADER_RE.search(c.text) or classify_label_ml(c.text, 0.72) for c in adj_toks):
                        continue
                    adj_lines = _group_lines(adj_toks)
                    joined = _join_cell_tokens(sorted(adj_toks, key=lambda c: (-c.y, c.x)), field_name) if field_name == "Drawing No." else " ".join(adj_lines).strip()
                    if joined:
                        return joined
            return ""

    return _nearest_value_unboxed(tok, tb_tokens, field_name)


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
        def _rev_row_key(row: str) -> tuple[tuple[int, int, int], tuple[str, int], str]:
            m_row = REV_LINE_RE.match(row)
            dt_key = (0, 0, 0)
            rv_key = ("", 0)
            if m_row:
                ds = m_row.group("date")
                if dm := re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$", ds):
                    dt_key = (int(dm.group(1)), int(dm.group(2)), int(dm.group(3)))
                elif dm := re.match(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$", ds):
                    yr = int(dm.group(3))
                    dt_key = (yr + 2000 if yr < 100 else yr, int(dm.group(2)), int(dm.group(1)))
                pr = _parse_rev(m_row.group("rev"))
                if pr:
                    rv_key = pr
            return (dt_key, rv_key, row)

        latest = sorted(set(rev_rows), key=_rev_row_key)[-1]
        fields["Latest Revision Entry"] = latest
        m = REV_LINE_RE.match(latest)
        if m:
            fields["Rev"], fields["Status"], rev_chk = m.group("rev"), m.group("desc").title(), m.group("chk") or ""

    # Check bottom-right tokens first so Title Block fields beat higher Reference/Keyplan tables
    ordered_tb = sorted(tb_tokens, key=lambda t: (t.y, -t.x))

    for tok in ordered_tb:
        if not tok.text.lower().startswith("bim 360://"):
            for fn, pat in INLINE_LABEL_PATS:
                if not fields[fn] and (m := pat.match(tok.text.strip())):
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
        # Upgrade partial/truncated Drawing No. if a complete DRAWING_NO_RE code starts with it on the same lines
        cur_up = fields["Drawing No."].upper()
        for ln in reversed(tb_lines + all_lines):
            if "BIM 360://" in ln.upper():
                continue
            for m in DRAWING_NO_RE.finditer(ln.upper()):
                full_code = m.group(1)
                if len(full_code) > len(cur_up) and full_code.startswith(cur_up) and any(ch.isdigit() for ch in full_code):
                    fields["Drawing No."] = full_code
                    cur_up = full_code
                    break
    if not fields["Drawing No."]:
        dwg_cand = next(
            (
                m.group(1)
                for ln in reversed(tb_lines)
                if "BIM 360://" not in ln.upper()
                and (m := DRAWING_NO_RE.search(ln.upper()))
                and any(ch.isdigit() for ch in m.group(1))
            ),
            "",
        )
        if not dwg_cand and (fm := DRAWING_NO_RE.search(filename.upper())) and any(ch.isdigit() for ch in fm.group(1)):
            dwg_cand = fm.group(1)
        fields["Drawing No."] = dwg_cand
    if not fields["Rev"]:
        for ln in reversed(tb_lines):
            if rm := re.search(r"\bREV(?:ISION)?[\s.:#-]+([A-Z0-9]{1,3}(?:-[A-Z0-9]{1,2})?)\b", ln, re.I):
                cand = rm.group(1).strip()
                if _is_valid_value("Rev", cand):
                    fields["Rev"] = cand
                    break
    if not fields["File"] and (fm := re.search(r"(BIM\s*360://[^\n]+|[^\s]+\.(?:rvt|dwg|dgn))", tb_blob, re.I)):
        fields["File"] = fm.group(1).strip()
    if not fields["Project No."]:
        fields["Project No."] = next((pm.group(1) for ln in tb_lines if fields["Drawing No."] not in ln and (pm := re.search(r"\b([A-Z]{1,4}\d{3,6}|PRJ-\d{3,6})\b", ln))), "")
    if not fields["Scale"] and (sm := re.search(r"\b(SCALE\s*1\s*:\s*\d+|1\s*:\s*\d+|AS\s+INDICATED|NTS)\b", tb_blob, re.I)):
        fields["Scale"] = sm.group(1)
    if not fields["Checked"] and rev_chk and not any(classify_label_ml(t.text, 0.75) == "Checked" for t in tb_tokens):
        fields["Checked"] = rev_chk
    return fields, tb_lines, rev_rows


_WINRT_RENDER_PS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like 'IAsyncOperation*' })[0]
$asTaskAction = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and -not $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' })[0]
function Await($WinRtTask, $ResultType) {
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
$null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType=WindowsRuntime]
$null = [Windows.Data.Pdf.PdfPageRenderOptions, Windows.Data.Pdf, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]

$b64 = [Console]::In.ReadToEnd().Trim()
$bytes = [Convert]::FromBase64String($b64)
$ms = New-Object System.IO.MemoryStream(,$bytes)
$ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($ms)
$pdf = Await ([Windows.Data.Pdf.PdfDocument]::LoadFromStreamAsync($ras)) ([Windows.Data.Pdf.PdfDocument])
if ($pdf.PageCount -eq 0) { exit 0 }
$page = $pdf.GetPage(0)
$stream = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
$opts = New-Object Windows.Data.Pdf.PdfPageRenderOptions
$opts.DestinationWidth = [uint32]2800
$asTaskAction.Invoke($null, @($page.RenderToStreamAsync($stream, $opts))).Wait(-1) | Out-Null
$stream.Seek(0)
$outMs = New-Object System.IO.MemoryStream
[System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream).CopyTo($outMs)
[Convert]::ToBase64String($outMs.ToArray())
"""

_WINRT_OCR_IMG_PS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like 'IAsyncOperation*' })[0]
function Await($WinRtTask, $ResultType) {
    $netTask = $asTaskGeneric.MakeGenericMethod($ResultType).Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    $netTask.Result
}
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]

$b64 = [Console]::In.ReadToEnd().Trim()
if (-not $b64) { '{"words":[]}'; exit 0 }
$bytes = [Convert]::FromBase64String($b64)
$ms = New-Object System.IO.MemoryStream(,$bytes)
$ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($ms)
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ras)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $ocr) { '{"words":[]}'; exit 0 }
$res = Await ($ocr.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
$w = [double]$bitmap.PixelWidth
$h = [double]$bitmap.PixelHeight
$words = @()
foreach ($ln in $res.Lines) {
    foreach ($wd in $ln.Words) {
        $words += @{
            x = [math]::Round($wd.BoundingRect.X / $w, 4)
            xr = [math]::Round(($wd.BoundingRect.X + $wd.BoundingRect.Width) / $w, 4)
            y = [math]::Round(1.0 - (($wd.BoundingRect.Y + $wd.BoundingRect.Height * 0.5) / $h), 4)
            px = [double]$wd.BoundingRect.X
            pxr = [double]($wd.BoundingRect.X + $wd.BoundingRect.Width)
            py = [double]($wd.BoundingRect.Y + $wd.BoundingRect.Height * 0.5)
            text = $wd.Text
        }
    }
}
@{ width = $w; height = $h; words = $words } | ConvertTo-Json -Depth 3 -Compress
"""


def _render_pdf_to_bgr(file_bytes: bytes) -> np.ndarray | None:
    """Render PDF page 0 to an OpenCV BGR image."""
    if not file_bytes:
        return None
    if os.name == "nt":
        try:
            enc = base64.b64encode(_WINRT_RENDER_PS.encode("utf-16le")).decode("ascii")
            b64_pdf = base64.b64encode(file_bytes).decode("ascii")
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-EncodedCommand", enc],
                input=b64_pdf,
                text=True,
                capture_output=True,
                timeout=30,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                png_bytes = base64.b64decode(proc.stdout.strip())
                arr = np.frombuffer(png_bytes, np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is not None:
                    return bgr
        except Exception:
            pass
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=file_bytes, filetype="pdf")
        if len(doc) > 0:
            pix = doc[0].get_pixmap(dpi=220)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if pix.n == 3 else cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
    except Exception:
        pass
    return None


def _detect_tb_boxes(bgr: np.ndarray) -> list[TitleBlockBox]:
    """Use OpenCV morphological line detection to extract rectangular Title Block cell boxes."""
    if bgr is None or bgr.size == 0:
        return []
    ih, iw = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, iw // 60), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, ih // 50)))
    h_lines = cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3)))
    v_lines = cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7)))
    grid = cv2.bitwise_or(h_lines, v_lines)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(grid))

    boxes: list[TitleBlockBox] = []
    for i in range(1, num_labels):
        cx, cy, cw, ch, area = stats[i]
        if (0.022 * iw <= cw <= 0.55 * iw) and (0.012 * ih <= ch <= 0.40 * ih) and (area >= 0.0003 * iw * ih):
            x1, x2 = cx / iw, (cx + cw) / iw
            y1, y2 = 1.0 - (cy + ch) / ih, 1.0 - cy / ih
            boxes.append(TitleBlockBox(x1, y1, x2, y2))
    return boxes


def _enhance_bgr_for_ocr(bgr: np.ndarray, upscale: float = 1.0, pad: int = 0) -> np.ndarray:
    """OpenCV contrast normalization, upscaling, and border padding for sharp OCR."""
    if upscale > 1.0:
        bgr = cv2.resize(bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    out = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    if pad > 0:
        out = cv2.copyMakeBorder(out, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return out


def _ocr_bgr_words(bgr: np.ndarray) -> list[dict[str, Any]]:
    """Run WinRT (or Tesseract) OCR on an OpenCV BGR image."""
    if bgr is None or bgr.size == 0:
        return []
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return []
    if os.name == "nt":
        try:
            enc = base64.b64encode(_WINRT_OCR_IMG_PS.encode("utf-16le")).decode("ascii")
            b64_png = base64.b64encode(buf.tobytes()).decode("ascii")
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-EncodedCommand", enc],
                input=b64_png,
                text=True,
                capture_output=True,
                timeout=30,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                payload = json.loads(proc.stdout.strip())
                return payload.get("words") or []
        except Exception:
            pass
    try:
        import pytesseract  # type: ignore
        from PIL import Image

        ih, iw = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(Image.fromarray(rgb), output_type=pytesseract.Output.DICT)
        words = []
        for idx, txt in enumerate(data.get("text", [])):
            t = (txt or "").strip()
            if not t:
                continue
            x, y, w, h = data["left"][idx], data["top"][idx], data["width"][idx], data["height"][idx]
            words.append({
                "x": x / max(iw, 1),
                "xr": (x + w) / max(iw, 1),
                "y": 1.0 - ((y + h * 0.5) / max(ih, 1)),
                "px": float(x),
                "pxr": float(x + w),
                "py": float(y + h * 0.5),
                "text": t,
            })
        return words
    except Exception:
        return []


def _cluster_ocr_words(words: list[dict[str, Any]]) -> list[TextToken]:
    """Group OCR word bounding boxes into cell-level TextTokens matching pypdf coordinates."""
    if not words:
        return []
    rows: list[list[dict[str, Any]]] = []
    for wd in sorted(words, key=lambda w: (-float(w["y"]), float(w["x"]))):
        if not rows or abs(float(rows[-1][0]["y"]) - float(wd["y"])) > 0.008:
            rows.append([wd])
        else:
            rows[-1].append(wd)

    tokens: list[TextToken] = []
    for row in rows:
        row.sort(key=lambda w: float(w["x"]))
        buf_x, buf_xr, buf_y, parts = float(row[0]["x"]), float(row[0].get("xr", row[0]["x"])), float(row[0]["y"]), [str(row[0]["text"])]
        for wd in row[1:]:
            wx, wxr, wtxt = float(wd["x"]), float(wd.get("xr", wd["x"])), str(wd["text"])
            gap = wx - buf_xr
            if gap <= 0.018:
                if gap <= 0.004 and (wtxt.startswith(("-", ":", ".")) or parts[-1].endswith(("-", ":", "/"))):
                    parts[-1] += wtxt
                else:
                    parts.append(wtxt)
                buf_xr = max(buf_xr, wxr)
            else:
                txt = " ".join(parts).strip()
                if txt:
                    tokens.append(TextToken(buf_x, buf_y, txt))
                buf_x, buf_xr, buf_y, parts = wx, wxr, float(wd["y"]), [wtxt]
        txt = " ".join(parts).strip()
        if txt:
            tokens.append(TextToken(buf_x, buf_y, txt))
    return tokens


def _hybrid_enrich_title_block(
    bgr: np.ndarray,
    boxes: list[TitleBlockBox],
    tokens: list[TextToken],
) -> tuple[list[TextToken], bool]:
    """Run batched OpenCV cell-crop OCR on empty title-block boxes (e.g. raster Client/Architect logos)."""
    if bgr is None or not boxes:
        return tokens, False
    ih, iw = bgr.shape[:2]
    tb_boxes = [
        b for b in boxes
        if b.x2 >= 0.55 and b.y1 <= 0.65 and (b.x2 - b.x1) <= 0.42 and (b.y2 - b.y1) <= 0.22
    ]
    if not tb_boxes:
        return tokens, False

    target_boxes: list[TitleBlockBox] = []
    for b in tb_boxes:
        inside = [t for t in tokens if _in_box(t, b, pad=0.002)]
        if any(_IGNORED_HEADER_RE.search(t.text) for t in inside):
            continue
        non_lbl = [
            t for t in inside
            if t.text.strip().upper() not in _LABEL_FRAGMENTS and not classify_label_ml(t.text, 0.72)
        ]
        # Empty cell OR cell containing only a label (meaning the value/logo inside is rasterized)
        if not non_lbl:
            target_boxes.append(b)
    target_boxes = sorted(target_boxes, key=lambda b: (b.y1, -b.x1))[:10]
    if not target_boxes:
        return tokens, False

    scale, pad = 2.5, 16
    strips: list[tuple[int, int, int, int, TitleBlockBox, np.ndarray]] = []
    max_w = 0
    cur_y = 0
    gap_y = 24
    for b in target_boxes:
        px1 = max(0, int(b.x1 * iw) + 3)
        px2 = min(iw, int(b.x2 * iw) - 3)
        py1 = max(0, int((1.0 - b.y2) * ih) + 3)
        py2 = min(ih, int((1.0 - b.y1) * ih) - 3)
        if px2 - px1 < 20 or py2 - py1 < 12:
            continue
        crop = _enhance_bgr_for_ocr(bgr[py1:py2, px1:px2], upscale=scale, pad=pad)
        ch, cw = crop.shape[:2]
        strips.append((cur_y, cur_y + ch, cw, ch, b, crop))
        max_w = max(max_w, cw)
        cur_y += ch + gap_y

    if not strips:
        return tokens, False

    canvas = np.full((cur_y, max_w, 3), 255, dtype=np.uint8)
    for y_start, y_end, cw, _ch, _b, crop in strips:
        canvas[y_start:y_end, :cw] = crop

    words = _ocr_bgr_words(canvas)
    if not words:
        return tokens, False

    recovered_words: list[dict[str, Any]] = []
    for wd in words:
        py = float(wd.get("py", 0.0))
        px = float(wd.get("px", 0.0))
        pxr = float(wd.get("pxr", px))
        for y_start, y_end, cw, ch, b, _crop in strips:
            if y_start <= py <= y_end:
                inner_w = max(1.0, cw - 2 * pad)
                inner_h = max(1.0, ch - 2 * pad)
                rel_x = max(0.0, min(1.0, (px - pad) / inner_w))
                rel_xr = max(rel_x, min(1.0, (pxr - pad) / inner_w))
                rel_y = max(0.0, min(1.0, (py - y_start - pad) / inner_h))
                recovered_words.append({
                    "x": b.x1 + rel_x * (b.x2 - b.x1),
                    "xr": b.x1 + rel_xr * (b.x2 - b.x1),
                    "y": b.y2 - rel_y * (b.y2 - b.y1),
                    "text": wd["text"],
                })
                break

    new_tokens = _cluster_ocr_words(recovered_words)
    if not new_tokens:
        return tokens, False

    merged = list(tokens)
    for nt in new_tokens:
        if not any(abs(t.x - nt.x) <= 0.015 and abs(t.y - nt.y) <= 0.010 and t.text.lower() == nt.text.lower() for t in merged):
            merged.append(nt)
    return merged, True


def _ocr_extract_tokens(file_bytes: bytes, bgr: np.ndarray | None = None) -> tuple[list[TextToken], str, np.ndarray | None]:
    """Convert non-digital PDF page into positioned TextTokens via OpenCV preprocessing + OCR."""
    if not file_bytes:
        return [], "None", bgr
    if bgr is None:
        bgr = _render_pdf_to_bgr(file_bytes)
    if bgr is None:
        return [], "None", None
    enhanced = _enhance_bgr_for_ocr(bgr, upscale=1.5 if bgr.shape[1] < 3200 else 1.0)
    words = _ocr_bgr_words(enhanced)
    tokens = _cluster_ocr_words(words)
    method = "OpenCV + WinRT OCR" if os.name == "nt" else "OpenCV + Tesseract OCR"
    return (tokens, method, bgr) if tokens else ([], "None", bgr)


def _has_embedded_text(tokens: list[TextToken], page_text: str) -> bool:
    return len(tokens) >= 3 or len(page_text.strip()) >= 15


def extract_drawing_cached(filename: str, file_bytes: bytes) -> ExtractedTitleBlock:
    file_bytes = file_bytes or b""
    fhash = sha256(file_bytes).hexdigest()[:16]
    with _LOCK:
        if (filename, fhash) in _CACHE:
            return _CACHE[(filename, fhash)]

    t0, warnings, extraction_method = time.perf_counter(), [], "pypdf + OpenCV Grid"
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

            if not _has_embedded_text(tokens, plain_text):
                ocr_tokens, ocr_method, bgr = _ocr_extract_tokens(file_bytes, bgr=bgr)
                if ocr_tokens:
                    tokens = ocr_tokens
                    extraction_method = ocr_method
                elif plain_text.strip():
                    all_lines = [ln.strip() for ln in plain_text.splitlines() if ln.strip()]
                    tokens = [TextToken(0.85, 0.15, ln) for ln in all_lines[-40:]]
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
                if len(strict_tb) >= 6:
                    fields, tb_lines, rev_rows = _parse_title_block(strict_tb, all_lines, filename, boxes=boxes)
                    if any(not fields[k] for k in ("Drawing No.", "Drawing Title", "Rev", "Project", "Project No.", "Client", "Architect", "Contractors")) and len(wide_tb) > len(strict_tb):
                        fields, wide_lines, wide_revs = _parse_title_block(wide_tb, all_lines, filename, seed_fields=fields, boxes=boxes)
                        tb_lines = wide_lines if len(wide_lines) >= len(tb_lines) else tb_lines
                        rev_rows = rev_rows or wide_revs
                else:
                    fields, tb_lines, rev_rows = _parse_title_block(wide_tb, all_lines, filename, boxes=boxes)

                # Backfill missing fields from upper-right strip or bottom strip (never pull parties from main viewport)
                if any(not fields[k] for k in ("Rev", "Drawing No.", "Client", "Architect", "Contractors", "Project")):
                    for region in (
                        [t for t in tokens if t.x >= 0.72],
                        [t for t in tokens if t.y <= 0.32],
                    ):
                        if any(not fields[k] for k in ("Rev", "Drawing No.", "Client", "Architect", "Contractors", "Project")):
                            fields, _, reg_revs = _parse_title_block(region, all_lines, filename, seed_fields=fields, boxes=boxes)
                            rev_rows = rev_rows or reg_revs
                if not fields["Rev"] or not fields["Drawing No."]:
                    rev_only = _parse_title_block(tokens, all_lines, filename, seed_fields=fields, boxes=boxes)[0]
                    fields["Rev"] = fields["Rev"] or rev_only["Rev"]
                    fields["Drawing No."] = fields["Drawing No."] or rev_only["Drawing No."]
            elif plain_text.strip():
                all_lines = [ln.strip() for ln in plain_text.splitlines() if ln.strip()]
                fields, tb_lines, rev_rows = _parse_title_block([TextToken(0.85, 0.15, ln) for ln in all_lines[-40:]], all_lines, filename, boxes=boxes)
            else:
                fields, tb_lines, rev_rows = {k: "" for k in CANONICAL_FIELDS}, [], []
    except Exception as exc:
        page_count, fields, tb_lines, rev_rows, extraction_method = 0, {k: "" for k in CANONICAL_FIELDS}, [], [], "None"
        warnings.append(f"PDF parse error: {exc}")

    res = ExtractedTitleBlock(
        filename, fhash, page_count, fields, tb_lines, rev_rows,
        " | ".join(tb_lines), round((time.perf_counter() - t0) * 1000, 1),
        warnings, extraction_method=extraction_method,
    )
    with _LOCK:
        _CACHE[(filename, fhash)] = res
    return res


MANDATORY_FIELDS = {"Drawing No.", "Drawing Title", "Rev"}
_REV_TAG_RE = re.compile(
    r"(?:[\s._\-]+(?:rev|r|v|ver|issue|copy|new|prev|old|baseline|current|final|approved)[\s._\-]*[a-z0-9]{0,4}|\s*\(\d+\))$",
    re.I,
)
_CANDIDATE_MIN_SCORE = 52.0
_AUTO_MATCH_MIN_SCORE = 78.0
_AMBIGUITY_MARGIN = 6.0


def _norm_code(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", val.upper())


def _clean_stem(filename: str) -> str:
    return Path(filename).stem.strip().lower()


def _strip_rev_suffix(stem: str) -> str:
    cur = stem
    for _ in range(3):
        nxt = _REV_TAG_RE.sub("", cur).strip(" ._-")
        if not nxt or nxt == cur:
            break
        cur = nxt
    return cur


def _filename_match_score(prev_name: str, curr_name: str) -> float:
    ps, cs = _clean_stem(prev_name), _clean_stem(curr_name)
    if not ps or not cs:
        return 0.0
    if ps == cs:
        return 100.0
    pb, cb = _strip_rev_suffix(ps), _strip_rev_suffix(cs)
    if pb and pb == cb:
        return 96.0
    if not ps[-1].isdigit() and cs.startswith(ps) and re.fullmatch(r"[_\-\s]?\d{1,2}[a-z]?", cs[len(ps):]):
        return 94.0
    if not cs[-1].isdigit() and ps.startswith(cs) and re.fullmatch(r"[_\-\s]?\d{1,2}[a-z]?", ps[len(cs):]):
        return 92.0
    if pb and cb:
        if not pb[-1].isdigit() and cb.startswith(pb) and re.fullmatch(r"[_\-\s]?\d{1,2}[a-z]?", cb[len(pb):]):
            return 92.0
        if not cb[-1].isdigit() and pb.startswith(cb) and re.fullmatch(r"[_\-\s]?\d{1,2}[a-z]?", pb[len(cb):]):
            return 90.0
    pb_tok, cb_tok = re.sub(r"[_\-]+", " ", pb), re.sub(r"[_\-]+", " ", cb)
    return 0.5 * fuzz.ratio(pb, cb) + 0.5 * fuzz.token_sort_ratio(pb_tok, cb_tok)


def _compute_tfidf_sims(prev_docs: list[ExtractedTitleBlock], curr_docs: list[ExtractedTitleBlock]) -> np.ndarray | None:
    if not prev_docs or not curr_docs:
        return None
    corpus = [f"{_clean_stem(d.filename)} {d.title_block_text}".strip() for d in prev_docs + curr_docs]
    if not any(corpus):
        return None
    for kwargs in (
        {"ngram_range": (1, 2), "min_df": 1},
        {"analyzer": "char_wb", "ngram_range": (2, 4), "min_df": 1},
    ):
        try:
            mat = TfidfVectorizer(**kwargs).fit_transform(corpus)
            return cosine_similarity(mat[len(prev_docs):], mat[:len(prev_docs)])
        except ValueError:
            continue
    return None


def _score_pair(prev: ExtractedTitleBlock, curr: ExtractedTitleBlock, tfidf_sim: float) -> tuple[float, str, bool]:
    pc = _norm_code(prev.fields.get("Drawing No.", ""))
    cc = _norm_code(curr.fields.get("Drawing No.", ""))
    pt = prev.fields.get("Drawing Title", "").strip().lower()
    ct = curr.fields.get("Drawing Title", "").strip().lower()
    f_sim = _filename_match_score(prev.filename, curr.filename)
    t_sim = fuzz.token_sort_ratio(pt, ct) if (pt and ct) else 0.0

    # Penalize conflicting Project No. when both are present
    pp_no = _norm_code(prev.fields.get("Project No.", ""))
    cp_no = _norm_code(curr.fields.get("Project No.", ""))
    proj_penalty = 15.0 if (pp_no and cp_no and pp_no != cp_no) else 0.0

    if pc and cc:
        if pc == cc:
            tie_bonus = 0.05 * (0.5 * f_sim + 0.5 * (t_sim if (pt and ct) else tfidf_sim))
            return min(100.0, round(95.0 + tie_bonus, 1)), "Exact Drawing No.", False

        c_sim = fuzz.ratio(pc, cc)
        code_rev_ext = (
            (not pc[-1].isdigit() and cc.startswith(pc) and cc[len(pc):].isdigit())
            or (not cc[-1].isdigit() and pc.startswith(cc) and pc[len(cc):].isdigit())
        )
        strong_alt = (t_sim >= 80.0 and f_sim >= 75.0) or (c_sim >= 80.0 and (t_sim >= 75.0 or f_sim >= 80.0)) or code_rev_ext
        if not strong_alt:
            return 0.0, "Drawing No. Mismatch", True

        score = max(0.0, min(74.0, 0.35 * c_sim + 0.35 * (t_sim if (pt and ct) else f_sim) + 0.30 * f_sim - proj_penalty))
        return round(score, 1), "Drawing No. Differs — Verify Title/File", False

    if pt and ct:
        score = 0.45 * t_sim + 0.40 * f_sim + 0.15 * tfidf_sim - proj_penalty
        method = "Title + Filename Match"
    else:
        score = 0.70 * f_sim + 0.30 * tfidf_sim - proj_penalty
        method = "Filename + Content Match"

    return round(max(0.0, min(95.0, score)), 1), method, False


@dataclass
class _PairDecision:
    curr_index: int
    prev_index: int | None
    confidence: float
    method: str
    match_status: str  # "AUTO_MATCHED" | "NEEDS_CONFIRMATION" | "UNPAIRED"
    candidates: list[MatchCandidate]


def _pair_one_to_one(prev_docs: list[ExtractedTitleBlock], curr_docs: list[ExtractedTitleBlock]) -> list[_PairDecision]:
    n_curr, n_prev = len(curr_docs), len(prev_docs)
    if not n_curr:
        return []
    if not n_prev:
        return [_PairDecision(i, None, 0.0, "No Baseline Uploaded", "UNPAIRED", []) for i in range(n_curr)]

    sims = _compute_tfidf_sims(prev_docs, curr_docs)
    scores = np.zeros((n_curr, n_prev), dtype=float)
    methods: list[list[str]] = [[""] * n_prev for _ in range(n_curr)]
    disq = np.zeros((n_curr, n_prev), dtype=bool)

    for i, curr in enumerate(curr_docs):
        for j, prev in enumerate(prev_docs):
            tsim = float(sims[i, j] * 100.0) if sims is not None else 0.0
            sc, meth, is_disq = _score_pair(prev, curr, tsim)
            scores[i, j] = sc
            methods[i][j] = meth
            disq[i, j] = is_disq

    # Build N x (M + N) bipartite assignment matrix so each prev_doc maps to at most one curr_doc
    cost = np.full((n_curr, n_prev + n_curr), 1e6, dtype=float)
    for i in range(n_curr):
        cost[i, n_prev + i] = 0.0
        for j in range(n_prev):
            if not disq[i, j] and scores[i, j] >= _CANDIDATE_MIN_SCORE:
                cost[i, j] = -(scores[i, j] - _CANDIDATE_MIN_SCORE + 1.0)

    row_ind, col_ind = linear_sum_assignment(cost)
    assigned: dict[int, int | None] = {
        int(r): (int(c) if c < n_prev else None)
        for r, c in zip(row_ind, col_ind)
    }

    prev_code_counts: dict[str, int] = {}
    for p in prev_docs:
        pc = _norm_code(p.fields.get("Drawing No.", ""))
        if pc:
            prev_code_counts[pc] = prev_code_counts.get(pc, 0) + 1
    curr_code_counts: dict[str, int] = {}
    for c in curr_docs:
        cc = _norm_code(c.fields.get("Drawing No.", ""))
        if cc:
            curr_code_counts[cc] = curr_code_counts.get(cc, 0) + 1

    decisions: list[_PairDecision] = []
    for i in range(n_curr):
        cand_list = sorted(
            [
                MatchCandidate(j, prev_docs[j].filename, round(float(scores[i, j]), 1), methods[i][j])
                for j in range(n_prev)
                if not disq[i, j] and scores[i, j] >= 40.0
            ],
            key=lambda c: -c.confidence,
        )[:5]

        j = assigned.get(i)
        if j is None:
            decisions.append(_PairDecision(i, None, 0.0, "No Confident Baseline Match", "UNPAIRED", cand_list))
            continue

        best_sc = round(float(scores[i, j]), 1)
        meth = methods[i][j]
        pc = _norm_code(prev_docs[j].fields.get("Drawing No.", ""))
        cc = _norm_code(curr_docs[i].fields.get("Drawing No.", ""))
        unique_exact_code = bool(pc and cc and pc == cc and prev_code_counts.get(pc, 0) == 1 and curr_code_counts.get(cc, 0) == 1)

        if unique_exact_code:
            decisions.append(_PairDecision(i, j, best_sc, meth, "AUTO_MATCHED", cand_list))
            continue

        row_ambiguous = any(
            j2 != j and not disq[i, j2] and scores[i, j2] >= _CANDIDATE_MIN_SCORE and (best_sc - scores[i, j2]) < _AMBIGUITY_MARGIN
            for j2 in range(n_prev)
        )
        col_ambiguous = any(
            i2 != i and not disq[i2, j] and scores[i2, j] >= _CANDIDATE_MIN_SCORE and (best_sc - scores[i2, j]) < _AMBIGUITY_MARGIN
            for i2 in range(n_curr)
        )
        duplicate_code = bool(pc and cc and pc == cc and (prev_code_counts.get(pc, 0) > 1 or curr_code_counts.get(cc, 0) > 1))

        if best_sc >= _AUTO_MATCH_MIN_SCORE and not row_ambiguous and not col_ambiguous and not duplicate_code:
            decisions.append(_PairDecision(i, j, best_sc, meth, "AUTO_MATCHED", cand_list))
        else:
            reason = meth
            if duplicate_code:
                reason = "Duplicate Drawing No. — Confirm Pair"
            elif row_ambiguous or col_ambiguous:
                reason = f"Ambiguous Match ({meth}) — Confirm Pair"
            decisions.append(_PairDecision(i, j, best_sc, reason, "NEEDS_CONFIRMATION", cand_list))

    return decisions


def pair_batches_ml(prev_docs: list[ExtractedTitleBlock], curr_docs: list[ExtractedTitleBlock]) -> list[tuple[ExtractedTitleBlock, ExtractedTitleBlock | None, float, str]]:
    decisions = _pair_one_to_one(prev_docs, curr_docs)
    return [
        (
            curr_docs[d.curr_index],
            prev_docs[d.prev_index] if (d.prev_index is not None and d.match_status == "AUTO_MATCHED") else None,
            d.confidence,
            d.method,
        )
        for d in decisions
    ]


def _parse_rev(val: str) -> tuple[str, int] | None:
    v = val.strip().upper()
    if not v:
        return None
    if v.isdigit():
        return ("", int(v))
    if len(v) == 1 and v.isalpha():
        return ("ALPHA", ord(v) - ord("A") + 1)
    if m := re.fullmatch(r"([A-Z]{1,3})[-_]?0*(\d+)", v):
        return (m.group(1), int(m.group(2)))
    return None


def _compare_field(fn: str, pval: str, cval: str, same_file: bool, req_inc: bool) -> FieldComparison:
    sim = round(SequenceMatcher(None, pval.lower(), cval.lower()).ratio() * 100.0, 1)
    if fn in {"Rev", "Latest Revision Entry"}:
        if not cval:
            return FieldComparison(fn, pval or "—", "— (Blank)", False, "Missing", f"{fn} missing", 0.0)
        same_rev = pval.strip().upper() == cval.strip().upper()
        if same_rev:
            return FieldComparison(fn, pval, cval, True, "Match", "Exact match", 100.0)
        if fn == "Rev":
            pr, cr = _parse_rev(pval), _parse_rev(cval)
            if pr and cr and pr[0] == cr[0] and cr[1] < pr[1]:
                return FieldComparison(fn, pval, cval, False, "Mismatch", f"Revision regressed ({pval} -> {cval})", sim)
        return FieldComparison(fn, pval or "—", cval, True, "Valid Increment", f"Updated ({pval} -> {cval})", sim)

    if not cval:
        return FieldComparison(fn, pval or "—", "— (Blank)", False, "Missing", f"{fn} missing", 0.0)
    if pval.lower() == cval.lower() or (fn in {"Drawn", "Design", "Checked"} and not pval):
        return FieldComparison(fn, pval or "—", cval, True, "Match", "Exact match", 100.0)
    return FieldComparison(fn, pval or "—", cval, False, "Mismatch", f"Difference detected ({sim}% similarity)", sim)


def _extracted_only_diffs(curr: ExtractedTitleBlock) -> list[FieldComparison]:
    return [
        FieldComparison(
            fn,
            "— (No Confirmed Baseline)",
            curr.fields.get(fn) or "— (Missing)",
            bool(curr.fields.get(fn)),
            "Extracted" if curr.fields.get(fn) else "Missing",
            "Extracted only (awaiting match)" if curr.fields.get(fn) else "Mandatory field missing",
            100.0 if curr.fields.get(fn) else 0.0,
        )
        for fn in CANONICAL_FIELDS
        if curr.fields.get(fn) or fn in {"Drawing No.", "Drawing Title", "Rev", "Status", "Checked"}
    ]


def _compare_pair(
    curr: ExtractedTitleBlock,
    prev: ExtractedTitleBlock | None,
    conf: float,
    method: str,
    req_inc: bool,
    curr_index: int = 0,
    prev_index: int | None = None,
    match_status: str = "AUTO_MATCHED",
    suggested_prev_index: int | None = None,
    suggested_prev_file: str | None = None,
    candidate_matches: list[MatchCandidate] | None = None,
) -> DrawingComparisonResult:
    cands = candidate_matches or []
    if prev is None:
        diffs = _extracted_only_diffs(curr)
        red_c = sum(1 for d in diffs if not d.is_match)
        status = "NEEDS_CONFIRMATION" if match_status == "NEEDS_CONFIRMATION" else "UNPAIRED"
        return DrawingComparisonResult(
            curr.filename, None, curr.fields.get("Drawing No.") or curr.filename,
            curr.fields.get("Drawing Title") or "—", conf, method, status,
            red_c, 0, 65.0 if red_c else 35.0, diffs, [], None, curr,
            curr_index=curr_index, prev_index=None, match_status=match_status,
            suggested_prev_index=suggested_prev_index, suggested_prev_file=suggested_prev_file,
            candidate_matches=cands,
        )

    same_file = prev.file_hash == curr.file_hash
    has_text = bool(curr.raw_lines or prev.raw_lines)
    diffs = [
        _compare_field(fn, prev.fields.get(fn, "").strip(), curr.fields.get(fn, "").strip(), same_file, req_inc)
        for fn in CANONICAL_FIELDS
        if prev.fields.get(fn, "").strip() or curr.fields.get(fn, "").strip() or (has_text and fn in MANDATORY_FIELDS)
    ]

    p_set = {l for l in prev.raw_lines if len(l) >= 3}
    c_set = {l for l in curr.raw_lines if len(l) >= 3}
    extra: list[tuple[str, str, bool]] = []
    for l in curr.raw_lines:
        if len(l) < 3:
            continue
        if l in p_set:
            extra.append((l, l, True))
        elif p_set:
            best_p = max(p_set, key=lambda p: fuzz.ratio(p, l))
            extra.append((best_p if fuzz.ratio(best_p, l) >= 45 else "— (New / Changed Line)", l, False))
        else:
            extra.append(("— (New / Changed Line)", l, False))
    matched_p = {p for p, _, _ in extra}
    extra += [(l, "— (Missing in New Drawing)", False) for l in prev.raw_lines if len(l) >= 3 and l not in c_set and l not in matched_p]

    red_c, green_c = sum(1 for d in diffs if not d.is_match), sum(1 for d in diffs if d.is_match)
    total_red = red_c if diffs else sum(1 for _, _, ok in extra if not ok)
    return DrawingComparisonResult(
        curr.filename, prev.filename,
        curr.fields.get("Drawing No.") or prev.fields.get("Drawing No.") or curr.filename,
        curr.fields.get("Drawing Title") or prev.fields.get("Drawing Title") or "—",
        conf, method, "PASS" if total_red == 0 else "DIFF",
        total_red, green_c, min(100.0, round(total_red * 22.5, 1)),
        diffs, extra, prev, curr,
        curr_index=curr_index, prev_index=prev_index, match_status=match_status,
        suggested_prev_index=suggested_prev_index, suggested_prev_file=suggested_prev_file,
        candidate_matches=cands,
    )


def _sort_results(results: list[DrawingComparisonResult]) -> list[DrawingComparisonResult]:
    order = {"DIFF": 0, "NEEDS_CONFIRMATION": 1, "UNPAIRED": 2, "PASS": 3}
    return sorted(results, key=lambda r: (order.get(r.overall_status, 9), -r.red_count, r.curr_index))


def compute_missing_baselines(prev_docs: list[ExtractedTitleBlock], results: list[DrawingComparisonResult]) -> list[ExtractedTitleBlock]:
    """Return baseline drawings not confirmed-matched (or pending confirmation) in a 1-to-1 pair."""
    claimed = {r.prev_index for r in results if r.prev_index is not None}
    return [prev_docs[j] for j in range(len(prev_docs)) if j not in claimed]


def apply_manual_match(
    results: list[DrawingComparisonResult],
    prev_docs: list[ExtractedTitleBlock],
    curr_index: int,
    chosen_prev_index: int | None,
    require_rev_increment: bool = False,
) -> tuple[list[DrawingComparisonResult], list[ExtractedTitleBlock]]:
    """Confirm, reassign, or unpair a drawing while preserving strict 1-to-1 baseline assignment."""
    if chosen_prev_index is not None:
        if chosen_prev_index < 0 or chosen_prev_index >= len(prev_docs):
            raise ValueError("Invalid baseline drawing selection.")
        for r in results:
            if r.curr_index != curr_index and r.prev_index == chosen_prev_index:
                raise ValueError(f"Baseline '{prev_docs[chosen_prev_index].filename}' is already paired with '{r.new_file}'.")

    updated: list[DrawingComparisonResult] = []
    for r in results:
        if r.curr_index != curr_index:
            updated.append(r)
            continue
        if chosen_prev_index is None:
            updated.append(
                _compare_pair(
                    r.curr_data, None, 0.0, "Marked Unpaired by User", require_rev_increment,
                    curr_index=r.curr_index, prev_index=None, match_status="UNPAIRED",
                    suggested_prev_index=None, suggested_prev_file=None,
                    candidate_matches=r.candidate_matches,
                )
            )
        else:
            prev_doc = prev_docs[chosen_prev_index]
            cand_conf = next((c.confidence for c in r.candidate_matches if c.prev_index == chosen_prev_index), r.pair_confidence or 100.0)
            updated.append(
                _compare_pair(
                    r.curr_data, prev_doc, cand_conf, "Manual Confirmation", require_rev_increment,
                    curr_index=r.curr_index, prev_index=chosen_prev_index, match_status="CONFIRMED",
                    suggested_prev_index=chosen_prev_index, suggested_prev_file=prev_doc.filename,
                    candidate_matches=r.candidate_matches,
                )
            )

    sorted_res = _sort_results(updated)
    return sorted_res, compute_missing_baselines(prev_docs, sorted_res)


def run_batch_qa_detailed(
    prev_files: list[tuple[str, bytes]],
    curr_files: list[tuple[str, bytes]],
    require_rev_increment: bool = False,
    progress_cb: Any = None,
) -> tuple[list[DrawingComparisonResult], list[ExtractedTitleBlock], list[ExtractedTitleBlock], list[ExtractedTitleBlock], float]:
    t0, total, done = time.perf_counter(), len(prev_files) + len(curr_files), 0
    _label_model()  # Pre-warm TF-IDF label classifier before spawning worker threads
    prev_docs, curr_docs = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(lambda item: extract_drawing_cached(item[0], item[1]), prev_files):
            prev_docs.append(res); done += 1
            if progress_cb: progress_cb(done, total, f"Indexed baseline: {res.filename}")
        for res in pool.map(lambda item: extract_drawing_cached(item[0], item[1]), curr_files):
            curr_docs.append(res); done += 1
            if progress_cb: progress_cb(done, total, f"Extracted submission: {res.filename}")

    decisions = _pair_one_to_one(prev_docs, curr_docs)
    results: list[DrawingComparisonResult] = []
    for dec in decisions:
        curr = curr_docs[dec.curr_index]
        if dec.match_status == "AUTO_MATCHED" and dec.prev_index is not None:
            results.append(
                _compare_pair(
                    curr, prev_docs[dec.prev_index], dec.confidence, dec.method, require_rev_increment,
                    curr_index=dec.curr_index, prev_index=dec.prev_index, match_status="AUTO_MATCHED",
                    suggested_prev_index=dec.prev_index, suggested_prev_file=prev_docs[dec.prev_index].filename,
                    candidate_matches=dec.candidates,
                )
            )
        elif dec.match_status == "NEEDS_CONFIRMATION" and dec.prev_index is not None:
            results.append(
                _compare_pair(
                    curr, None, dec.confidence, dec.method, require_rev_increment,
                    curr_index=dec.curr_index, prev_index=None, match_status="NEEDS_CONFIRMATION",
                    suggested_prev_index=dec.prev_index, suggested_prev_file=prev_docs[dec.prev_index].filename,
                    candidate_matches=dec.candidates,
                )
            )
        else:
            results.append(
                _compare_pair(
                    curr, None, dec.confidence, dec.method, require_rev_increment,
                    curr_index=dec.curr_index, prev_index=None, match_status="UNPAIRED",
                    suggested_prev_index=None, suggested_prev_file=None,
                    candidate_matches=dec.candidates,
                )
            )

    results = _sort_results(results)
    missing = compute_missing_baselines(prev_docs, results)
    return results, missing, prev_docs, curr_docs, round(time.perf_counter() - t0, 2)


def run_batch_qa(prev_files: list[tuple[str, bytes]], curr_files: list[tuple[str, bytes]], require_rev_increment: bool = False, progress_cb: Any = None) -> tuple[list[DrawingComparisonResult], list[ExtractedTitleBlock], float]:
    results, missing, _, _, elapsed = run_batch_qa_detailed(prev_files, curr_files, require_rev_increment=require_rev_increment, progress_cb=progress_cb)
    return results, missing, elapsed


if __name__ == "__main__":
    from frontent import run_app
    run_app()
