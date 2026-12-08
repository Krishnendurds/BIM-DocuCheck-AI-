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
    "Status": ["status", "drawing status", "issue status", "purpose of issue", "suitability"],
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
    "File": ["file", "file name", "file path", "model file", "cad file", "revit file"],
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
_IGNORED_HEADER_RE = re.compile(
    r"\b(arch\s+drawing|rfi\s+number|sl\.?\s*no|reference\s+drawings|ceiling\s+legend|general\s+notes|building\s+tolerances|do\s+not\s+scale|zone\s+\d+)\b",
    re.I,
)
_LABEL_VOCAB = {
    w for ps in FIELD_PROTOTYPES.values() for ph in ps for w in re.findall(r"[a-z0-9]+", ph.lower())
} | {"by", "of", "for", "no", "code", "name", "current", "latest", "main", "lead"}
# A value made only of these words is the tail of a label ("Project Name", "Project Number", "Revision Code"), never real data.
_LABEL_SUFFIX_WORDS = {"name", "names", "no", "number", "num", "nr", "code", "ref"}
_PROTOTYPE_PHRASES = {ph for ps in FIELD_PROTOTYPES.values() for ph in ps}
_LABEL_FRAGMENTS = {"BY", "CHK", "DATE", "NO", "NO.", "REV", "DESCRIPTION", "SL.NO", "KEYPLAN", "KEY PLAN", "ZONE", "YES", "DESIGNER", "COLOR", "COLOUR", "LEGEND", "SYMBOL", "SYMBOLS", "NOTE", "NOTES"}
_REV_INVALID_WORDS = {"A0", "A1", "A2", "A3", "A4", "BY", "CHK", "DATE", "REV", "NO", "PLAN", "NONE", "TITLE", "SCALE", "SHEET", "STATUS", "DRAWN", "DESIGN", "CHECKED"}
_NOTE_SENTENCE_RE = re.compile(r"\b(tolerances?|shall\s+be|unless\s+noted|verify\s+on\s+site|all\s+dimensions|do\s+not\s+scale|refer\s+to)\b", re.I)
_FILE_VALUE_RE = re.compile(r"(BIM\s*360://|\\\\|/|\.(?:rvt|dwg|dgn|dxf|pdf|nwd|ifc)\b)", re.I)
MANDATORY_FIELDS = {"Drawing No.", "Drawing Title", "Rev"}
_REV_TAG_RE = re.compile(r"(?:[\s._\-]+(?:rev|r|v|ver|issue|copy|new|prev|old|baseline|current|final|approved)[\s._\-]*[a-z0-9]{0,4}|\s*\(\d+\))$", re.I)
_CANDIDATE_MIN_SCORE, _AUTO_MATCH_MIN_SCORE, _AMBIGUITY_MARGIN = 52.0, 78.0, 6.0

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
    items: list[Any] = field(default_factory=list)  # list[TitleBlockItem]: every label / value pair of the title block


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
    ref_prev_index: int | None = None   # previous drawing shown for reference while the pair is not confirmed
    ref_prev_file: str | None = None


@lru_cache(maxsize=1)
def _label_model() -> tuple[TfidfVectorizer, np.ndarray, list[str]]:
    corpus = [ph for ps in FIELD_PROTOTYPES.values() for ph in ps]
    labels = [fn for fn, ps in FIELD_PROTOTYPES.items() for _ in ps]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), lowercase=True)
    return vec, vec.fit_transform(corpus), labels


def classify_label_ml(text: str, threshold: float = 0.65) -> str | None:
    raw = text.strip()
    cleaned = re.sub(r"[:@.\-]+$", "", raw.lower())
    if not cleaned or len(cleaned) > 36 or _IGNORED_HEADER_RE.search(cleaned):
        return None
    words = re.findall(r"[a-z0-9]+", cleaned)
    if not words or (not raw.endswith(":") and any(w not in _LABEL_VOCAB for w in words)):
        return None
    vec, mat, labels = _label_model()
    sims = cosine_similarity(vec.transform([cleaned]), mat)[0]
    idx = int(np.argmax(sims))
    return labels[idx] if sims[idx] >= threshold else None


def _is_label_text(text: str) -> bool:
    """True when the text is title-block label wording (e.g. "Name", "Project Name", "Drawn By") rather than a value."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    if not words:
        return False
    return " ".join(words) in _PROTOTYPE_PHRASES or all(w in _LABEL_SUFFIX_WORDS for w in words)


def _is_valid_value(field_name: str, val: str) -> bool:
    v = val.strip()
    if not v or _IGNORED_HEADER_RE.search(v) or _is_label_text(v):
        return False
    up = v.upper()
    if up in _LABEL_FRAGMENTS or re.match(r"^\d+\.\s+", v) or "SHALL BE" in up or "SUBMITTED SEPARATELY" in up or _NOTE_SENTENCE_RE.search(v):
        return False
    if field_name == "Drawing No.":
        if up in {"N/A", "NA", "NONE", "PAGE", "SHEET", "DRAWING", "TITLE"} or len(v) > 48 or len(v.split()) > 2:
            return False
        if (m := DRAWING_NO_RE.search(up)) and any(ch.isdigit() for ch in m.group(1)):
            return True
        return " " not in v and (any(ch.isdigit() for ch in v) or "-" in v or (v.isalnum() and len(v) <= 8))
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
        if v.endswith(".") and any(w.islower() for w in v.split()):
            return False
        return 2 <= len(v) <= 75 and len(v.split()) <= 10
    if field_name in {"Drawn", "Design", "Checked"}:
        return len(v) <= 24
    return True


def _clean_field_value(field_name: str, val: str) -> str:
    cleaned = " ".join(val.split()).strip(" :|-")
    if field_name == "Drawing Title" and cleaned:
        cleaned = re.sub(r"^(?:COLOR|COLOUR)\s+(?=[A-Z0-9])", "", cleaned, flags=re.I).strip()
    elif field_name == "Drawing No." and " " in cleaned:
        best = max((m.group(1) for p in cleaned.split() if (m := DRAWING_NO_RE.search(p.upper())) and any(ch.isdigit() for ch in m.group(1))), key=len, default="")
        if best:
            cleaned = best
    elif field_name == "Rev" and " " in cleaned:
        first = cleaned.split()[0].strip(" .:-")
        if _is_valid_value("Rev", first):
            cleaned = first
    return cleaned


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
                tokens[-1].text += cleaned  # one string emitted in pieces ("F" "C" "-1" → "FC-1")
            else:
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


def _in_box(tok: TextToken, box: TitleBlockBox, pad: float = 0.0015) -> bool:
    return (box.x1 - pad) <= tok.x <= (box.x2 + pad) and (box.y1 - pad) <= tok.y <= (box.y2 + pad)


def _containing_box(tok: TextToken, boxes: list[TitleBlockBox]) -> TitleBlockBox | None:
    hits = [b for b in boxes if _in_box(tok, b)]
    return min(hits, key=lambda b: b.area) if hits else None


def _is_val_tok(c: TextToken, ref: TextToken | None = None) -> bool:
    up = c.text.strip().upper()
    return c is not ref and up not in _LABEL_FRAGMENTS and not _is_label_text(up) and not _IGNORED_HEADER_RE.search(up) and not classify_label_ml(c.text, 0.72)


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
    for dy_dir, sign in ((0.004, -1), (0.004, 1)):  # below first, then above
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

    # Label-only cell: check at most one directly adjacent cell (right or below)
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
        # A token that is wholly a label ("Project Name", "Client Name") carries no inline value:
        # its value sits in the neighbouring cell and is resolved by the positional pass below.
        if not tok.text.lower().startswith("bim 360://") and not classify_label_ml(tok.text):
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
    for fn in CANONICAL_FIELDS:  # final guard: label wording must never be reported as a value
        if fn != "Latest Revision Entry" and fields[fn] and _is_label_text(fields[fn]):
            fields[fn] = ""
    return fields, tb_lines, rev_rows


_WINRT_PS = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskG = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like 'IAsyncOperation*' })[0]
$asTaskA = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and -not $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction' })[0]
function Await($t, $tp) { $nt = $asTaskG.MakeGenericMethod($tp).Invoke($null, @($t)); $nt.Wait(-1) | Out-Null; $nt.Result }
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$raw = [Console]::In.ReadToEnd()
$nl = $raw.IndexOf("`n")
$Mode = $raw.Substring(0, $nl).Trim()
$bytes = [Convert]::FromBase64String($raw.Substring($nl + 1).Trim())
$ras = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream((New-Object System.IO.MemoryStream(,$bytes)))
if ($Mode -eq 'render') {
    $null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType=WindowsRuntime]
    $null = [Windows.Data.Pdf.PdfPageRenderOptions, Windows.Data.Pdf, ContentType=WindowsRuntime]
    $pdf = Await ([Windows.Data.Pdf.PdfDocument]::LoadFromStreamAsync($ras)) ([Windows.Data.Pdf.PdfDocument])
    if ($pdf.PageCount -eq 0) { exit 0 }
    $st = New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $op = New-Object Windows.Data.Pdf.PdfPageRenderOptions; $op.DestinationWidth = [uint32]2800
    $asTaskA.Invoke($null, @(($pdf.GetPage(0)).RenderToStreamAsync($st, $op))).Wait(-1) | Out-Null
    $st.Seek(0); $out = New-Object System.IO.MemoryStream
    [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($st).CopyTo($out)
    [Convert]::ToBase64String($out.ToArray())
} else {
    $null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
    $null = [Windows.Media.Ocr.OcrEngine, Windows.Media.Ocr, ContentType=WindowsRuntime]
    $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($ras)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $ocr = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
    if ($null -eq $ocr) { '{"words":[]}'; exit 0 }
    $res = Await ($ocr.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
    $w = [double]$bmp.PixelWidth; $h = [double]$bmp.PixelHeight
    $words = @(foreach ($ln in $res.Lines) { foreach ($wd in $ln.Words) {
        @{ x=[math]::Round($wd.BoundingRect.X/$w,4); xr=[math]::Round(($wd.BoundingRect.X+$wd.BoundingRect.Width)/$w,4); y=[math]::Round(1.0-(($wd.BoundingRect.Y+$wd.BoundingRect.Height*0.5)/$h),4); px=[double]$wd.BoundingRect.X; pxr=[double]($wd.BoundingRect.X+$wd.BoundingRect.Width); py=[double]($wd.BoundingRect.Y+$wd.BoundingRect.Height*0.5); text=$wd.Text }
    }})
    @{ width=$w; height=$h; words=$words } | ConvertTo-Json -Depth 3 -Compress
}
"""


def _run_winrt(mode: str, raw_bytes: bytes) -> str:
    enc = base64.b64encode(_WINRT_PS.encode("utf-16le")).decode("ascii")
    payload = f"{mode}\n{base64.b64encode(raw_bytes).decode('ascii')}"
    proc = subprocess.run(["powershell", "-NoProfile", "-EncodedCommand", enc], input=payload, text=True, capture_output=True, timeout=30)
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _render_pdf_to_bgr(file_bytes: bytes) -> np.ndarray | None:
    if not file_bytes:
        return None
    if os.name == "nt":
        try:
            if out_b64 := _run_winrt("render", file_bytes):
                bgr = cv2.imdecode(np.frombuffer(base64.b64decode(out_b64), np.uint8), cv2.IMREAD_COLOR)
                if bgr is not None:
                    return bgr
        except Exception:
            pass
    try:
        import pymupdf  # type: ignore
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        if len(doc) > 0:
            pix = doc[0].get_pixmap(dpi=220)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)
    except Exception:
        pass
    return None


def _detect_tb_boxes(bgr: np.ndarray) -> list[TitleBlockBox]:
    if bgr is None or bgr.size == 0:
        return []
    ih, iw = bgr.shape[:2]
    bw = cv2.adaptiveThreshold(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, iw // 60), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, ih // 50)))
    grid = cv2.bitwise_or(
        cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk), cv2.getStructuringElement(cv2.MORPH_RECT, (7, 3))),
        cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7))),
    )
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(grid))
    return [
        TitleBlockBox(cx / iw, 1.0 - (cy + ch) / ih, (cx + cw) / iw, 1.0 - cy / ih)
        for cx, cy, cw, ch, area in stats[1:n_lbl]
        if 0.022 * iw <= cw <= 0.55 * iw and 0.012 * ih <= ch <= 0.40 * ih and area >= 0.0003 * iw * ih
    ]


def _enhance_bgr_for_ocr(bgr: np.ndarray, upscale: float = 1.0, pad: int = 0) -> np.ndarray:
    if upscale > 1.0:
        bgr = cv2.resize(bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    enh = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    out = cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)
    return cv2.copyMakeBorder(out, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)) if pad > 0 else out


def _ocr_bgr_words(bgr: np.ndarray) -> list[dict[str, Any]]:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        return []
    if os.name == "nt":
        try:
            if out := _run_winrt("ocr", buf.tobytes()):
                return json.loads(out).get("words") or []
        except Exception:
            pass
    try:
        import pytesseract  # type: ignore
        from PIL import Image
        ih, iw = bgr.shape[:2]
        data = pytesseract.image_to_data(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), output_type=pytesseract.Output.DICT)
        return [
            {"x": data["left"][i] / max(iw, 1), "xr": (data["left"][i] + data["width"][i]) / max(iw, 1), "y": 1.0 - ((data["top"][i] + data["height"][i] * 0.5) / max(ih, 1)), "px": float(data["left"][i]), "pxr": float(data["left"][i] + data["width"][i]), "py": float(data["top"][i] + data["height"][i] * 0.5), "text": t}
            for i, txt in enumerate(data.get("text", [])) if (t := (txt or "").strip())
        ]
    except Exception:
        return []


def _cluster_ocr_words(words: list[dict[str, Any]]) -> list[TextToken]:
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
        bx, bxr, by, parts = float(row[0]["x"]), float(row[0].get("xr", row[0]["x"])), float(row[0]["y"]), [str(row[0]["text"])]
        for wd in row[1:]:
            wx, wxr, wtxt = float(wd["x"]), float(wd.get("xr", wd["x"])), str(wd["text"])
            gap = wx - bxr
            if gap <= 0.018:
                if gap <= 0.004 and (wtxt.startswith(("-", ":", ".")) or parts[-1].endswith(("-", ":", "/"))):
                    parts[-1] += wtxt
                else:
                    parts.append(wtxt)
                bxr = max(bxr, wxr)
            else:
                if txt := " ".join(parts).strip():
                    tokens.append(TextToken(bx, by, txt))
                bx, bxr, by, parts = wx, wxr, float(wd["y"]), [wtxt]
        if txt := " ".join(parts).strip():
            tokens.append(TextToken(bx, by, txt))
    return tokens


def _hybrid_enrich_title_block(bgr: np.ndarray, boxes: list[TitleBlockBox], tokens: list[TextToken]) -> tuple[list[TextToken], bool]:
    ih, iw = bgr.shape[:2]
    tb_boxes = [b for b in boxes if b.x2 >= 0.55 and b.y1 <= 0.65 and (b.x2 - b.x1) <= 0.42 and (b.y2 - b.y1) <= 0.22]
    targets = sorted(
        [
            b for b in tb_boxes
            if not any(_IGNORED_HEADER_RE.search(t.text) for t in tokens if _in_box(t, b))
            and not any(_is_val_tok(t) for t in tokens if _in_box(t, b))
        ],
        key=lambda b: (b.y1, -b.x1),
    )[:10]
    if not targets:
        return tokens, False

    scale, pad, strips, max_w, cur_y = 2.5, 16, [], 0, 0
    for b in targets:
        px1, px2 = max(0, int(b.x1 * iw) + 3), min(iw, int(b.x2 * iw) - 3)
        py1, py2 = max(0, int((1.0 - b.y2) * ih) + 3), min(ih, int((1.0 - b.y1) * ih) - 3)
        if px2 - px1 >= 20 and py2 - py1 >= 12:
            crop = _enhance_bgr_for_ocr(bgr[py1:py2, px1:px2], upscale=scale, pad=pad)
            ch, cw = crop.shape[:2]
            strips.append((cur_y, cur_y + ch, cw, ch, b, crop))
            max_w = max(max_w, cw)
            cur_y += ch + 24
    if not strips:
        return tokens, False

    canvas = np.full((cur_y, max_w, 3), 255, dtype=np.uint8)
    for ys, ye, cw, _ch, _b, crop in strips:
        canvas[ys:ye, :cw] = crop
    words = _ocr_bgr_words(canvas)
    if not words:
        return tokens, False

    rec: list[dict[str, Any]] = []
    for wd in words:
        py, px, pxr = float(wd.get("py", 0.0)), float(wd.get("px", 0.0)), float(wd.get("pxr", 0.0))
        for ys, ye, cw, ch, b, _ in strips:
            if ys <= py <= ye:
                iw_in, ih_in = max(1.0, cw - 2 * pad), max(1.0, ch - 2 * pad)
                rx, rxr = max(0.0, min(1.0, (px - pad) / iw_in)), max(0.0, min(1.0, (pxr - pad) / iw_in))
                ry = max(0.0, min(1.0, (py - ys - pad) / ih_in))
                rec.append({"x": b.x1 + rx * (b.x2 - b.x1), "xr": b.x1 + max(rx, rxr) * (b.x2 - b.x1), "y": b.y2 - ry * (b.y2 - b.y1), "text": wd["text"]})
                break
    new_toks = _cluster_ocr_words(rec)
    if not new_toks:
        return tokens, False
    merged = list(tokens)
    for nt in new_toks:
        if not any(abs(t.x - nt.x) <= 0.015 and abs(t.y - nt.y) <= 0.010 and t.text.lower() == nt.text.lower() for t in merged):
            merged.append(nt)
    return merged, True


# ─────────────────────────────────────────────────────────────────────────────
# Cell-accurate title block reader (PyMuPDF text boxes + OpenCV grid cells).
# Every label printed in the title block is reported with the exact text found
# in its own cell; nothing is borrowed from neighbouring cells or the drawing.
# ─────────────────────────────────────────────────────────────────────────────
_REV_HDR_WORDS = {
    "date", "no", "rev", "revision", "revisions", "revision history", "description", "details", "amendment", "amendments",
    "drw", "drn", "drawn", "chk", "chkd", "checked", "app", "appd", "apvd", "approved", "qa", "by", "issue", "mark", "des", "ver",
}
_ROLE_WORDS = {
    "architect", "architects", "services", "structural", "civil", "mep", "mechanical", "electrical", "hydraulic", "hydraulics", "fire",
    "landscape", "facade", "interior", "interiors", "consultant", "consultants", "engineer", "engineers", "contractor", "contractors",
    "client", "surveyor", "builder", "developer", "owner", "project", "manager", "principal", "lead", "design", "designer", "quantity",
    "acoustic", "geotechnical", "traffic", "planner", "certifier", "superintendent", "main", "and",
}
_SKIP_GRAPHIC_LABELS = {"key plan", "keyplan", "north", "north point", "location plan"}
_NO_LABEL = "Text (no label)"


@dataclass
class TitleBlockItem:
    label: str            # label exactly as printed on the sheet
    value: str            # exact text found for that label ("" when blank)
    kind: str = "text"    # text | image (logo / graphic) | ocr (text drawn as graphics, read by OCR)
    canon: str = ""       # canonical field this label maps to, when recognised
    sig: str = ""         # image signature for image / ocr items


@dataclass
class _Unit:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float
    cell: int = -1
    is_label: bool = False

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2


def _norm_label(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _canon_for_label(label: str) -> str:
    """Strict label → canonical field mapping (exact phrase, or a multi-word phrase at the end of the label)."""
    n = _norm_label(label)
    for fn, phrases in FIELD_PROTOTYPES.items():
        if n in phrases:
            return fn
    best = ("", 0)
    for fn, phrases in FIELD_PROTOTYPES.items():
        for ph in phrases:
            if " " in ph and n.endswith(" " + ph) and len(ph) > best[1]:
                best = (fn, len(ph))
    return best[0]


def _page_units(pg: Any) -> list[_Unit]:
    """Text of the page as positioned units (normalised 0-1, origin top-left, as displayed)."""
    w, h, mat = max(pg.rect.width, 1.0), max(pg.rect.height, 1.0), pg.rotation_matrix
    raw: list[tuple[float, float, _Unit]] = []
    for blk in pg.get_text("dict").get("blocks", []):
        for ln in blk.get("lines", []):
            dx, dy = ln.get("dir", (1.0, 0.0))
            vx, vy = dx * mat.a + dy * mat.c, dx * mat.b + dy * mat.d
            group: list[tuple[Any, str, float]] = []

            def flush() -> None:
                if group:
                    parts = [group[0][1]]
                    for (pr, _, ps), (r2, t2, s2) in zip(group, group[1:]):
                        parts.append((" " if r2.x0 - pr.x1 > 0.15 * max(ps, s2) else "") + t2)
                    txt = " ".join("".join(parts).split())
                    if txt:
                        x0, y0 = min(r.x0 for r, _, _ in group), min(r.y0 for r, _, _ in group)
                        x1, y1 = max(r.x1 for r, _, _ in group), max(r.y1 for r, _, _ in group)
                        raw.append((vx, vy, _Unit(x0 / w, y0 / h, x1 / w, y1 / h, txt, max(s for _, _, s in group))))
                    group.clear()

            for sp in ln.get("spans", []):
                if not sp.get("text", "").strip():
                    continue
                r = (pg.rect.__class__(sp["bbox"]) * mat).normalize()
                if group and r.x0 - group[-1][0].x1 > 0.45 * max(sp["size"], group[-1][2]):
                    flush()
                group.append((r, sp["text"], float(sp["size"])))
            flush()
    return [u for vx, vy, u in raw if vx > 0.97 and abs(vy) < 0.25]  # horizontal text only (skips north-arrow letters etc.)


def _render_page_bgr(pg: Any, width: int = 2800) -> np.ndarray:
    import pymupdf  # type: ignore
    z = width / max(pg.rect.width, 1.0)
    pix = pg.get_pixmap(matrix=pymupdf.Matrix(z, z), alpha=False)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)


def _detect_cells(bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Closed grid cells of the sheet as (x0, y0, x1, y1), normalised, origin top-left."""
    ih, iw = bgr.shape[:2]
    bw = cv2.adaptiveThreshold(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, iw // 60), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, ih // 90)))
    grid = cv2.bitwise_or(
        cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk), cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))),
        cv2.dilate(cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk), cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))),
    )
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cv2.bitwise_not(grid))
    return [
        (cx / iw, cy / ih, (cx + cw) / iw, (cy + ch) / ih)
        for cx, cy, cw, ch, area in stats[1:n_lbl]
        if 0.005 * iw <= cw <= 0.55 * iw and 0.005 * ih <= ch <= 0.60 * ih and area >= 0.6 * cw * ch
    ]


def _cells_touch(a: tuple[float, float, float, float], b: tuple[float, float, float, float], gap: float = 0.012) -> bool:
    ox, oy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return (ox > 0 and -gap <= oy <= 0) or (oy > 0 and -gap <= ox <= 0)


def _rows_of(units: list[_Unit], tol: float = 0.003) -> list[list[_Unit]]:
    rows: list[list[_Unit]] = []
    for u in sorted(units, key=lambda u: (u.yc, u.x0)):
        if rows and abs(rows[-1][0].yc - u.yc) <= tol:
            rows[-1].append(u)
        else:
            rows.append([u])
    return [sorted(r, key=lambda u: u.x0) for r in rows]


def _join_units(units: list[_Unit]) -> str:
    return " ".join(u.text for r in _rows_of(units) for u in r).strip()


def _find_title_block(units: list[_Unit], cells: list[tuple[float, float, float, float]]) -> tuple[list[int], tuple[float, float, float, float]] | None:
    """Group of touching, text-bearing grid cells that carries the most title-block labels."""
    for u in units:
        hits = [i for i, c in enumerate(cells) if c[0] - 0.001 <= u.xc <= c[2] + 0.001 and c[1] - 0.001 <= u.yc <= c[3] + 0.001]
        u.cell = min(hits, key=lambda i: (cells[i][2] - cells[i][0]) * (cells[i][3] - cells[i][1])) if hits else -1
    used = sorted({u.cell for u in units if u.cell >= 0})
    seen: set[int] = set()
    best: tuple[float, list[int]] | None = None
    for start in used:
        if start in seen:
            continue
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            i = stack.pop()
            comp.append(i)
            for j in used:
                if j not in seen and _cells_touch(cells[i], cells[j]):
                    seen.add(j)
                    stack.append(j)
        comp_set = set(comp)
        canons = {c for u in units if u.cell in comp_set and len(u.text) <= 40 and (c := _canon_for_label(u.text))}
        if not ({"Drawing No.", "Drawing Title"} & canons) or len(canons) < 3:
            continue
        score = len(canons) + 0.001 * len(comp)
        if best is None or score > best[0]:
            best = (score, comp)
    if best is None:
        return None
    comp = best[1]
    # Title blocks are strips: also take text cells stacked in the same column (tall block) or row (wide block),
    # even when a logo-only cell separates them from the main group.
    grew = True
    while grew:
        grew = False
        bx0, by0, bx1, by1 = min(cells[i][0] for i in comp), min(cells[i][1] for i in comp), max(cells[i][2] for i in comp), max(cells[i][3] for i in comp)
        tall = (by1 - by0) * 0.7 >= (bx1 - bx0)  # page is landscape: compare in comparable units
        for j in used:
            c = cells[j]
            if j not in comp and ((c[0] >= bx0 - 0.004 and c[2] <= bx1 + 0.004) if tall else (c[1] >= by0 - 0.004 and c[3] <= by1 + 0.004)):
                comp.append(j)
                grew = True
    return comp, (min(cells[i][0] for i in comp), min(cells[i][1] for i in comp), max(cells[i][2] for i in comp), max(cells[i][3] for i in comp))


def _ink_bbox(ink: np.ndarray, zone: tuple[float, float, float, float], shrink: int = 4) -> tuple[float, tuple[float, float, float, float]] | None:
    """Share of non-white, non-text pixels inside a zone and the tight box around them."""
    ih, iw = ink.shape
    x0, y0, x1, y1 = int(zone[0] * iw) + shrink, int(zone[1] * ih) + shrink, int(zone[2] * iw) - shrink, int(zone[3] * ih) - shrink
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    sub = ink[y0:y1, x0:x1]
    ys, xs = np.nonzero(sub)
    if len(xs) < 25 or (xs.max() - xs.min()) < 6 or (ys.max() - ys.min()) < 6:
        return None
    return float(len(xs)) / sub.size, ((x0 + xs.min() - 2) / iw, (y0 + ys.min() - 2) / ih, (x0 + xs.max() + 3) / iw, (y0 + ys.max() + 3) / ih)


def _ocr_regions(pg: Any, regions: list[tuple[float, float, float, float]], zoom: float = 6.0) -> list[tuple[str, list[dict[str, Any]]]]:
    """Render each page region at high resolution, OCR them in one pass; returns (image signature, words) per region."""
    import pymupdf  # type: ignore
    w, h, pad, crops, cur_y, max_w = pg.rect.width, pg.rect.height, 30, [], 0, 0
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for (x0, y0, x1, y1) in regions:
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=pymupdf.Rect(x0 * w, y0 * h, x1 * w, y1 * h), alpha=False)
        img = cv2.cvtColor(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n), cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ys_, xs_ = np.nonzero(img.min(axis=2) < 200)  # trim to the artwork so a small shift of the logo does not change the signature
        if len(xs_):
            gray = gray[ys_.min():ys_.max() + 1, xs_.min():xs_.max() + 1]
        sig = cv2.resize(cv2.GaussianBlur(gray, (0, 0), 2.0), (48, 48), interpolation=cv2.INTER_AREA).tobytes().hex()
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        crops.append((cur_y, img))
        out.append((sig, []))
        cur_y += img.shape[0] + 20
        max_w = max(max_w, img.shape[1])
    if not crops:
        return out
    canvas = np.full((cur_y, max_w, 3), 255, dtype=np.uint8)
    for ys, img in crops:
        canvas[ys:ys + img.shape[0], :img.shape[1]] = img
    for wd in _ocr_bgr_words(canvas):
        px, pxr, py = float(wd.get("px", 0.0)), float(wd.get("pxr", 0.0)), float(wd.get("py", 0.0))
        for k, (ys, img) in enumerate(crops):
            if ys <= py < ys + img.shape[0]:
                rx0, ry0 = regions[k][0], regions[k][1]
                out[k][1].append({"x0": rx0 + (px - pad) / zoom / w, "x1": rx0 + (pxr - pad) / zoom / w, "yc": ry0 + (py - ys - pad) / zoom / h, "text": str(wd["text"])})
                break
    return out


def _sig_same(a: str, b: str, tol: float = 7.0) -> bool:
    if not a or not b or len(a) != len(b):
        return False
    va, vb = np.frombuffer(bytes.fromhex(a), dtype=np.uint8).astype(int), np.frombuffer(bytes.fromhex(b), dtype=np.uint8).astype(int)
    return float(np.abs(va - vb).mean()) <= tol


def _find_rev_table(near: list[_Unit], cells: list[tuple[float, float, float, float]]) -> tuple[list[_Unit], list[tuple[float, float]], tuple[float, float, float, float]] | None:
    """Revision table: header units, column x-ranges and the region holding the rows."""
    for row in _rows_of(near):
        hdr = [u for u in row if _norm_label(u.text) in _REV_HDR_WORDS]
        if len(hdr) < 3 or len(hdr) < 0.6 * len(row):
            continue
        sides: dict[str, list[tuple[float, float, float, float] | None]] = {"up": [], "down": []}
        for u in row:
            up = [c for c in cells if c[0] - 0.003 <= u.xc <= c[2] + 0.003 and -0.002 <= u.y0 - c[3] <= 0.014]
            dn = [c for c in cells if c[0] - 0.003 <= u.xc <= c[2] + 0.003 and -0.002 <= c[1] - u.y1 <= 0.014]
            sides["up"].append(min(up, key=lambda c: c[2] - c[0]) if up else None)
            sides["down"].append(min(dn, key=lambda c: c[2] - c[0]) if dn else None)
        side = max(sides, key=lambda k: sum(c is not None for c in sides[k]))
        col_cells = sides[side]
        if sum(c is not None for c in col_cells) < max(2, len(row) // 2):
            continue
        cols = [(c[0], c[2]) if c else (u.x0 - 0.002, u.x1 + 0.002) for u, c in zip(row, col_cells)]
        got = [c for c in col_cells if c]
        region = [min(c[0] for c in cols), min(c[1] for c in got), max(c[1] for c in cols), max(c[3] for c in got)]
        grown = True
        while grown:  # tables with one grid row per revision: keep stacking cells that share a column
            grown = False
            for c in cells:
                if any(abs(c[0] - a) <= 0.004 and abs(c[2] - b) <= 0.004 for a, b in cols):
                    if side == "up" and 0 <= region[1] - c[3] <= 0.006:
                        region[1], grown = c[1], True
                    elif side == "down" and 0 <= c[1] - region[3] <= 0.006:
                        region[3], grown = c[3], True
        return row, cols, (region[0], region[1], region[2], region[3])
    return None


def _extract_tb_items(pg: Any) -> tuple[list[TitleBlockItem], list[str], bool] | None:
    """Read every label / value pair of the title block. Returns (items, text lines, used_ocr) or None when no gridded title block is found."""
    units = _page_units(pg)
    if len(units) < 6:
        return None
    bgr = _render_page_bgr(pg)
    cells = _detect_cells(bgr)
    found = _find_title_block(units, cells)
    if found is None:
        return None
    comp, bbox = found
    comp_set = set(comp)

    def near_block(u: _Unit) -> bool:
        return any(c[0] - 0.012 <= u.xc <= c[2] + 0.012 and c[1] - 0.012 <= u.yc <= c[3] + 0.012 for c in (cells[i] for i in comp))

    rev = _find_rev_table([u for u in units if bbox[0] - 0.02 <= u.xc <= bbox[2] + 0.02 and bbox[1] - 0.03 <= u.yc <= bbox[3] + 0.03], cells)
    rev_hdr, rev_cols, rev_region = rev if rev else ([], [], (0.0, 0.0, 0.0, 0.0))
    rev_ids = {id(u) for u in rev_hdr}
    rev_units = [u for u in units if rev and id(u) not in rev_ids and rev_region[0] <= u.xc <= rev_region[2] and rev_region[1] <= u.yc <= rev_region[3]]
    rev_ids |= {id(u) for u in rev_units}

    tb = [
        u for u in units
        if id(u) not in rev_ids and (u.cell in comp_set or (u.cell < 0 and bbox[0] - 0.002 <= u.xc <= bbox[2] + 0.002 and bbox[1] - 0.002 <= u.yc <= bbox[3] + 0.002 and near_block(u)))
    ]
    # "Scale: 1:100" printed as one piece of text → split into label + value
    for u in list(tb):
        if (m := re.match(r"^([A-Za-z][A-Za-z .&/#']{1,34}?)\s*:\s+(\S.*)$", u.text)) and _canon_for_label(m.group(1)):
            cut = u.x0 + (u.x1 - u.x0) * (len(m.group(1)) + 1) / max(len(u.text), 1)
            tb.append(_Unit(cut, u.y0, u.x1, u.y1, m.group(2).strip(), u.size, u.cell))
            u.text, u.x1 = m.group(1).strip() + ":", cut

    ih, iw = bgr.shape[:2]
    ink = (bgr.min(axis=2) < 225)
    for u in units:
        ink[max(0, int(u.y0 * ih) - 2):int(u.y1 * ih) + 3, max(0, int(u.x0 * iw) - 2):int(u.x1 * iw) + 3] = False

    sure = [u.size for u in tb if u.text.endswith(":") or _norm_label(u.text) in _PROTOTYPE_PHRASES]
    label_size = float(np.median(sure)) if sure else float(np.median([u.size for u in tb]))
    by_cell: dict[int, list[_Unit]] = {}
    for u in tb:
        by_cell.setdefault(u.cell, []).append(u)

    def graphic_right(u: _Unit) -> bool:
        if u.cell < 0:
            return False
        c, hgt = cells[u.cell], u.y1 - u.y0
        if any(o is not u and o.x0 > u.x1 and abs(o.yc - u.yc) <= hgt for o in by_cell[u.cell]):
            return False
        return _ink_bbox(ink, (u.x1 + 0.002, max(c[1], u.y0 - hgt), c[2], min(c[3], u.y1 + hgt)), shrink=2) is not None

    for cid, group in by_cell.items():
        group.sort(key=lambda u: (round(u.yc, 3), u.x0))
        for k, u in enumerate(group):
            small, words = u.size <= label_size * 1.15, re.findall(r"[a-z0-9]+", u.text.lower())
            if not words or len(u.text) > 44:
                continue
            if u.text.endswith(":"):
                u.is_label = True
            elif small and _canon_for_label(u.text):
                u.is_label = True
            elif small and cid >= 0 and k == 0 and len(group) >= 2 and len(words) <= 6 and not words[0].isdigit():
                u.is_label = True
            elif small and len(words) <= 3 and all(w in _ROLE_WORDS for w in words) and graphic_right(u):
                u.is_label = True
            elif small and cid >= 0 and len(group) == 1 and len(words) <= 5 and not any(ch.isdigit() for ch in u.text):
                # lone caption in the top-left corner of a cell that otherwise holds a graphic ("Key Plan", "Client" + logo)
                c = cells[cid]
                if (c[3] - c[1]) >= 3 * (u.y1 - u.y0) and (u.y0 - c[1]) <= 0.3 * (c[3] - c[1]) and (u.x0 - c[0]) <= 0.2 * (c[2] - c[0]) and _ink_bbox(ink, c) is not None:
                    u.is_label = True

    labels = [u for u in tb if u.is_label]
    values: dict[int, list[_Unit]] = {id(u): [] for u in labels}
    orphans: list[_Unit] = []
    tol_x = 0.004
    for v in tb:
        if v.is_label:
            continue
        cand = [l for l in labels if v.cell >= 0 and l.cell == v.cell and l.y0 <= v.y0 + 0.002]
        if not cand:  # value-only cell (or loose text): label printed just above, in the same column
            cx0 = cells[v.cell][0] if v.cell >= 0 else v.x0 - 0.03
            cand = [l for l in labels if l.cell != v.cell and l.y1 <= v.y0 + 0.002 and v.y0 - l.y1 <= 0.02 and l.x0 >= cx0 - tol_x and not any(o.cell == l.cell and l.cell >= 0 and not o.is_label for o in tb)]
        if not cand:  # label-only cell directly to the left
            cand = [l for l in labels if l.cell != v.cell and abs(l.yc - v.yc) <= 0.004 and 0 <= v.x0 - l.x1 <= 0.05 and not values[id(l)] and not any(o.cell == l.cell and l.cell >= 0 and not o.is_label for o in tb)]
        if not cand:
            orphans.append(v)
            continue
        left = [l for l in cand if l.x0 <= v.x0 + tol_x] or cand
        low = max(l.yc for l in left)
        row_best = [l for l in left if low - l.yc <= 0.003]
        values[id(min(row_best, key=lambda l: abs(v.x0 - l.x0)))].append(v)

    # Labels with no text: logo / graphic in their zone → OCR it
    zones: list[tuple[_Unit | None, tuple[float, float, float, float]]] = []
    for l in labels:
        if values[id(l)] or l.cell < 0:
            continue
        c = cells[l.cell]
        stacked = sorted([o for o in by_cell[l.cell] if o.is_label and abs(o.x0 - l.x0) <= 0.01], key=lambda o: o.yc)
        if len(stacked) >= 2 and any(values[id(o)] == [] and o is not l for o in stacked):
            k = stacked.index(l)
            gaps = [stacked[i + 1].yc - stacked[i].yc for i in range(len(stacked) - 1)]
            half_up = (gaps[k - 1] if k > 0 else gaps[0]) / 2
            half_dn = (gaps[k] if k < len(stacked) - 1 else gaps[-1]) / 2
            zone = (l.x1 + 0.002, max(c[1], l.yc - half_up), c[2], min(c[3], l.yc + half_dn))
        else:
            zone = c
        if (hit := _ink_bbox(ink, zone, shrink=2 if zone is not c else 4)) and hit[0] >= 0.004:
            zones.append((l, hit[1]))
    if rev and not rev_units and (hit := _ink_bbox(ink, rev_region)) and hit[0] >= 0.002:
        zones.append((None, (rev_region[0], hit[1][1], rev_region[2], hit[1][3])))
    ocr_res = _ocr_regions(pg, [z for _, z in zones]) if zones else []
    graphics: dict[int, tuple[str, str]] = {}
    rev_ocr: tuple[str, list[dict[str, Any]]] | None = None
    for (l, z), (sig, words) in zip(zones, ocr_res):
        if l is None:
            rev_ocr = (sig, words)
            continue
        rows: list[list[dict[str, Any]]] = []
        for wd in sorted(words, key=lambda q: (q["yc"], q["x0"])):
            if rows and abs(rows[-1][0]["yc"] - wd["yc"]) <= 0.004:
                rows[-1].append(wd)
            else:
                rows.append([wd])
        small_zone = (z[3] - z[1]) <= 0.05 and _norm_label(l.text) not in _SKIP_GRAPHIC_LABELS
        # only the logo's main (top) line is kept: small taglines under a logo do not OCR reliably
        logo_words = [t for w in (rows[0] if rows else []) if (t := re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9.&+]+$", "", w["text"]))]
        graphics[id(l)] = (sig, " ".join(logo_words) if small_zone else "")

    entries: list[tuple[float, float, TitleBlockItem]] = []
    for cid, group in by_cell.items():
        cell_labels = [u for u in group if u.is_label]
        header = cell_labels[0] if (cid >= 0 and len(cell_labels) >= 2 and not values[id(cell_labels[0])] and id(cell_labels[0]) not in graphics and cell_labels[0] is group[0]) else None
        for l in cell_labels:
            if l is header:
                continue
            bare = l.text.rstrip(": ").strip()
            name = f"{header.text.rstrip(': ').strip()} – {bare}" if header else bare
            if values[id(l)]:
                entries.append((l.yc, l.x0, TitleBlockItem(name, _join_units(values[id(l)]), "text", _canon_for_label(bare))))
            elif id(l) in graphics:
                entries.append((l.yc, l.x0, TitleBlockItem(name, graphics[id(l)][1], "image", _canon_for_label(bare), graphics[id(l)][0])))
            else:
                entries.append((l.yc, l.x0, TitleBlockItem(name, "", "text", _canon_for_label(bare))))
    for row in _rows_of(orphans):
        entries.append((row[0].yc, row[0].x0, TitleBlockItem(_NO_LABEL, " ".join(u.text for u in row))))

    if rev:
        names = [u.text.strip() for u in rev_hdr]

        def fmt(cols_txt: list[str]) -> str:
            return " | ".join(f"{n}: {t}" for n, t in zip(names, cols_txt) if t)

        def col_of(xc: float) -> int:
            return min(range(len(rev_cols)), key=lambda i: 0.0 if rev_cols[i][0] <= xc <= rev_cols[i][1] else min(abs(xc - rev_cols[i][0]), abs(xc - rev_cols[i][1])))

        rev_rows: list[tuple[float, str, str, str]] = []
        if rev_units:
            for row in _rows_of(rev_units):
                cols_txt = [""] * len(rev_cols)
                for u in row:
                    cols_txt[col_of(u.xc)] = (cols_txt[col_of(u.xc)] + " " + u.text).strip()
                rev_rows.append((row[0].yc, fmt(cols_txt), "text", ""))
        elif rev_ocr:
            # Rows are drawn as line graphics, not text: OCR of that lettering is not exact, so it is never shown.
            # The table is compared between drawings as an image instead.
            entries.append((rev_region[1], rev_region[0], TitleBlockItem("Revision table (" + " / ".join(names) + ")", "", "image", "", rev_ocr[0])))
        for n, (yc, txt, kind, sig) in enumerate(sorted(rev_rows), 1):
            entries.append((yc, rev_region[0], TitleBlockItem(f"Revision table – row {n}", txt, kind, "", sig)))

    entries.sort(key=lambda e: (round(e[0], 3), e[1]))
    items = [it for _, _, it in entries]
    # Same label printed more than once ("Date" beside "Drawn" and beside "CHK") → name it after the label on its left
    pos = {id(it): (y, x) for y, x, it in entries}
    counts: dict[str, int] = {}
    for it in items:
        counts[it.label.lower()] = counts.get(it.label.lower(), 0) + 1
    seen: dict[str, int] = {}
    for it in items:
        key = it.label.lower()
        if counts[key] > 1 and it.label != _NO_LABEL:
            y, x = pos[id(it)]
            lefts = [o for o in items if o is not it and abs(pos[id(o)][0] - y) <= 0.004 and pos[id(o)][1] < x and counts[o.label.lower()] == 1]
            seen[key] = seen.get(key, 0) + 1
            it.label = f"{it.label} ({max(lefts, key=lambda o: pos[id(o)][1]).label})" if lefts else f"{it.label} ({seen[key]})"
        elif it.label == _NO_LABEL:
            seen[key] = seen.get(key, 0) + 1
            it.label = f"{_NO_LABEL} {seen[key]}" if counts[key] > 1 else it.label
    lines = [" ".join(u.text for u in row) for row in _rows_of(tb + rev_hdr + rev_units)]
    return items, lines, bool(zones)


def _fields_from_items(items: list[TitleBlockItem], filename: str) -> dict[str, str]:
    fields = {k: "" for k in CANONICAL_FIELDS}
    for exact in (True, False):
        for it in items:
            bare = it.label.split(" – ")[-1].split(" (")[0]
            if it.canon and not fields[it.canon] and it.value and (_norm_label(bare) in FIELD_PROTOTYPES[it.canon]) == exact:
                fields[it.canon] = it.value
    revs = [it.value for it in items if it.label.startswith("Revision table") and it.kind == "text"]
    if revs:
        fields["Latest Revision Entry"] = revs[0]
    return fields



def extract_drawing_cached(filename: str, file_bytes: bytes) -> ExtractedTitleBlock:
    file_bytes = file_bytes or b""
    fhash = sha256(file_bytes).hexdigest()[:16]
    with _LOCK:
        if (filename, fhash) in _CACHE:
            return _CACHE[(filename, fhash)]

    t0, warnings, extraction_method = time.perf_counter(), [], "pypdf + OpenCV Grid"
    try:  # preferred: cell-accurate reader — every title block label with the exact text of its own cell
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
                with _LOCK:
                    _CACHE[(filename, fhash)] = res
                return res
    except Exception:
        pass  # fall back to the legacy reader below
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
    with _LOCK:
        _CACHE[(filename, fhash)] = res
    return res


def _norm_code(val: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", val.upper())


def _clean_stem(filename: str) -> str:
    return Path(filename).stem.strip().lower()


def _filename_match_score(prev_name: str, curr_name: str) -> float:
    ps, cs = _clean_stem(prev_name), _clean_stem(curr_name)
    if not ps or not cs:
        return 0.0
    if ps == cs:
        return 100.0
    pb, cb = ps, cs
    for _ in range(3):
        pb = _REV_TAG_RE.sub("", pb).strip(" ._-") or pb
        cb = _REV_TAG_RE.sub("", cb).strip(" ._-") or cb
    if pb == cb:
        return 96.0
    for a, b, bonus in ((ps, cs, 94.0), (cs, ps, 92.0), (pb, cb, 92.0), (cb, pb, 90.0)):
        if a and not a[-1].isdigit() and b.startswith(a) and re.fullmatch(r"[_\-\s]?\d{1,2}[a-z]?", b[len(a):]):
            return bonus
    return 0.5 * fuzz.ratio(pb, cb) + 0.5 * fuzz.token_sort_ratio(re.sub(r"[_\-]+", " ", pb), re.sub(r"[_\-]+", " ", cb))


def _compute_tfidf_sims(prev_docs: list[ExtractedTitleBlock], curr_docs: list[ExtractedTitleBlock]) -> np.ndarray | None:
    corpus = [f"{_clean_stem(d.filename)} {d.title_block_text}".strip() for d in prev_docs + curr_docs]
    if not any(corpus):
        return None
    for kwargs in ({"ngram_range": (1, 2), "min_df": 1}, {"analyzer": "char_wb", "ngram_range": (2, 4), "min_df": 1}):
        try:
            mat = TfidfVectorizer(**kwargs).fit_transform(corpus)
            return cosine_similarity(mat[len(prev_docs):], mat[:len(prev_docs)])
        except ValueError:
            continue
    return None


def _score_pair(prev: ExtractedTitleBlock, curr: ExtractedTitleBlock, tfidf_sim: float) -> tuple[float, str, bool]:
    pc, cc = _norm_code(prev.fields.get("Drawing No.", "")), _norm_code(curr.fields.get("Drawing No.", ""))
    pt, ct = prev.fields.get("Drawing Title", "").strip().lower(), curr.fields.get("Drawing Title", "").strip().lower()
    f_sim = _filename_match_score(prev.filename, curr.filename)
    t_sim = fuzz.token_sort_ratio(pt, ct) if (pt and ct) else 0.0
    pp_no, cp_no = _norm_code(prev.fields.get("Project No.", "")), _norm_code(curr.fields.get("Project No.", ""))
    proj_pen = 15.0 if (pp_no and cp_no and pp_no != cp_no) else 0.0

    if pc and cc:
        if pc == cc:
            return min(100.0, round(95.0 + 0.05 * (0.5 * f_sim + 0.5 * (t_sim if (pt and ct) else tfidf_sim)), 1)), "Exact Drawing No.", False
        c_sim = fuzz.ratio(pc, cc)
        ext = (not pc[-1].isdigit() and cc.startswith(pc) and cc[len(pc):].isdigit()) or (not cc[-1].isdigit() and pc.startswith(cc) and pc[len(cc):].isdigit())
        if not ((t_sim >= 80.0 and f_sim >= 75.0) or (c_sim >= 80.0 and (t_sim >= 75.0 or f_sim >= 80.0)) or ext):
            return 0.0, "Drawing No. Mismatch", True
        sc = max(0.0, min(74.0, 0.35 * c_sim + 0.35 * (t_sim if (pt and ct) else f_sim) + 0.30 * f_sim - proj_pen))
        return round(sc, 1), "Drawing No. Differs — Verify Title/File", False

    sc = (0.45 * t_sim + 0.40 * f_sim + 0.15 * tfidf_sim if (pt and ct) else 0.70 * f_sim + 0.30 * tfidf_sim) - proj_pen
    return round(max(0.0, min(95.0, sc)), 1), ("Title + Filename Match" if (pt and ct) else "Filename + Content Match"), False


@dataclass
class _PairDecision:
    curr_index: int
    prev_index: int | None
    confidence: float
    method: str
    match_status: str
    candidates: list[MatchCandidate]


def _pair_one_to_one(prev_docs: list[ExtractedTitleBlock], curr_docs: list[ExtractedTitleBlock]) -> list[_PairDecision]:
    nc, np_len = len(curr_docs), len(prev_docs)
    if not nc:
        return []
    if not np_len:
        return [_PairDecision(i, None, 0.0, "No Baseline Uploaded", "UNPAIRED", []) for i in range(nc)]

    sims = _compute_tfidf_sims(prev_docs, curr_docs)
    scores, disq = np.zeros((nc, np_len), dtype=float), np.zeros((nc, np_len), dtype=bool)
    methods = [[""] * np_len for _ in range(nc)]
    for i, c in enumerate(curr_docs):
        for j, p in enumerate(prev_docs):
            scores[i, j], methods[i][j], disq[i, j] = _score_pair(p, c, float(sims[i, j] * 100.0) if sims is not None else 0.0)

    cost = np.full((nc, np_len + nc), 1e6, dtype=float)
    for i in range(nc):
        cost[i, np_len + i] = 0.0
        for j in range(np_len):
            if not disq[i, j] and scores[i, j] >= _CANDIDATE_MIN_SCORE:
                cost[i, j] = -(scores[i, j] - _CANDIDATE_MIN_SCORE + 1.0)
    assigned = {int(r): (int(c) if c < np_len else None) for r, c in zip(*linear_sum_assignment(cost))}

    p_cnt: dict[str, int] = {}
    c_cnt: dict[str, int] = {}
    for p in prev_docs:
        if k := _norm_code(p.fields.get("Drawing No.", "")):
            p_cnt[k] = p_cnt.get(k, 0) + 1
    for c in curr_docs:
        if k := _norm_code(c.fields.get("Drawing No.", "")):
            c_cnt[k] = c_cnt.get(k, 0) + 1

    decisions: list[_PairDecision] = []
    for i in range(nc):
        cands = sorted([MatchCandidate(j, prev_docs[j].filename, round(float(scores[i, j]), 1), methods[i][j]) for j in range(np_len) if not disq[i, j] and scores[i, j] >= 40.0], key=lambda x: -x.confidence)[:5]
        j = assigned.get(i)
        if j is None:
            decisions.append(_PairDecision(i, None, 0.0, "No Confident Baseline Match", "UNPAIRED", cands))
            continue
        bsc, meth = round(float(scores[i, j]), 1), methods[i][j]
        pc, cc = _norm_code(prev_docs[j].fields.get("Drawing No.", "")), _norm_code(curr_docs[i].fields.get("Drawing No.", ""))
        if pc and cc and pc == cc and p_cnt.get(pc, 0) == 1 and c_cnt.get(cc, 0) == 1:
            decisions.append(_PairDecision(i, j, bsc, meth, "AUTO_MATCHED", cands))
            continue
        amb = any(j2 != j and not disq[i, j2] and scores[i, j2] >= _CANDIDATE_MIN_SCORE and (bsc - scores[i, j2]) < _AMBIGUITY_MARGIN for j2 in range(np_len)) or any(
            i2 != i and not disq[i2, j] and scores[i2, j] >= _CANDIDATE_MIN_SCORE and (bsc - scores[i2, j]) < _AMBIGUITY_MARGIN for i2 in range(nc)
        )
        dup = bool(pc and cc and pc == cc and (p_cnt.get(pc, 0) > 1 or c_cnt.get(cc, 0) > 1))
        if bsc >= _AUTO_MATCH_MIN_SCORE and not amb and not dup:
            decisions.append(_PairDecision(i, j, bsc, meth, "AUTO_MATCHED", cands))
        else:
            reason = "Duplicate Drawing No. — Confirm Pair" if dup else (f"Ambiguous Match ({meth}) — Confirm Pair" if amb else meth)
            decisions.append(_PairDecision(i, j, bsc, reason, "NEEDS_CONFIRMATION", cands))
    return decisions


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
        return FieldComparison(fn, pval or "—", cval, True, "Valid Increment", f"Updated ({pval} -> {cval})", sim)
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
        # Pair not confirmed: still show the exact content of the closest previous drawing next to the new one.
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
            # another drawing's reference may just have been taken by this confirmation: pick a new one for display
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


if __name__ == "__main__":
    from frontent import run_app
    run_app()
