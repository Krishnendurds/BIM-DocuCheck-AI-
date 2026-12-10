"""Label classification, field value validation, and token grouping helpers."""

from __future__ import annotations

from functools import lru_cache
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from engine.models import (
    DRAWING_NO_RE,
    FIELD_PROTOTYPES,
    TextToken,
    TitleBlockBox,
    _FILE_VALUE_RE,
    _IGNORED_HEADER_RE,
    _LABEL_FRAGMENTS,
    _LABEL_SUFFIX_WORDS,
    _LABEL_VOCAB,
    _NOTE_SENTENCE_RE,
    _PROTOTYPE_PHRASES,
    _REV_INVALID_WORDS,
    _STATUS_PHRASE_RE,
)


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
    if cleaned == "description":  # revision table column header, not the drawing title label
        return None
    words = re.findall(r"[a-z0-9]+", cleaned)
    if not words or (not raw.endswith(":") and any(w not in _LABEL_VOCAB for w in words)):
        return None
    vec, mat, labels = _label_model()
    sims = cosine_similarity(vec.transform([cleaned]), mat)[0]
    idx = int(np.argmax(sims))
    return labels[idx] if sims[idx] >= threshold else None


def _is_label_text(text: str) -> bool:
    """True when the text is title-block label wording (e.g. 'Name', 'Project Name', 'Drawn By') rather than a value."""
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
    if field_name in {"Project", "Client", "Architect", "Contractors"} and _STATUS_PHRASE_RE.search(v):
        return False  # "FOR COORDINATION", "ISSUED FOR CONSTRUCTION" ... is an issue status, never a party name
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


def _norm_label(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _canon_for_label(label: str) -> str:
    """Strict label -> canonical field mapping (exact phrase, or a multi-word phrase at the end of the label)."""
    n = _norm_label(label)
    for fn, phrases in FIELD_PROTOTYPES.items():
        if n in phrases or any(n == _norm_label(ph) for ph in phrases):
            return fn
    best = ("", 0)
    for fn, phrases in FIELD_PROTOTYPES.items():
        for ph in map(_norm_label, phrases):
            if " " in ph and n.endswith(" " + ph) and len(ph) > best[1]:
                best = (fn, len(ph))
    return best[0]
