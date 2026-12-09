"""One-to-one bipartite matching engine for pairing previous and new drawings."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from engine.models import (
    ExtractedTitleBlock,
    MatchCandidate,
    _AMBIGUITY_MARGIN,
    _AUTO_MATCH_MIN_SCORE,
    _CANDIDATE_MIN_SCORE,
    _PairDecision,
    _REV_TAG_RE,
)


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
        # one sheet shows only the short sheet number ("ME001"), the other the full number ("GE1-STR-...-0100-ME001")
        short, full = sorted((prev.fields.get("Drawing No.", "").strip().upper(), curr.fields.get("Drawing No.", "").strip().upper()), key=len)
        if len(_norm_code(short)) >= 3 and any(ch.isdigit() for ch in short) and full.endswith("-" + short) and f_sim >= 90.0:
            return round(min(94.0, 80.0 + 0.14 * f_sim - proj_pen), 1), "Sheet No. Ends Drawing No. + Filename Match", False
        c_sim = fuzz.ratio(pc, cc)
        ext = (not pc[-1].isdigit() and cc.startswith(pc) and cc[len(pc):].isdigit()) or (not cc[-1].isdigit() and pc.startswith(cc) and pc[len(cc):].isdigit())
        if not ((t_sim >= 80.0 and f_sim >= 75.0) or (c_sim >= 80.0 and (t_sim >= 75.0 or f_sim >= 80.0)) or ext):
            return 0.0, "Drawing No. Mismatch", True
        sc = max(0.0, min(74.0, 0.35 * c_sim + 0.35 * (t_sim if (pt and ct) else f_sim) + 0.30 * f_sim - proj_pen))
        return round(sc, 1), "Drawing No. Differs — Verify Title/File", False

    sc = (0.45 * t_sim + 0.40 * f_sim + 0.15 * tfidf_sim if (pt and ct) else 0.70 * f_sim + 0.30 * tfidf_sim) - proj_pen
    return round(max(0.0, min(95.0, sc)), 1), ("Title + Filename Match" if (pt and ct) else "Filename + Content Match"), False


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


def pair_batches_ml(prev_docs: list[ExtractedTitleBlock], curr_docs: list[ExtractedTitleBlock]) -> list[tuple[ExtractedTitleBlock, ExtractedTitleBlock | None, float, str]]:
    return [(curr_docs[d.curr_index], prev_docs[d.prev_index] if (d.prev_index is not None and d.match_status == "AUTO_MATCHED") else None, d.confidence, d.method) for d in _pair_one_to_one(prev_docs, curr_docs)]
