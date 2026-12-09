"""Cell-accurate title block reader using PyMuPDF text boxes and OpenCV grid cells."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import cv2
import numpy as np

from engine.labels import _canon_for_label, _is_label_text, _norm_label
from engine.models import (
    CANONICAL_FIELDS,
    FIELD_PROTOTYPES,
    TitleBlockItem,
    _NOTE_SENTENCE_RE,
    _PROTOTYPE_PHRASES,
    _STATUS_PHRASE_RE,
)
from engine.ocr_cv import _ocr_bgr_words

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
_REV_CODE_HDRS = {"rev", "revision", "no", "issue", "mark", "ver"}
_REV_BODY_HDRS = {"date", "description", "details", "amendment", "amendments"}
_GRAPHIC_LABEL = "Company logo / details"
_SKIP_GRAPHIC_LABELS = {"key plan", "keyplan", "north", "north point", "location plan"}
_NO_LABEL = "Text (no label)"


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
    out: list[_Unit] = []
    for vx, vy, u in raw:
        if vx > 0.97 and abs(vy) < 0.25:  # horizontal text only (skips north-arrow letters etc.)
            if not any(o.text == u.text and abs(o.x0 - u.x0) <= 0.0015 and abs(o.y0 - u.y0) <= 0.0015 for o in out):  # text drawn twice counts once
                out.append(u)
    return out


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
    comp = _strip_column(units, cells, best[1])
    grew = True
    while grew:
        grew = False
        bx0, by0, bx1, by1 = min(cells[i][0] for i in comp), min(cells[i][1] for i in comp), max(cells[i][2] for i in comp), max(cells[i][3] for i in comp)
        tall = (by1 - by0) * 0.7 >= (bx1 - bx0)
        for j in used:
            c = cells[j]
            if j not in comp and ((c[0] >= bx0 - 0.004 and c[2] <= bx1 + 0.004) if tall else (c[1] >= by0 - 0.004 and c[3] <= by1 + 0.004)):
                comp.append(j)
                grew = True
    return comp, (min(cells[i][0] for i in comp), min(cells[i][1] for i in comp), max(cells[i][2] for i in comp), max(cells[i][3] for i in comp))


def _strip_column(units: list[_Unit], cells: list[tuple[float, float, float, float]], comp: list[int]) -> list[int]:
    """Drop neighbouring tables (reference drawings / models, RFI lists, legends) that touch a title strip.

    When one column of cells already carries the title-block labels, cells outside that column are not title block.
    """
    def canons_of(ids: set[int]) -> set[str]:
        return {c for u in units if u.cell in ids and len(u.text) <= 40 and (c := _canon_for_label(u.text))}

    all_canons = canons_of(set(comp))
    best: tuple[int, list[int]] | None = None
    for a in comp:
        if not ({"Drawing No.", "Drawing Title"} & canons_of({a})):
            continue
        x0, x1 = cells[a][0], cells[a][2]
        col = [i for i in comp if cells[i][0] >= x0 - 0.004 and cells[i][2] <= x1 + 0.004]
        n = len(canons_of(set(col)))
        if best is None or n > best[0]:
            best = (n, col)
    if best is None or len(best[1]) == len(comp):
        return comp
    col_canons = canons_of(set(best[1]))
    if len(col_canons) >= 4 and {"Drawing No.", "Drawing Title"} <= col_canons and len(all_canons - col_canons) <= 1:
        return best[1]
    return comp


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
        ys_, xs_ = np.nonzero(img.min(axis=2) < 200)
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
        if row[0].cell >= 0 and all(u.cell == row[0].cell for u in row):
            c = cells[row[0].cell]
            rest = [u for u in near if u.cell == row[0].cell and all(u is not h for h in row)]
            above, below = [u for u in rest if u.yc < row[0].y0], [u for u in rest if u.yc > row[0].y1]
            if len(above) + len(below) >= 3:  # header and rows share one undivided cell: columns come from the header positions
                cols = [(u.x0 - 0.004, (row[k + 1].x0 - 0.004) if k + 1 < len(row) else c[2]) for k, u in enumerate(row)]
                top = min(row[0].y0, min(u.y0 for u in row))
                bot = max(u.y1 for u in row)
                return row, cols, ((c[0], c[1], c[2], top) if len(above) >= len(below) else (c[0], bot, c[2], c[3]))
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
        while grown:
            grown = False
            for c in cells:
                if any(abs(c[0] - a) <= 0.004 and abs(c[2] - b) <= 0.004 for a, b in cols):
                    if side == "up" and 0 <= region[1] - c[3] <= 0.006:
                        region[1], grown = c[1], True
                    elif side == "down" and 0 <= c[1] - region[3] <= 0.006:
                        region[3], grown = c[3], True
        return row, cols, (region[0], region[1], region[2], region[3])
    for row in _rows_of(near):  # header shares its text line with other title-block text: take the run of header words only
        run: list[_Unit] = []
        for u in row + [None]:  # type: ignore[list-item]
            if u is not None and not u.text.endswith(":") and _norm_label(u.text) in _REV_HDR_WORDS:
                run.append(u)
                continue
            names = {_norm_label(h.text) for h in run}
            if len(run) >= 3 and names & _REV_CODE_HDRS and names & _REV_BODY_HDRS and (got := _rev_rows_by_text(run, near, cells)):
                return got
            run = []
    return None


def _rev_rows_by_text(hdr: list[_Unit], near: list[_Unit], cells: list[tuple[float, float, float, float]]) -> tuple[list[_Unit], list[tuple[float, float]], tuple[float, float, float, float]] | None:
    """Revision rows found from the text itself: the lines stacked directly above (or below) the header.

    Used when the grid cannot be trusted - faint row rules merge the header and its rows into one cell,
    or the table grows upwards from a header at the bottom of a horizontal title strip.
    """
    hdr = sorted(hdr, key=lambda u: u.x0)
    ids, hh = {id(u) for u in hdr}, max(u.y1 - u.y0 for u in hdr)
    first, last = hdr[0], hdr[-1]
    fc, lc = (cells[first.cell] if first.cell >= 0 else None), (cells[last.cell] if last.cell >= 0 else None)
    x0 = fc[0] if fc and not (fc[0] <= last.xc <= fc[2]) and first.x0 - fc[0] <= 0.05 else first.x0 - 0.01
    x1 = lc[2] if lc and not (lc[0] <= first.xc <= lc[2]) else last.x1 + 0.03
    top, bot = min(u.y0 for u in hdr), max(u.y1 for u in hdr)
    rows = _rows_of([u for u in near if id(u) not in ids and not u.text.endswith(":") and u.x0 >= x0 - 0.004 and u.x1 <= x1 + 0.004 and (u.yc < top or u.yc > bot)])
    up: list[list[_Unit]] = []
    edge = top
    for r in sorted((r for r in rows if r[0].yc < top), key=lambda r: -r[0].yc):
        if edge - max(u.y1 for u in r) > 2.5 * hh:
            break
        up.append(r)
        edge = min(u.y0 for u in r)
    down: list[list[_Unit]] = []
    edge = bot
    for r in sorted((r for r in rows if r[0].yc > bot), key=lambda r: r[0].yc):
        if min(u.y0 for u in r) - edge > 2.5 * hh:
            break
        down.append(r)
        edge = max(u.y1 for u in r)
    pick = up if len(up) >= len(down) else down
    if not pick:
        return None
    cols = [((x0 if k == 0 else (hdr[k - 1].x1 + u.x0) / 2), (x1 if k == len(hdr) - 1 else (u.x1 + hdr[k + 1].x0) / 2)) for k, u in enumerate(hdr)]
    return hdr, cols, (x0, min(u.y0 for r in pick for u in r) - 0.0005, x1, max(u.y1 for r in pick for u in r) + 0.0005)


def _date_key(text: str) -> tuple[int, int, int] | None:
    if m := re.search(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", text):
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    if m := re.search(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b", text):
        yr = int(m.group(3))
        return (yr + 2000 if yr < 100 else yr), int(m.group(2)), int(m.group(1))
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
    rev_near = [u for u in units if bbox[0] - 0.02 <= u.xc <= bbox[2] + 0.02 and bbox[1] - 0.03 <= u.yc <= bbox[3] + 0.03]

    def rev_rows_in(r: Any) -> list[_Unit]:
        hid = {id(u) for u in r[0]}
        return [u for u in units if id(u) not in hid and r[2][0] <= u.xc <= r[2][2] and r[2][1] <= u.yc <= r[2][3]]

    if rev and not rev_rows_in(rev):  # the grid-based region holds no rows: look for them in the text around the header
        hdr_only = [u for u in rev[0] if _norm_label(u.text) in _REV_HDR_WORDS]
        if len(hdr_only) >= 3 and (alt := _rev_rows_by_text(hdr_only, rev_near, cells)):
            rev = alt
    rev_hdr, rev_cols, rev_region = rev if rev else ([], [], (0.0, 0.0, 0.0, 0.0))
    rev_ids = {id(u) for u in rev_hdr}
    rev_units = rev_rows_in(rev) if rev else []
    rev_ids |= {id(u) for u in rev_units}

    tb = [
        u for u in units
        if id(u) not in rev_ids and (u.cell in comp_set or (u.cell < 0 and bbox[0] - 0.002 <= u.xc <= bbox[2] + 0.002 and bbox[1] - 0.002 <= u.yc <= bbox[3] + 0.002 and near_block(u)))
    ]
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
        group[:] = [u for r in _rows_of(group) for u in r]  # reading order: units on one text line go left to right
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
        if not cand:
            cx0, cx1 = (cells[v.cell][0], cells[v.cell][2]) if v.cell >= 0 else (v.x0 - 0.03, v.x1 + 0.03)
            cand = [l for l in labels if l.cell != v.cell and l.y1 <= v.y0 + 0.002 and v.y0 - l.y1 <= 0.02 and l.x0 >= cx0 - tol_x and l.x0 <= cx1 + tol_x and not any(o.cell == l.cell and l.cell >= 0 and not o.is_label for o in tb)]
        if not cand:
            cand = [l for l in labels if l.cell != v.cell and abs(l.yc - v.yc) <= 0.004 and 0 <= v.x0 - l.x1 <= 0.05 and not values[id(l)] and not any(o.cell == l.cell and l.cell >= 0 and not o.is_label for o in tb)]
        if not cand:
            orphans.append(v)
            continue
        left = [l for l in cand if l.x0 <= v.x0 + tol_x] or cand
        low = max(l.yc for l in left)
        row_best = [l for l in left if low - l.yc <= 0.003]
        values[id(min(row_best, key=lambda l: abs(v.x0 - l.x0)))].append(v)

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
        elif zone is c and len(by_cell[l.cell]) == 1 and (c[3] - c[1]) <= 3 * (l.y1 - l.y0):
            # the label fills its own shallow cell: its logo sits in the empty space directly below, down to the next text
            nxt = [u.y0 for u in tb if u is not l and u.y0 >= c[3] and u.x1 >= c[0] and u.x0 <= c[2]]
            below = (c[0], c[3], c[2], min(min(nxt, default=c[3] + 0.08) - 0.002, c[3] + 0.08))
            if below[3] - below[1] >= 0.01 and (hit := _ink_bbox(ink, below, shrink=2)) and hit[0] >= 0.004:
                zones.append((l, hit[1]))
    if rev and not rev_units and (hit := _ink_bbox(ink, rev_region)) and hit[0] >= 0.002:
        zones.append((None, (rev_region[0], hit[1][1], rev_region[2], hit[1][3])))
    # boxes of the title block that hold only artwork (company logo with name / address drawn as outlines or an image)
    bw_, bh_ = bbox[2] - bbox[0], bbox[3] - bbox[1]
    free_zones: list[tuple[float, float, float, float]] = []
    for j, c in enumerate(cells):
        cw_, ch_ = c[2] - c[0], c[3] - c[1]
        if j in comp_set or cw_ > bw_ + 0.004 or ch_ > bh_ + 0.004 or cw_ * ch_ > 0.5 * bw_ * bh_ or cw_ < 0.02 or ch_ < 0.012:
            continue
        if any(c[0] <= u.xc <= c[2] and c[1] <= u.yc <= c[3] for u in units) or not any(_cells_touch(c, cells[i]) for i in comp):
            continue
        if rev and min(c[2], rev_region[2]) > max(c[0], rev_region[0]) and min(c[3], rev_region[3]) > max(c[1], rev_region[1]):
            continue
        if (hit := _ink_bbox(ink, c)) and hit[0] >= 0.01:
            free_zones.append(hit[1])
    ocr_res = _ocr_regions(pg, [z for _, z in zones]) if zones else []
    free_res = _ocr_regions(pg, free_zones) if free_zones else []  # own pass: must not disturb the reading of labelled logos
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
        logo_words: list[str] = []
        for n, r in enumerate(rows):
            toks = [t for w in r if (t := re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9.&+]+$", "", w["text"]))]
            # further lines belong to the name only while they stay plain capitalised words (no addresses, phones, taglines)
            if n and not (toks and len(logo_words) + len(toks) <= 6 and all(re.fullmatch(r"[A-Z][A-Z&]+", t) for t in logo_words + toks)):
                break
            logo_words += toks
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
    for z, (sig, words) in zip(free_zones, free_res):
        wrows: list[list[dict[str, Any]]] = []
        for wd in sorted(words, key=lambda q: (q["yc"], q["x0"])):
            if wrows and abs(wrows[-1][0]["yc"] - wd["yc"]) <= 0.004:
                wrows[-1].append(wd)
            else:
                wrows.append([wd])
        txt = " ".join(" ".join(w["text"] for w in sorted(r, key=lambda q: q["x0"])) for r in wrows).strip()
        if len(re.findall(r"[A-Za-z]{3,}", txt)) < 3:  # a company block carries a readable name / address; bare artwork is not a field
            continue
        entries.append((z[1], z[0], TitleBlockItem(_GRAPHIC_LABEL, txt, "image", "", sig)))
    for _, _, it in entries:
        if it.canon == "Drawing No.":  # a number typed as two text runs ("...-0100-" + "ME001") is one number
            it.value = re.sub(r"(?<=[A-Za-z0-9]-)\s+(?=[A-Za-z0-9])", "", it.value)

    if rev:
        names = [u.text.strip() for u in rev_hdr]

        def fmt(cols_txt: list[str]) -> str:
            return " | ".join(f"{n}: {t}" for n, t in zip(names, cols_txt) if t)

        def col_of(xc: float) -> int:
            return min(range(len(rev_cols)), key=lambda i: 0.0 if rev_cols[i][0] <= xc <= rev_cols[i][1] else min(abs(xc - rev_cols[i][0]), abs(xc - rev_cols[i][1])))

        rev_rows: list[tuple[float, str, str, str]] = []
        rev_cells_by_y: dict[float, list[str]] = {}
        if rev_units:
            for row in _rows_of(rev_units):
                cols_txt = [""] * len(rev_cols)
                for u in row:
                    cols_txt[col_of(u.xc)] = (cols_txt[col_of(u.xc)] + " " + u.text).strip()
                rev_rows.append((row[0].yc, fmt(cols_txt), "text", ""))
                rev_cells_by_y[row[0].yc] = cols_txt
        elif rev_ocr:
            entries.append((rev_region[1], rev_region[0], TitleBlockItem("Revision table (" + " / ".join(names) + ")", "", "image", "", rev_ocr[0])))
        rev_rows.sort()
        rev_cells = [rev_cells_by_y[yc] for yc, _, _, _ in rev_rows]
        code_col = next((k for k, n in enumerate(names) if _norm_label(n) in _REV_CODE_HDRS), -1)
        codes = [row_cols[code_col] if code_col >= 0 else "" for row_cols in rev_cells]
        by_code = bool(codes) and all(re.fullmatch(r"[A-Za-z0-9]{1,4}(?:[.\-][A-Za-z0-9]{1,2})?", c) for c in codes) and len({c.upper() for c in codes}) == len(codes)
        hdr_below = bool(rev_rows) and min(u.y0 for u in rev_hdr) >= rev_rows[-1][0]
        # newest row: latest date; without dates the row farthest from a header that sits below the rows
        dated = [(_date_key(txt), (-yc if hdr_below else yc), k) for k, (yc, txt, _, _) in enumerate(rev_rows)]
        latest = max((d for d in dated if d[0]), default=None)
        latest_k = latest[2] if latest else (0 if rev_rows else -1)
        for n, (yc, txt, kind, sig) in enumerate(rev_rows, 1):
            k = n - 1
            cols_by_y = rev_cells_by_y[yc]
            code = cols_by_y[code_col] if code_col >= 0 else ""
            entries.append((yc, rev_region[0], TitleBlockItem(f"Revision table – Rev {code}" if by_code else f"Revision table – row {n}", txt, kind, "", sig, latest=(k == latest_k))))
            if k == latest_k and by_code and not any(it.canon == "Rev" and it.value for _, _, it in entries):
                entries.append((min(u.y0 for u in rev_hdr) - 0.0001 if not hdr_below else yc - 0.0001, rev_region[0] - 0.0001, TitleBlockItem("Current revision (latest row of revision table)", code, "text", "Rev")))

    entries.sort(key=lambda e: (round(e[0], 3), e[1]))
    items = [it for _, _, it in entries]
    pos = {id(it): (y, x) for y, x, it in entries}
    counts: dict[str, int] = {}
    for it in items:
        counts[it.label.lower()] = counts.get(it.label.lower(), 0) + 1
    seen: dict[str, int] = {}
    orig = {id(it): it.label.lower() for it in items}  # labels are renamed in this loop; count on the originals
    for it in items:
        key = orig[id(it)]
        if counts[key] > 1 and it.label != _NO_LABEL:
            y, x = pos[id(it)]
            lefts = [o for o in items if o is not it and abs(pos[id(o)][0] - y) <= 0.004 and pos[id(o)][1] < x and counts[orig[id(o)]] == 1]
            seen[key] = seen.get(key, 0) + 1
            it.label = f"{it.label} ({max(lefts, key=lambda o: pos[id(o)][1]).label})" if lefts else f"{it.label} ({seen[key]})"
        elif it.label == _NO_LABEL:
            seen[key] = seen.get(key, 0) + 1
            it.label = f"{_NO_LABEL} {seen[key]}" if counts[key] > 1 else it.label
    lines = [" ".join(u.text for u in row) for row in _rows_of(tb + rev_hdr + rev_units)]
    return items, lines, bool(zones) or any(it.label.startswith(_GRAPHIC_LABEL) for it in items)


def _value_ok(canon: str, value: str) -> bool:
    """Reject text that clearly cannot be a field value: general notes, issue-status phrases used as a party name, bare labels."""
    v = value.strip()
    if not v or _is_label_text(v) or re.match(r"^\d+\.\s+\D", v) or _NOTE_SENTENCE_RE.search(v) or re.match(r"^NOTES?", v, re.I):
        return False
    if canon == "Date":
        return any(ch.isdigit() for ch in v)
    if canon in {"Project", "Client", "Architect", "Contractors"} and _STATUS_PHRASE_RE.search(v):
        return False
    return True


def _fields_from_items(items: list[TitleBlockItem], filename: str) -> dict[str, str]:
    fields = {k: "" for k in CANONICAL_FIELDS}
    def rank(it: TitleBlockItem) -> int:
        bare = _norm_label(it.label.split(" – ")[-1].split(" (")[0])
        if bare == _norm_label(it.canon):  # "DRAWING TITLE" beats a bare "TITLE" box (often the project name)
            return 0
        return 1 if any(bare == _norm_label(ph) for ph in FIELD_PROTOTYPES.get(it.canon, [])) else 2

    for want in (0, 1, 2):
        for it in items:
            if it.canon and not fields[it.canon] and it.value and rank(it) == want and _value_ok(it.canon, it.value):
                fields[it.canon] = it.value
    revs = [it for it in items if it.label.startswith("Revision table") and it.kind == "text"]
    newest = next((it.value for it in revs if it.latest), revs[0].value if revs else "")
    if newest.count(" | ") >= 1 and any(ch.isdigit() for ch in newest):
        fields["Latest Revision Entry"] = newest
    return fields
