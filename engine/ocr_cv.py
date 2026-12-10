"""OpenCV rendering, grid cell detection, and WinRT/Tesseract OCR utilities."""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
from typing import Any

import cv2
import numpy as np

from engine.labels import _in_box, _is_val_tok
from engine.models import TextToken, TitleBlockBox, _IGNORED_HEADER_RE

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


def _fix_ocr_code(text: str) -> str:
    """Undo the letter-for-digit swaps OCR makes in short codes: 'Kl' -> 'K1', 'RB-A-IOI' -> 'RB-A-101'."""
    t = text.strip()
    if re.fullmatch(r"[A-Z]{1,3}-?[l|]{1,2}", t):  # revision code: capitals followed by a lower-case L
        return re.sub(r"[l|]", "1", t)
    if " " not in t and "-" in t and re.fullmatch(r"[A-Za-z0-9|\-]+", t):
        parts = t.split("-")
        fixed = [
            p.translate(_OCR_DIGITS) if re.fullmatch(r"[IOl|0-9]{2,}", p) and (len(p) >= 3 or any(ch.isdigit() for ch in p)) else p
            for p in parts
        ]
        if fixed != parts and sum(1 for p in fixed if p) >= 3:
            return "-".join(fixed)
    return text


_OCR_DIGITS = str.maketrans({"I": "1", "l": "1", "|": "1", "O": "0"})


def _sentinel(height: int) -> np.ndarray:
    (tw, th), base = cv2.getTextSize("ITEM", cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
    img = np.full((th + base + 8, tw + 8, 3), 255, np.uint8)
    cv2.putText(img, "ITEM", (4, th + 4), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2, cv2.LINE_AA)
    sc = height / img.shape[0]
    return cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)


def _read_short_cell_values(bgr: np.ndarray, boxes: list[TitleBlockBox], tokens: list[TextToken]) -> list[TextToken]:
    """Read the values whole-page OCR dropped from title block cells that show a label and nothing else.

    The OCR engine ignores a short word standing alone ("K1", "-KR"), so each unread text line is cut out and
    recognised between two known words, which makes the engine treat it as part of a sentence.
    """
    ih, iw = bgr.shape[:2]
    cells = sorted(
        [
            b for b in boxes
            if b.x2 >= 0.55 and b.y1 <= 0.65 and (b.x2 - b.x1) <= 0.42 and (b.y2 - b.y1) <= 0.22
            and any(_in_box(t, b) for t in tokens) and not any(_is_val_tok(t) for t in tokens if _in_box(t, b))
        ],
        key=lambda b: (b.y1, -b.x1),
    )[:16]
    line_h, gap, pad = 48, 40, 60
    mark = _sentinel(line_h)
    strips: list[tuple[int, int, int, float, float, np.ndarray]] = []  # y start, y end, value x start, page x, page y, image
    cur_y = 0
    for b in cells:
        px1, px2 = max(0, int(b.x1 * iw) + 3), min(iw, int(b.x2 * iw) - 3)
        py1, py2 = max(0, int((1.0 - b.y2) * ih) + 3), min(ih, int((1.0 - b.y1) * ih) - 3)
        if px2 - px1 < 20 or py2 - py1 < 12:
            continue
        crop = bgr[py1:py2, px1:px2]
        ink = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) < 160
        filled = list(ink.any(axis=1)) + [False]
        start = None
        for i, on in enumerate(filled):
            if on and start is None:
                start = i
            elif not on and start is not None:
                s, e, start = start, i, None
                y_mid = 1.0 - (py1 + (s + e) / 2) / ih
                if e - s < 6 or e - s > 0.7 * (py2 - py1) or any(_in_box(t, b) and abs(t.y - y_mid) <= (e - s) / ih for t in tokens):
                    continue  # speck or border, a picture, or a line the page OCR already read
                cols = np.where(ink[s:e].any(axis=0))[0]
                line = crop[max(0, s - 2):e + 2, max(0, int(cols[0]) - 2):int(cols[-1]) + 3]
                sc = line_h / line.shape[0]
                line = cv2.resize(line, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)[:line_h]
                if line.shape[1] > 1600:
                    continue
                row = np.full((line_h, mark.shape[1] * 2 + gap * 2 + line.shape[1], 3), 255, np.uint8)
                row[:mark.shape[0], :mark.shape[1]] = mark[:line_h]
                vx = mark.shape[1] + gap
                row[:line.shape[0], vx:vx + line.shape[1]] = line
                row[:mark.shape[0], vx + line.shape[1] + gap:] = mark[:line_h]
                strips.append((cur_y + pad, cur_y + pad + line_h, vx + pad, (px1 + int(cols[0])) / iw, y_mid, row))
                cur_y += line_h + 2 * pad
    if not strips:
        return []
    strips = strips[:24]
    canvas = np.full((strips[-1][1] + pad, max(s[5].shape[1] for s in strips) + 2 * pad, 3), 255, np.uint8)
    for ys, ye, _vx, _x, _y, row in strips:
        canvas[ys:ye, pad:pad + row.shape[1]] = row
    found: list[TextToken] = []
    words = _ocr_bgr_words(canvas)
    for ys, ye, vx, x, y, row in strips:
        v_end = vx + row.shape[1] - 2 * (mark.shape[1] + gap)
        got = sorted(
            [w for w in words if ys - 10 <= float(w.get("py", -1)) <= ye + 10 and vx - gap / 2 <= (float(w["px"]) + float(w["pxr"])) / 2 <= v_end + gap / 2],
            key=lambda w: float(w["px"]),
        )
        if txt := " ".join(str(w["text"]) for w in got).strip():
            found.append(TextToken(x, y, txt))
    return found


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
