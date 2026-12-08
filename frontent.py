"""
BIM DocuCheck AI — Frontend UI (frontent.py)
--------------------------------------------
All Streamlit UI & HTML/CSS rendering for the Batch Title Block QA tool.
Connects directly to the AI/ML PDF backend in `main.py`.
Run with:  python -m streamlit run frontent.py
"""

from __future__ import annotations

from difflib import SequenceMatcher
from html import escape

import pandas as pd
import streamlit as st

from main import (
    DrawingComparisonResult,
    ExtractedTitleBlock,
    apply_manual_match,
    run_batch_qa_detailed,
)


# ==============================================================================
# 1. HTML / CSS THEME (RED = DIFFERENCE, GREEN = MATCH)
# ==============================================================================

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }
[data-testid="stAppViewContainer"] { background-color: #F4F7FB; }
.block-container { padding-top: 1.35rem !important; padding-bottom: 3rem !important; max-width: 1420px !important; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0B192C 0%, #102542 100%); }
[data-testid="stSidebar"] * { color: #E2E8F0; }

.qa-hero {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #1D4ED8 100%);
    border-radius: 16px; padding: 1.3rem 1.7rem; color: #FFFFFF; margin-bottom: 1.1rem;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.12);
    display: flex; justify-content: space-between; align-items: center; gap: 1.2rem;
}
.qa-hero-eyebrow { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #93C5FD; margin-bottom: 0.25rem; }
.qa-hero-title { font-size: 1.48rem; font-weight: 800; margin: 0; color: #FFFFFF; }
.qa-hero-sub { font-size: 0.86rem; color: #CBD5E1; margin-top: 0.25rem; }
.qa-badge-ai { background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.25); padding: 0.42rem 0.9rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600; white-space: nowrap; }

.qa-kpi { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 0.95rem 1.1rem; box-shadow: 0 1px 3px rgba(15,23,42,0.04); }
.qa-kpi-label { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; }
.qa-kpi-val { font-size: 1.8rem; font-weight: 800; margin: 0.18rem 0; color: #0F172A; }
.qa-kpi-sub { font-size: 0.75rem; color: #475569; }

.qa-upload-hdr { border: 2px dashed #93C5FD; background: linear-gradient(180deg,#F8FAFC 0%,#EFF6FF 100%); border-radius: 12px; padding: 0.85rem 1rem; text-align: center; margin-bottom: 0.45rem; }
.qa-upload-hdr-title { font-weight: 700; color: #1E3A8A; font-size: 0.94rem; }
.qa-upload-hdr-sub { font-size: 0.78rem; color: #475569; margin-top: 0.15rem; }

.qa-card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 1.1rem 1.25rem; box-shadow: 0 1px 3px rgba(15,23,42,0.04); margin-bottom: 1rem; }
.qa-card-hdr { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #E2E8F0; padding-bottom: 0.6rem; margin-bottom: 0.85rem; }
.qa-card-title { font-size: 1rem; font-weight: 700; color: #0F172A; margin: 0; }

.qa-pill { display: inline-flex; align-items: center; gap: 0.3rem; padding: 0.2rem 0.65rem; border-radius: 999px; font-size: 0.74rem; font-weight: 700; white-space: nowrap; }
.qa-pill-green { background: #DCFCE7; color: #166534; border: 1px solid #86EFAC; }
.qa-pill-red { background: #FEE2E2; color: #991B1B; border: 1px solid #FCA5A5; }
.qa-pill-amber { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
.qa-pill-blue { background: #DBEAFE; color: #1E40AF; border: 1px solid #93C5FD; }

.qa-diff-head, .qa-diff-row { display: grid; grid-template-columns: 1.15fr 1.65fr 1.65fr 1.45fr; gap: 0.7rem; padding: 0.7rem 0.9rem; align-items: center; }
.qa-diff-head { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px 10px 0 0; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; }
.qa-diff-row { border-left: 1px solid #E2E8F0; border-right: 1px solid #E2E8F0; border-bottom: 1px solid #E2E8F0; font-size: 0.84rem; }
.qa-diff-row:last-child { border-radius: 0 0 10px 10px; }
.qa-row-green { background: #F0FDF4; border-left: 4px solid #16A34A; }
.qa-row-red { background: #FEF2F2; border-left: 4px solid #DC2626; }

.qa-val-prev { font-family: 'JetBrains Mono', monospace; font-size: 0.79rem; background: #F1F5F9; border: 1px solid #CBD5E1; color: #1E293B; padding: 0.36rem 0.55rem; border-radius: 6px; word-break: break-word; }
.qa-val-green { font-family: 'JetBrains Mono', monospace; font-size: 0.79rem; background: #DCFCE7; border: 1px solid #4ADE80; color: #14532D; font-weight: 600; padding: 0.36rem 0.55rem; border-radius: 6px; word-break: break-word; }
.qa-val-red { font-family: 'JetBrains Mono', monospace; font-size: 0.79rem; background: #FEE2E2; border: 1px solid #F87171; color: #7F1D1D; font-weight: 700; padding: 0.36rem 0.55rem; border-radius: 6px; word-break: break-word; }

.tok-del { background: #FCA5A5; color: #7F1D1D; text-decoration: line-through; padding: 0 2px; border-radius: 3px; }
.tok-ins { background: #FECACA; color: #991B1B; font-weight: 800; border-bottom: 2px solid #DC2626; padding: 0 2px; border-radius: 3px; }
.tok-eq { color: #166534; background: #DCFCE7; padding: 0 1px; border-radius: 2px; }

.qa-table { width: 100%; border-collapse: collapse; font-size: 0.83rem; }
.qa-table th { text-align: left; font-size: 0.71rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; background: #F8FAFC; padding: 0.65rem 0.75rem; border-bottom: 1px solid #E2E8F0; }
.qa-table td { padding: 0.65rem 0.75rem; border-bottom: 1px solid #E2E8F0; vertical-align: middle; }
.qa-mono { font-family: 'JetBrains Mono', monospace; font-weight: 600; font-size: 0.8rem; }
.qa-notice { background: #FFFDFD; border: 1px solid #FECACA; border-left: 4px solid #DC2626; border-radius: 10px; padding: 0.95rem 1.1rem; font-size: 0.84rem; line-height: 1.55; }
</style>
"""


# ==============================================================================
# 2. HTML RENDERING HELPERS
# ==============================================================================

def _token_diff_html(prev_text: str, curr_text: str) -> str:
    """Highlight exact changed tokens in RED and matching tokens in GREEN."""
    a, b = prev_text.split(), curr_text.split()
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, a, b).get_opcodes():
        if tag == "equal":
            parts.append(f'<span class="tok-eq">{escape(" ".join(b[j1:j2]))}</span>')
        elif tag == "replace":
            parts.append(f'<span class="tok-del">{escape(" ".join(a[i1:i2]))}</span>')
            parts.append(f'<span class="tok-ins">{escape(" ".join(b[j1:j2]))}</span>')
        elif tag == "delete":
            parts.append(f'<span class="tok-del">{escape(" ".join(a[i1:i2]))}</span>')
        elif tag == "insert":
            parts.append(f'<span class="tok-ins">{escape(" ".join(b[j1:j2]))}</span>')
    return " ".join(parts)


def render_kpi_row(results: list[DrawingComparisonResult], missing_count: int, elapsed: float) -> None:
    total = len(results)
    passed = sum(1 for r in results if r.overall_status == "PASS")
    diffed = sum(1 for r in results if r.overall_status == "DIFF")
    confirm = sum(1 for r in results if r.overall_status == "NEEDS_CONFIRMATION")
    unpaired = sum(1 for r in results if r.overall_status == "UNPAIRED")
    cards = [
        ("Batch Checked", str(total), f"Processed in {elapsed}s", ""),
        ("All Green (Passed)", str(passed), "Ready for client transmittal", "border-left:4px solid #16A34A;", "color:#166534;"),
        ("Red Differences", str(diffed), "Return to BIM engineer", "border-left:4px solid #DC2626;", "color:#991B1B;"),
        ("Manual Confirm", str(confirm), "Awaiting 1-to-1 confirmation", "border-left:4px solid #2563EB;", "color:#1E40AF;"),
        ("Unmatched / Missing", f"{unpaired} / {missing_count}", "Unmatched new / Unused baselines", "border-left:4px solid #DC2626;", "color:#991B1B;"),
    ]
    for col, spec in zip(st.columns(5), cards):
        label, val, sub, box_st = spec[0], spec[1], spec[2], spec[3]
        val_st = spec[4] if len(spec) > 4 else ""
        with col:
            st.markdown(
                f'<div class="qa-kpi" style="{box_st}"><div class="qa-kpi-label">{label}</div>'
                f'<div class="qa-kpi-val" style="{val_st}">{val}</div>'
                f'<div class="qa-kpi-sub">{sub}</div></div>',
                unsafe_allow_html=True,
            )


def render_batch_table(results: list[DrawingComparisonResult]) -> None:
    rows: list[str] = []
    for r in results:
        if r.overall_status == "PASS":
            pill = '<span class="qa-pill qa-pill-green">✓ PASS (Green)</span>'
            diff_txt = f'<span style="color:#166534;font-weight:700;">0 red · {r.green_count} green</span>'
            matched_col = escape(r.prev_file or "—")
            sub_col = f'{escape(r.pair_method)} ({r.pair_confidence}%)'
        elif r.overall_status == "DIFF":
            pill = f'<span class="qa-pill qa-pill-red">✕ {r.red_count} RED DIFF</span>'
            diff_txt = f'<span style="color:#991B1B;font-weight:700;">{r.red_count} red</span> · <span style="color:#166534;">{r.green_count} green</span>'
            matched_col = escape(r.prev_file or "—")
            sub_col = f'{escape(r.pair_method)} ({r.pair_confidence}%)'
        elif r.overall_status == "NEEDS_CONFIRMATION":
            dwg_diff = "Drawing No. Differs" in r.pair_method or "Mismatch" in r.pair_method
            if dwg_diff:
                pill = '<span class="qa-pill qa-pill-red">✕ UNMATCHED (CONFIRM)</span>'
                diff_txt = '<span style="color:#DC2626;font-weight:700;">UNMATCHED · Drawing No. differs</span>'
            else:
                pill = '<span class="qa-pill qa-pill-blue">⚑ CONFIRM MATCH</span>'
                diff_txt = '<span style="color:#1E40AF;font-weight:600;">Awaiting confirmation</span>'
            matched_col = f'Suggested: {escape(r.suggested_prev_file or "—")}'
            sub_col = f'{escape(r.pair_method)} ({r.pair_confidence}%)'
        else:
            pill = '<span class="qa-pill qa-pill-red">✕ UNMATCHED</span>'
            diff_txt = '<span style="color:#DC2626;font-weight:700;">UNMATCHED · No baseline pair</span>'
            matched_col = '<span style="color:#DC2626;font-weight:700;">UNMATCHED</span>'
            sub_col = escape(r.pair_method)

        rev_prev = r.prev_data.fields.get("Rev", "—") if r.prev_data else "—"
        rev_curr = r.curr_data.fields.get("Rev", "—")
        ext_tag = getattr(r.curr_data, "extraction_method", "pypdf")
        rows.append(
            f'<tr><td class="qa-mono">{escape(r.drawing_no)}</td>'
            f'<td><div style="font-weight:600;">{escape(r.drawing_title)}</div>'
            f'<div style="font-size:0.74rem;color:#64748B;">{escape(r.new_file)} · <span>{escape(ext_tag)}</span></div></td>'
            f'<td style="font-size:0.78rem;">{matched_col}'
            f'<div style="color:#64748B;font-size:0.72rem;">{sub_col}</div></td>'
            f'<td class="qa-mono">{escape(rev_prev or "—")} → {escape(rev_curr or "—")}</td>'
            f'<td>{diff_txt}</td><td>{pill}</td></tr>'
        )

    st.markdown(
        '<div class="qa-card"><div class="qa-card-hdr">'
        '<div><h3 class="qa-card-title">Batch Verification Register</h3>'
        '<span style="font-size:0.78rem;color:#64748B;">Strict 1-to-1 pairing · Red differences and pending confirmations appear first</span></div>'
        f'<span class="qa-pill qa-pill-amber">{len(results)} Drawings Shown</span></div>'
        '<div style="overflow-x:auto;"><table class="qa-table"><thead><tr>'
        '<th>Drawing No.</th><th>Title &amp; New File</th><th>Matched Previous Drawing</th>'
        '<th>Rev</th><th>Red / Green Summary</th><th>Status</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></div>',
        unsafe_allow_html=True,
    )


def render_field_diff_table(res: DrawingComparisonResult) -> None:
    if res.overall_status == "NEEDS_CONFIRMATION":
        if "Drawing No. Differs" in res.pair_method or "Mismatch" in res.pair_method:
            st.error(
                f"UNMATCHED Drawing No. for **{res.new_file}** (`{res.drawing_no}`): "
                f"Suggested file **{res.suggested_prev_file or 'None'}** has a different Drawing No. ({res.pair_confidence}% — {res.pair_method}). "
                "Confirm only if this is a drawing-number typo; otherwise mark Unpaired."
            )
        else:
            st.info(
                f"Manual confirmation required for **{res.new_file}** (`{res.drawing_no}`). "
                f"Suggested baseline: **{res.suggested_prev_file or 'None'}** ({res.pair_confidence}% — {res.pair_method}). "
                "Fields below are shown as extracted only until you confirm a 1-to-1 baseline match above."
            )
    elif res.overall_status == "UNPAIRED":
        st.error(
            f"UNMATCHED: No confident matching previous drawing was found for **{res.new_file}** (`{res.drawing_no}`) in the Baseline Set. "
            "Fields below are shown as extracted only—not compared against a random drawing."
        )
    rows: list[str] = []
    unconfirmed = res.overall_status in {"UNPAIRED", "NEEDS_CONFIRMATION"}
    for f in res.field_diffs:
        if unconfirmed and f.is_match:
            row_cls, box_cls = "qa-diff-row", "qa-val-prev"
            pill = f'<span class="qa-pill qa-pill-amber">◌ {escape(f.category)}</span>'
        else:
            row_cls = "qa-diff-row qa-row-green" if f.is_match else "qa-diff-row qa-row-red"
            box_cls = "qa-val-green" if f.is_match else "qa-val-red"
            pill = (
                f'<span class="qa-pill qa-pill-green">✓ {escape(f.category)}</span>'
                if f.is_match
                else f'<span class="qa-pill qa-pill-red">✕ {escape(f.category)}</span>'
            )
        if f.is_match:
            curr_html = escape(f.current_val)
        elif f.field_name in {"Drawing No.", "Rev", "Project No.", "Scale"} or (" " not in f.previous_val.strip() and " " not in f.current_val.strip()):
            curr_html = f'<span class="tok-ins">{escape(f.current_val)}</span>'
        else:
            curr_html = _token_diff_html(f.previous_val, f.current_val)
        rows.append(
            f'<div class="{row_cls}">'
            f'<div style="font-weight:700;color:#0F172A;">{escape(f.field_name)}</div>'
            f'<div class="qa-val-prev">{escape(f.previous_val or "—")}</div>'
            f'<div class="{box_cls}">{curr_html}</div>'
            f'<div>{pill}<div style="font-size:0.73rem;color:#475569;margin-top:0.2rem;">{escape(f.note)}</div></div>'
            '</div>'
        )

    status_pill = (
        '<span class="qa-pill qa-pill-green">● ALL GREEN — READY FOR CLIENT</span>'
        if res.overall_status == "PASS"
        else (
            f'<span class="qa-pill qa-pill-red">▲ {res.red_count} RED DIFFERENCES FOUND</span>'
            if res.overall_status == "DIFF"
            else (
                (
                    '<span class="qa-pill qa-pill-red">✕ UNMATCHED — CONFIRM OR UNPAIR</span>'
                    if ("Drawing No. Differs" in res.pair_method or "Mismatch" in res.pair_method)
                    else '<span class="qa-pill qa-pill-blue">⚑ MANUAL CONFIRMATION REQUIRED</span>'
                )
                if res.overall_status == "NEEDS_CONFIRMATION"
                else '<span class="qa-pill qa-pill-red">✕ UNMATCHED — NO BASELINE MATCH</span>'
            )
        )
    )
    prev_label = res.prev_file or (f"Suggested: {res.suggested_prev_file}" if res.suggested_prev_file else "None (Unmatched)")
    ext_method = getattr(res.curr_data, "extraction_method", "pypdf")
    st.markdown(
        '<div class="qa-card"><div class="qa-card-hdr">'
        f'<div><h3 class="qa-card-title">Title Block Red / Green Comparison · {escape(res.drawing_no)}</h3>'
        f'<div style="font-size:0.8rem;color:#64748B;">New: <strong>{escape(res.new_file)}</strong> ({escape(ext_method)}) &nbsp;|&nbsp; '
        f'Previous: <strong>{escape(prev_label)}</strong> ({escape(res.pair_method)}, {res.pair_confidence}%)</div></div>'
        f'{status_pill}</div>'
        '<div class="qa-diff-head"><div>Title Block Field</div><div>Previous Approved Drawing</div>'
        '<div>New BIM Submission (Red = Diff, Green = Match)</div><div>AI QA Result</div></div>'
        + "".join(rows) + '</div>',
        unsafe_allow_html=True,
    )


def render_raw_line_diff(res: DrawingComparisonResult) -> None:
    if not res.extra_line_diffs:
        return
    ordered = sorted(res.extra_line_diffs, key=lambda x: (1 if x[2] else 0))[:80]
    rows = []
    for prev_ln, curr_ln, ok in ordered:
        row_cls = "qa-diff-row qa-row-green" if ok else "qa-diff-row qa-row-red"
        curr_cls = "qa-val-green" if ok else "qa-val-red"
        pill = '<span class="qa-pill qa-pill-green">✓ Identical</span>' if ok else '<span class="qa-pill qa-pill-red">✕ Changed / Missing</span>'
        curr_html = escape(curr_ln) if ok else _token_diff_html(prev_ln, curr_ln)
        rows.append(
            f'<div class="{row_cls}"><div style="font-size:0.76rem;font-weight:600;color:#475569;">Title Block Line</div>'
            f'<div class="qa-val-prev">{escape(prev_ln)}</div><div class="{curr_cls}">{curr_html}</div><div>{pill}</div></div>'
        )
    st.markdown(
        '<div class="qa-card"><div class="qa-card-hdr">'
        '<div><h3 class="qa-card-title">Full Title Block &amp; Revision Region Line Scan</h3>'
        '<span style="font-size:0.78rem;color:#64748B;">Every text line extracted from bottom-right Title Block box</span></div>'
        f'<span class="qa-pill qa-pill-amber">{len(ordered)} Lines Compared</span></div>'
        '<div class="qa-diff-head"><div>Region</div><div>Previous Drawing Line</div><div>Current Drawing Line</div><div>Status</div></div>'
        + "".join(rows) + '</div>',
        unsafe_allow_html=True,
    )


def render_correction_notice(res: DrawingComparisonResult) -> None:
    red_items = [f for f in res.field_diffs if not f.is_match]
    bullets = "".join(
        f'<li><strong>{escape(f.field_name)}:</strong> Found <span style="color:#991B1B;font-weight:700;">{escape(f.current_val)}</span> '
        f'(Previous: <code>{escape(f.previous_val)}</code>) — {escape(f.note)}</li>'
        for f in red_items
    ) or "<li>No structured differences detected; inspect raw title block lines above.</li>"
    st.markdown(
        '<div class="qa-notice">'
        '<div style="font-size:0.73rem;font-weight:700;color:#991B1B;margin-bottom:0.35rem;">AUTO-GENERATED CORRECTION NOTICE FOR BIM ENGINEER</div>'
        f'<div><strong>Subject:</strong> [Title Block QA Failed] {escape(res.drawing_no)} ({escape(res.new_file)})</div>'
        '<hr style="border:none;border-top:1px solid #FECACA;margin:0.55rem 0;">'
        f'<p style="margin:0 0 0.4rem 0;">Automated comparison against <strong>{escape(res.prev_file or "baseline")}</strong> flagged <strong>{res.red_count} issue(s)</strong> before client submission:</p>'
        f'<ul style="margin:0 0 0.25rem 1.2rem;padding:0;">{bullets}</ul></div>',
        unsafe_allow_html=True,
    )


def render_manual_confirmation_panel(
    results: list[DrawingComparisonResult],
    prev_docs: list[ExtractedTitleBlock],
    require_rev_increment: bool,
) -> None:
    pending = [r for r in results if r.overall_status == "NEEDS_CONFIRMATION"]
    unpaired = [r for r in results if r.overall_status == "UNPAIRED"]
    if not pending and not (unpaired and prev_docs):
        return

    claimed_by_other = {r.prev_index for r in results if r.prev_index is not None}
    available_indices = [j for j in range(len(prev_docs)) if j not in claimed_by_other]

    if pending:
        st.markdown("### Manual Confirmation Required (1-to-1 Matching)")
        st.caption("These drawings did not meet auto-match certainty or had ambiguous candidates. Confirm or unpair each drawing below before comparing.")
        for r in pending:
            with st.container(border=True):
                c1, c2, c3 = st.columns([1.4, 1.5, 1.1])
                with c1:
                    st.markdown(f"**New Drawing:** `{r.new_file}`")
                    st.caption(
                        f"Drawing No.: `{r.curr_data.fields.get('Drawing No.') or '—'}` · "
                        f"Title: `{r.curr_data.fields.get('Drawing Title') or '—'}` · "
                        f"Rev: `{r.curr_data.fields.get('Rev') or '—'}`"
                    )
                    if "Drawing No. Differs" in r.pair_method or "Mismatch" in r.pair_method:
                        sug_dwg = (
                            prev_docs[r.suggested_prev_index].fields.get("Drawing No.", "—")
                            if r.suggested_prev_index is not None and r.suggested_prev_index < len(prev_docs)
                            else "—"
                        )
                        st.markdown(
                            f'<div style="color:#DC2626;font-weight:700;font-size:0.8rem;">'
                            f'✕ UNMATCHED: Drawing No. differs ({escape(r.curr_data.fields.get("Drawing No.") or "—")} vs {escape(sug_dwg)})'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                with c2:
                    opts: list[int | None] = [None] + available_indices
                    default_idx = 0
                    if r.suggested_prev_index in available_indices:
                        default_idx = opts.index(r.suggested_prev_index)
                    elif r.candidate_matches:
                        for cand in r.candidate_matches:
                            if cand.prev_index in available_indices:
                                default_idx = opts.index(cand.prev_index)
                                break

                    def _fmt(j: int | None, res_item: DrawingComparisonResult = r) -> str:
                        if j is None:
                            return "— Keep Unpaired —"
                        p = prev_docs[j]
                        cand = next((c for c in res_item.candidate_matches if c.prev_index == j), None)
                        tag = f" · Suggested ({cand.confidence}%)" if cand else ""
                        return f"{p.filename} [{p.fields.get('Drawing No.') or 'No Dwg#'} | {p.fields.get('Drawing Title') or 'No Title'}]{tag}"

                    chosen_prev = st.selectbox(
                        f"Assign Previous Drawing for {r.new_file}",
                        opts,
                        index=default_idx,
                        format_func=_fmt,
                        key=f"confirm_sel_{r.curr_index}_{r.new_file}",
                    )
                with c3:
                    st.markdown("<div style='height:1.55rem;'></div>", unsafe_allow_html=True)
                    b1, b2 = st.columns(2)
                    with b1:
                        if st.button("✓ Confirm", key=f"confirm_btn_{r.curr_index}_{r.new_file}", type="primary", use_container_width=True, disabled=(chosen_prev is None)):
                            try:
                                new_res, new_missing = apply_manual_match(results, prev_docs, r.curr_index, chosen_prev, require_rev_increment)
                                st.session_state.qa_results = new_res
                                st.session_state.missing_baselines = new_missing
                                st.rerun()
                            except ValueError as exc:
                                st.error(str(exc))
                    with b2:
                        if st.button("✕ Unpair", key=f"unpair_btn_{r.curr_index}_{r.new_file}", use_container_width=True):
                            new_res, new_missing = apply_manual_match(results, prev_docs, r.curr_index, None, require_rev_increment)
                            st.session_state.qa_results = new_res
                            st.session_state.missing_baselines = new_missing
                            st.rerun()

    if unpaired and available_indices:
        with st.expander(f"Optional: Manually Pair Unpaired Drawings ({len(unpaired)} unpaired, {len(available_indices)} unused baselines)"):
            for r in unpaired:
                c1, c2, c3 = st.columns([1.4, 1.8, 0.8])
                with c1:
                    st.markdown(f"**`{r.new_file}`** (`{r.drawing_no}`)")
                with c2:
                    chosen_prev = st.selectbox(
                        f"Manual baseline for {r.new_file}",
                        [None] + available_indices,
                        format_func=lambda j: "— Keep Unpaired —" if j is None else f"{prev_docs[j].filename} [{prev_docs[j].fields.get('Drawing No.') or 'No Dwg#'}]",
                        key=f"manual_unpaired_sel_{r.curr_index}_{r.new_file}",
                        label_visibility="collapsed",
                    )
                with c3:
                    if st.button("Pair & Check", key=f"manual_unpaired_btn_{r.curr_index}_{r.new_file}", use_container_width=True, disabled=(chosen_prev is None)):
                        try:
                            new_res, new_missing = apply_manual_match(results, prev_docs, r.curr_index, chosen_prev, require_rev_increment)
                            st.session_state.qa_results = new_res
                            st.session_state.missing_baselines = new_missing
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))


# ==============================================================================
# 3. MAIN STREAMLIT PAGE FLOW
# ==============================================================================

def run_app() -> None:
    st.set_page_config(page_title="BIM DocuCheck AI · Batch Title Block QA", page_icon="📐", layout="wide", initial_sidebar_state="expanded")
    st.markdown(APP_CSS, unsafe_allow_html=True)

    st.session_state.setdefault("qa_results", None)
    st.session_state.setdefault("prev_docs", [])
    st.session_state.setdefault("missing_baselines", [])
    st.session_state.setdefault("last_elapsed", 0.0)
    st.session_state.setdefault("batch_run_id", 0)
    st.session_state.setdefault("last_req_inc", False)
    if st.session_state.qa_results and any(
        d.category == "Stale Revision"
        for r in st.session_state.qa_results
        for d in getattr(r, "field_diffs", [])
    ):
        st.session_state.qa_results = None

    with st.sidebar:
        st.markdown(
            '<div style="background:rgba(255,255,255,0.07);border:1px solid rgba(255,255,255,0.12);border-radius:12px;padding:1rem;margin-bottom:1rem;">'
            '<div style="font-size:0.68rem;font-weight:700;letter-spacing:0.08em;color:#93C5FD;">FRONTEND + AI BACKEND</div>'
            '<div style="font-size:1.15rem;font-weight:800;color:#FFF;margin-top:0.2rem;">BIM DocuCheck AI</div>'
            '<div style="font-size:0.77rem;color:#94A3B8;margin-top:0.2rem;">10–500 Drawing Batch QA</div></div>',
            unsafe_allow_html=True,
        )
        require_rev_increment = False
        show_raw_lines = st.toggle("Show Full Title Block Line Scan", value=True)
        st.markdown("---")
        st.markdown(
            '<div style="font-size:0.78rem;color:#CBD5E1;line-height:1.5;">'
            '<strong>Color Legend</strong><br>'
            '<span style="color:#4ADE80;font-weight:700;">■ GREEN</span> = Exact Match / Valid Rev Increment<br>'
            '<span style="color:#F87171;font-weight:700;">■ RED</span> = Mismatch / Unmatched / Missing</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="qa-hero"><div>'
        '<div class="qa-hero-eyebrow">Automated Documentation Team QA · frontent.py + main.py</div>'
        '<h1 class="qa-hero-title">Batch Drawing Title Block Comparison Engine</h1>'
        '<div class="qa-hero-sub">Drop Previous Approved Drawings and 10–500 New BIM Submissions. '
        'Matches show <strong style="color:#86EFAC;">GREEN</strong>; differences highlight in <strong style="color:#FCA5A5;">RED</strong>.</div>'
        '</div><div class="qa-badge-ai">Ready for 10–500 PDFs</div></div>',
        unsafe_allow_html=True,
    )

    u1, u2 = st.columns(2)
    with u1:
        st.markdown('<div class="qa-upload-hdr"><div class="qa-upload-hdr-title">1. Previous Approved Drawings (Baseline Set)</div><div class="qa-upload-hdr-sub">Drop previous client-issued PDFs to compare against</div></div>', unsafe_allow_html=True)
        prev_uploads = st.file_uploader("Previous Approved Drawings", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed", key="prev_pdfs")
    with u2:
        st.markdown('<div class="qa-upload-hdr"><div class="qa-upload-hdr-title">2. New BIM Engineer Submissions (Current Batch)</div><div class="qa-upload-hdr-sub">Drop 10–500 drawings to auto-check before sending to client</div></div>', unsafe_allow_html=True)
        curr_uploads = st.file_uploader("New BIM Submissions", type=["pdf"], accept_multiple_files=True, label_visibility="collapsed", key="curr_pdfs")

    prev_list = prev_uploads or []
    curr_list = curr_uploads or []

    c_btn, c_info = st.columns([1.2, 2.8])
    with c_btn:
        run_clicked = st.button(f"🔍 Run AI Title Block Check ({len(curr_list)} new vs {len(prev_list)} prev)", type="primary", use_container_width=True, disabled=(len(curr_list) == 0))
    with c_info:
        if not curr_list:
            st.info("Upload at least 1 New BIM Submission PDF (and Previous Baseline PDFs) to run automated Title Block QA.")

    if run_clicked and curr_list:
        prog = st.progress(0.0, text="Starting parallel spatial PDF extraction...")
        try:
            results, missing_baselines, prev_docs, _curr_docs, elapsed = run_batch_qa_detailed(
                [(f.name, f.getvalue()) for f in prev_list],
                [(f.name, f.getvalue()) for f in curr_list],
                require_rev_increment=require_rev_increment,
                progress_cb=lambda done, total, msg: prog.progress(min(1.0, done / max(total, 1)), text=f"{msg} ({done}/{total})"),
            )
            st.session_state.qa_results = results
            st.session_state.prev_docs = prev_docs
            st.session_state.missing_baselines = missing_baselines
            st.session_state.last_elapsed = elapsed
            st.session_state.last_req_inc = require_rev_increment
            st.session_state.batch_run_id += 1
        except Exception as exc:
            st.error(f"Batch QA failed while processing uploaded drawings: {exc}")
        finally:
            prog.empty()

    results: list[DrawingComparisonResult] | None = st.session_state.qa_results
    if not results:
        return

    render_kpi_row(results, len(st.session_state.missing_baselines), st.session_state.last_elapsed)
    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

    export_rows = [
        {
            "Drawing No": r.drawing_no, "Drawing Title": r.drawing_title,
            "New File": r.new_file, "Previous File": r.prev_file or "",
            "Suggested Previous File": r.suggested_prev_file or "",
            "Match Status": r.match_status, "Pair Confidence (%)": r.pair_confidence,
            "Extraction": getattr(r.curr_data, "extraction_method", "pypdf"),
            "Status": "UNMATCHED" if r.overall_status == "UNPAIRED" else r.overall_status,
            "Red Issues": r.red_count, "Green Matches": r.green_count,
            "Issue Details": "; ".join(f"{f.field_name}: {f.note}" for f in r.field_diffs if not f.is_match),
        }
        for r in results
    ]
    csv_bytes = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8")

    f1, f2, f3 = st.columns([1.5, 1, 1])
    with f1:
        q = st.text_input("Filter batch by Drawing No., Title, or Filename", placeholder="e.g. DRG-106, RCP...")
    with f2:
        status_filter = st.selectbox("Filter Status", ["All", "Red Differences Only", "All Green Passed", "Needs Confirmation", "Unmatched"])
    with f3:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        st.download_button("⬇ Download Batch QA Report (CSV)", data=csv_bytes, file_name="bim_titleblock_qa_report.csv", mime="text/csv", use_container_width=True)

    q_low = q.strip().lower()
    filtered = [
        r for r in results
        if not (status_filter == "Red Differences Only" and r.overall_status != "DIFF")
        and not (status_filter == "All Green Passed" and r.overall_status != "PASS")
        and not (status_filter == "Needs Confirmation" and r.overall_status != "NEEDS_CONFIRMATION")
        and not (status_filter == "Unmatched" and r.overall_status != "UNPAIRED")
        and (not q_low or q_low in f"{r.drawing_no} {r.drawing_title} {r.new_file} {r.prev_file or ''} {r.suggested_prev_file or ''}".lower())
    ]
    render_batch_table(filtered)

    render_manual_confirmation_panel(results, st.session_state.prev_docs, st.session_state.last_req_inc)

    if st.session_state.missing_baselines:
        st.warning(f"Baseline sheets unused / missing from Current batch ({len(st.session_state.missing_baselines)}): " + ", ".join(m.filename for m in st.session_state.missing_baselines[:25]))

    st.markdown("### Inspect Selected Drawing (Red vs. Green Title Block Details)")
    status_icons = {"DIFF": "🔴", "PASS": "🟢", "NEEDS_CONFIRMATION": "🔴", "UNPAIRED": "🔴"}
    sel_labels = [
        f"{status_icons.get(r.overall_status, '🔴')} "
        f"{r.drawing_no} · {r.new_file} ({'UNMATCHED' if r.overall_status == 'UNPAIRED' else r.overall_status}: {r.red_count} red / {r.green_count} green)"
        for r in results
    ]
    sel_idx = st.selectbox(
        "Choose Drawing to Inspect",
        range(len(results)),
        format_func=lambda i: sel_labels[i] if 0 <= i < len(sel_labels) else "",
        key=f"inspect_select_{st.session_state.batch_run_id}",
    )
    if sel_idx is None or not (0 <= sel_idx < len(results)):
        sel_idx = 0
    chosen = results[sel_idx]
    for w in chosen.curr_data.warnings:
        st.warning(f"{chosen.new_file}: {w}")

    render_field_diff_table(chosen)
    if chosen.overall_status == "DIFF":
        render_correction_notice(chosen)
        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
    if show_raw_lines:
        render_raw_line_diff(chosen)


if __name__ == "__main__":
    run_app()
