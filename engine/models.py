"""Shared constants, regex patterns, and dataclasses for BIM DocuCheck AI."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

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
    (fn, re.compile(rf"^{re.escape(ph)}(?!\s+[-–—]\s)[\s.:@\-]+(.+)$", re.I))  # "ARCHITECTURE - FOR COORDINATION" is a description, not label + value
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
_LABEL_SUFFIX_WORDS = {"name", "names", "no", "number", "num", "nr", "code", "ref"}
_PROTOTYPE_PHRASES = {ph for ps in FIELD_PROTOTYPES.values() for ph in ps}
_LABEL_FRAGMENTS = {"BY", "CHK", "DATE", "NO", "NO.", "REV", "DESCRIPTION", "SL.NO", "KEYPLAN", "KEY PLAN", "ZONE", "YES", "DESIGNER", "COLOR", "COLOUR", "LEGEND", "SYMBOL", "SYMBOLS", "NOTE", "NOTES"}
_REV_INVALID_WORDS = {"A0", "A1", "A2", "A3", "A4", "BY", "CHK", "CHK'D", "CHKD", "APP", "APP'D", "APPD", "DATE", "REV", "NO", "PLAN", "NONE", "TITLE", "SCALE", "SHEET", "STATUS", "DRAWN", "DESIGN", "CHECKED"}
_NOTE_SENTENCE_RE = re.compile(r"\b(tolerances?|shall\s+be|unless\s+noted|verify\s+on\s+site|all\s+dimensions|do\s+not\s+scale|refer\s+to)\b", re.I)
_STATUS_PHRASE_RE = re.compile(
    r"^(?:issued\s+)?for\s+(?:co-?ordination|construction|approval|review|information|tender|comment|comments|discussion|pricing|permit)|^not\s+for\s+construction",
    re.I,
)
_FILE_VALUE_RE = re.compile(r"(BIM\s*360://|\\\\|/|\.(?:rvt|dwg|dgn|dxf|pdf|nwd|ifc)\b)", re.I)
MANDATORY_FIELDS = {"Drawing No.", "Drawing Title", "Rev"}
_REV_TAG_RE = re.compile(r"(?:[\s._\-]+(?:rev|r|v|ver|issue|copy|new|prev|old|baseline|current|final|approved)[\s._\-]*[a-z0-9]{0,4}|\s*\((?:\d+|[a-z])\))$", re.I)
_CANDIDATE_MIN_SCORE, _AUTO_MATCH_MIN_SCORE, _AMBIGUITY_MARGIN = 52.0, 78.0, 6.0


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
class TitleBlockItem:
    label: str
    value: str
    kind: str = "text"
    canon: str = ""
    sig: str = ""
    latest: bool = False  # newest row of the revision table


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
    items: list[Any] = field(default_factory=list)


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
    ref_prev_index: int | None = None
    ref_prev_file: str | None = None


@dataclass
class _PairDecision:
    curr_index: int
    prev_index: int | None
    confidence: float
    method: str
    match_status: str
    candidates: list[MatchCandidate]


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
