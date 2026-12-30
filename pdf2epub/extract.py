"""Deterministic PDF feature extractor, glyph decoder, and geometry profiler.

Extracts purely numeric/boolean structural observations (`obs`) for every visual block
or diagram region on a page—zero copyrighted text or publisher names leak into `obs`.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import pymupdf

# Known Type 1 PostScript glyph names -> Unicode for TeX/math fonts lacking ToUnicode.
PS_GLYPH_TO_UNICODE: dict[str, str] = {
    "g1": "g",
    "equal": "=",
    "plus": "+",
    "minus": "−",
    "less": "<",
    "greater": ">",
    "parenleft": "(",
    "parenright": ")",
    "bracketleft": "[",
    "bracketright": "]",
    "braceleft": "{",
    "braceright": "}",
    "colon": ":",
    "semicolon": ";",
    "comma": ",",
    "period": ".",
    "slash": "/",
    "backslash": "\\",
    "bar": "|",
    "asterisk": "*",
    "asteriskmath": "∗",
    "multiply": "×",
    "divide": "÷",
    "plusminus": "±",
    "lessequal": "≤",
    "greaterequal": "≥",
    "notequal": "≠",
    "equivalence": "≡",
    "approxequal": "≈",
    "arrowright": "→",
    "arrowleft": "←",
    "arrowboth": "↔",
    "arrowdblright": "⇒",
    "arrowdblleft": "⇐",
    "arrowdblboth": "⇔",
    "mapsto": "↦",
    "element": "∈",
    "notelement": "∉",
    "propersubset": "⊂",
    "reflexsubset": "⊆",
    "propersuperset": "⊃",
    "reflexsuperset": "⊇",
    "intersection": "∩",
    "union": "∪",
    "emptyset": "∅",
    "varnothing": "∅",
    "infinity": "∞",
    "universal": "∀",
    "existential": "∃",
    "logicaland": "∧",
    "logicalor": "∨",
    "logicalnot": "¬",
    "circlemultiply": "⊗",
    "circleplus": "⊕",
    "cdot": "·",
    "periodcentered": "·",
    "bullet": "•",
    "ellipsis": "…",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "epsilon1": "ε",
    "zeta": "ζ",
    "eta": "η",
    "theta": "θ",
    "iota": "ι",
    "kappa": "κ",
    "lambda": "λ",
    "mu": "μ",
    "nu": "ν",
    "xi": "ξ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "upsilon": "υ",
    "phi": "φ",
    "phi1": "ϕ",
    "chi": "χ",
    "psi": "ψ",
    "omega": "ω",
    "Gamma": "Γ",
    "Delta": "Δ",
    "Theta": "Θ",
    "Lambda": "Λ",
    "Xi": "Ξ",
    "Pi": "Π",
    "Sigma": "Σ",
    "Phi": "Φ",
    "Psi": "Ψ",
    "Omega": "Ω",
    "llbracket": "⟦",
    "rrbracket": "⟧",
    "fatsemi": "⨟",
}

# Known per-font custom-encoding fixes verified across pdfTeX / newpxmath / Computer Modern.
FONT_CHAR_FIXES: dict[str, dict[str, str]] = {
    "Pxmia": {"1": "g"},
    "zplx-regular": {"\x03": "="},
    "stmary10": {"#": "⨟", "J": "⟦", "K": "⟧", "M": "⦆"},
    "stmary7": {"#": "⨟", "J": "⟦", "K": "⟧", "M": "⦆"},
    "pxsys": {"\x9c": "∅"},
}

LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "ft",
        "\ufb06": "st",
    }
)

MONO_FONT_RE = re.compile(
    r"(mono|courier|consolas|code|cmtt|lmtt|txtt|pxtt|inconsolata|menlo|fira.*code|ubuntu.*mono|dejavusansmono)",
    re.IGNORECASE,
)
MATH_EXT_FONT_RE = re.compile(r"(cmex|euex|txex|pxex|mathx|mathex)", re.IGNORECASE)
MATH_SYM_FONT_RE = re.compile(
    r"(cmsy|cmmi|eufm|eurm|eusm|msam|msbm|pxmia|pxsys|txsy|stmary|zplx|symbol)", re.IGNORECASE
)
CAPTION_RE = re.compile(
    r"^(Figure|Fig\.?|Table|Listing|Algorithm|Diagram|Plate|Chart)\s+[A-Z0-9]+([.\-]\d+)*\b",
    re.IGNORECASE,
)
ENV_KW_RE = re.compile(
    r"^(Definition|Theorem|Lemma|Proposition|Corollary|Example|Exercise|Remark|Note|Tip|"
    r"Warning|Caution|Proof|Project|Concept|Axiom|Problem|Claim|Observation|Sidebar|"
    r"Rough\s+idea|Application|Case\s+study)\b",
    re.IGNORECASE,
)
SECTION_NUM_RE = re.compile(
    r"^((Chapter|Part|Appendix|Section)\s+[A-Z0-9IVX]+|\d+(\.\d+){0,3}\.?)\s+\S",
    re.IGNORECASE,
)
ENUM_RE = re.compile(r"^(\(?\d{1,3}[.)]|\(?[a-zA-Z][.)]|\[[0-9A-Za-z]{1,6}\])\s+\S")
BULLET_RE = re.compile(r"^[•◦▪▫●○■□▸▹►–—\-\*]\s+\S")
FN_NUM_RE = re.compile(r"^(\d{1,3})[.)]?\s+\S")
PAGE_NUM_RE = re.compile(r"^(\d{1,4}|[ivxlcdm]{1,6}|[IVXLCDM]{1,6})$")
CODE_TOKEN_RE = re.compile(
    r"(\b(def|class|import|from|return|template|typename|struct|requires|const|void|int|for|while|if|elif|else|public|private|fn|let|var)\b|"
    r"::|->|==|!=|<=|>=|\{\s*$|\}\s*$|;\s*$|\(\s*\)|\[.*\]\s*=)"
)
DEF_EQ_RE = re.compile(r"(=\s*def\.|≔|≜|:\s*=)")
DUP_PFB_RE = re.compile(rb"dup\s+(\d+)\s+/([A-Za-z0-9_.]+)\s+put")


def base_font(font_name: str) -> str:
    """Strip 6-char PDF subset prefix (e.g., `ABCDEF+CMR10` -> `CMR10`)."""
    if "+" in font_name and len(font_name.split("+", 1)[0]) == 6:
        return font_name.split("+", 1)[1]
    return font_name


def is_mono_font(font_name: str) -> bool:
    return bool(MONO_FONT_RE.search(base_font(font_name)))


def is_math_ext_font(font_name: str) -> bool:
    return bool(MATH_EXT_FONT_RE.search(base_font(font_name)))


def is_math_sym_font(font_name: str) -> bool:
    return bool(MATH_SYM_FONT_RE.search(base_font(font_name)))


def build_doc_font_maps(doc: pymupdf.Document) -> dict[str, dict[int, str]]:
    """Inspect embedded Type 1 `.pfb` streams to auto-build codepoint -> Unicode maps."""
    maps: dict[str, dict[int, str]] = {}
    seen_xrefs: set[int] = set()
    sample_pages = min(len(doc), 40)
    step = max(1, len(doc) // sample_pages) if sample_pages else 1

    for pno in range(0, len(doc), step):
        for finfo in doc[pno].get_fonts(full=True):
            xref = finfo[0]
            if xref in seen_xrefs or xref <= 0:
                continue
            seen_xrefs.add(xref)
            bname = base_font(finfo[3])
            try:
                _, ext, _, content = doc.extract_font(xref)
            except (RuntimeError, ValueError, OSError):
                content, ext = b"", ""
            if not content or ext not in {"pfb", "pfa", "t1"}:
                continue
            fmap: dict[int, str] = {}
            for m in DUP_PFB_RE.finditer(content[:65536]):
                code = int(m.group(1))
                gname = m.group(2).decode("ascii", errors="ignore")
                if gname in PS_GLYPH_TO_UNICODE:
                    fmap[code] = PS_GLYPH_TO_UNICODE[gname]
            if fmap:
                maps[bname] = fmap
    return maps


def decode_span_text(font_name: str, raw: str, font_maps: dict[str, dict[int, str]]) -> str:
    """Decode TeX/custom-encoded glyphs, normalize ligatures, and clean CMSY overlays."""
    bname = base_font(font_name)
    text = raw.translate(LIGATURE_MAP)

    # Apply verified explicit per-font fixes first.
    if bname in FONT_CHAR_FIXES:
        table = FONT_CHAR_FIXES[bname]
        text = "".join(table.get(ch, ch) for ch in text)

    # Apply auto-discovered Type 1 .pfb glyph maps for control/PUA/unmapped characters.
    fmap = font_maps.get(bname)
    if fmap:
        out: list[str] = []
        for ch in text:
            o = ord(ch)
            if (o < 32 or 0x7F <= o <= 0x9F or 0xE000 <= o <= 0xF8FF or ch == "\ufffd") and o in fmap:
                out.append(fmap[o])
            else:
                out.append(ch)
        text = "".join(out)

    # Fix known Computer Modern / Antenna House artifacts.
    if "cmsy" in bname.lower():
        text = text.replace("7→", "↦").replace("7\u2192", "↦")
    text = text.replace("\u0338=", "≠").replace("\x81", "")
    return text


def has_pua_or_control(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if ch in "\n\r\t":
            continue
        if o < 32 or 0x7F <= o <= 0x9F or 0xE000 <= o <= 0xF8FF or ch == "\ufffd":
            return True
    return False


@dataclass
class DocProfile:
    """Producer-agnostic statistical profile computed from the PDF."""

    page_count: int
    page_w: float
    page_h: float
    body_font: str
    body_size: float
    body_x0: float
    body_x1: float
    repeat_header_y_max: float
    repeat_footer_y_min: float
    repeated_icon_xrefs: set[int] = field(default_factory=set)
    back_matter_note_pages: set[int] = field(default_factory=set)
    toc_density: float = 0.0
    font_maps: dict[str, dict[int, str]] = field(default_factory=dict)
    is_scanned_pdf: bool = False
    full_raster_page_ratio: float = 0.0
    median_page_chars: int = 0
    even_body_x0: float = 0.0
    odd_body_x0: float = 0.0
    even_body_x1: float = 0.0
    odd_body_x1: float = 0.0


@dataclass
class ExtractedBlock:
    """One extracted visual block/region on a page, with raw content + copyright-free `obs`."""

    page_idx: int
    block_idx: int
    bbox: tuple[float, float, float, float]
    text: str
    spans: list[dict[str, Any]]
    obs: dict[str, Any]
    is_visual_only: bool = False


def extract_doc_profile(doc: pymupdf.Document) -> DocProfile:
    """Compute document-wide typographic and geometric norms without publisher names."""
    n_pages = len(doc)
    sample_indices = sorted(
        set(range(0, n_pages, max(1, n_pages // 45))) | set(range(max(0, n_pages - 8), n_pages))
    )

    page_ws: list[float] = []
    page_hs: list[float] = []
    font_size_weights: Counter[tuple[str, float]] = Counter()
    body_x0s: list[float] = []
    body_x1s: list[float] = []
    top_band_pages: list[float] = []
    bot_band_pages: list[float] = []
    img_xref_counts: Counter[int] = Counter()
    page_char_counts: list[int] = []
    full_raster_pages = 0

    for pno in sample_indices:
        page = doc[pno]
        pw, ph = float(page.rect.width), float(page.rect.height)
        page_area = max(1.0, pw * ph)
        page_ws.append(pw)
        page_hs.append(ph)

        has_full_raster = False
        for info in page.get_image_info(xrefs=True):
            xref = int(info.get("xref", 0))
            if xref > 0:
                img_xref_counts[xref] += 1
            bbox = info.get("bbox")
            if bbox:
                ir = pymupdf.Rect(bbox)
                if (ir.width * ir.height) / page_area >= 0.70:
                    has_full_raster = True
        if has_full_raster:
            full_raster_pages += 1

        d = page.get_text("dict")
        p_chars = 0
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                spans = ln.get("spans", [])
                if not spans:
                    continue
                ltext = "".join(s.get("text", "") for s in spans).strip()
                if not ltext:
                    continue
                p_chars += len(ltext)
                bx0, by0, bx1, by1 = ln["bbox"]
                if by0 / ph < 0.105 and len(ltext) <= 90:
                    top_band_pages.append(by1 / ph)
                if by1 / ph > 0.895 and len(ltext) <= 90:
                    bot_band_pages.append(by0 / ph)
                for s in spans:
                    st = s.get("text", "").strip()
                    if not st:
                        continue
                    bf = base_font(s.get("font", ""))
                    sz = round(float(s.get("size", 10.0)), 1)
                    if 6.0 <= sz <= 24.0 and not is_mono_font(bf):
                        font_size_weights[(bf, sz)] += len(st)
        page_char_counts.append(p_chars)

    page_w = statistics.median(page_ws) if page_ws else 612.0
    page_h = statistics.median(page_hs) if page_hs else 792.0
    if font_size_weights:
        body_font, body_size = font_size_weights.most_common(1)[0][0]
    else:
        body_font, body_size = "unknown", 10.0

    # Second pass on sampled pages to find body margin x0 / x1 (separately for even/odd pages
    # to handle twosided recto/verso book binding gutters without inflating indent_rel!).
    even_x0s: list[float] = []
    odd_x0s: list[float] = []
    even_x1s: list[float] = []
    odd_x1s: list[float] = []
    for pno in sample_indices:
        page = doc[pno]
        ph = float(page.rect.height)
        d = page.get_text("dict")
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                spans = ln.get("spans", [])
                if not spans:
                    continue
                bx0, by0, bx1, by1 = ln["bbox"]
                if by0 / ph < 0.11 or by1 / ph > 0.89:
                    continue
                avg_sz = sum(float(s.get("size", body_size)) for s in spans) / len(spans)
                if abs(avg_sz - body_size) <= 0.8 and (bx1 - bx0) > page_w * 0.45:
                    body_x0s.append(bx0)
                    body_x1s.append(bx1)
                    if pno % 2 == 0:
                        even_x0s.append(bx0)
                        even_x1s.append(bx1)
                    else:
                        odd_x0s.append(bx0)
                        odd_x1s.append(bx1)

    body_x0 = sorted(body_x0s)[len(body_x0s) // 10] if body_x0s else page_w * 0.12
    body_x1 = sorted(body_x1s)[int(len(body_x1s) * 0.9)] if body_x1s else page_w * 0.88
    even_body_x0 = sorted(even_x0s)[len(even_x0s) // 10] if len(even_x0s) >= 3 else body_x0
    odd_body_x0 = sorted(odd_x0s)[len(odd_x0s) // 10] if len(odd_x0s) >= 3 else body_x0
    even_body_x1 = sorted(even_x1s)[int(len(even_x1s) * 0.9)] if len(even_x1s) >= 3 else body_x1
    odd_body_x1 = sorted(odd_x1s)[int(len(odd_x1s) * 0.9)] if len(odd_x1s) >= 3 else body_x1

    # Detect recurring header/footer y-bands if >= 25% of sampled pages have top/bottom lines.
    min_rep = max(3, int(len(sample_indices) * 0.25))
    repeat_header_y_max = (
        min(0.115, max(top_band_pages) + 0.008) if len(top_band_pages) >= min_rep else 0.085
    )
    repeat_footer_y_min = (
        max(0.885, min(bot_band_pages) - 0.008) if len(bot_band_pages) >= min_rep else 0.915
    )

    repeated_icons = {xref for xref, cnt in img_xref_counts.items() if cnt >= 3}

    # Detect back-matter Notes/Endnotes pages from TOC or back-third headings.
    back_notes: set[int] = set()
    toc = doc.get_toc()
    for idx, entry in enumerate(toc):
        _, title, p1 = entry
        if re.fullmatch(r"(end)?notes?", title.strip(), re.IGNORECASE) and p1 > n_pages * 0.55:
            next_p1 = toc[idx + 1][2] if idx + 1 < len(toc) else n_pages + 1
            for pno in range(p1 - 1, min(n_pages, next_p1 - 1)):
                back_notes.add(pno)

    full_raster_ratio = round(full_raster_pages / max(1, len(sample_indices)), 3)
    med_chars = int(statistics.median(page_char_counts)) if page_char_counts else 0
    is_scanned_pdf = bool(full_raster_ratio >= 0.50 or med_chars < 80)

    font_maps = build_doc_font_maps(doc)
    return DocProfile(
        page_count=n_pages,
        page_w=page_w,
        page_h=page_h,
        body_font=body_font,
        body_size=body_size,
        body_x0=body_x0,
        body_x1=body_x1,
        repeat_header_y_max=repeat_header_y_max,
        repeat_footer_y_min=repeat_footer_y_min,
        repeated_icon_xrefs=repeated_icons,
        back_matter_note_pages=back_notes,
        toc_density=round(len(toc) / max(1, n_pages), 4),
        font_maps=font_maps,
        is_scanned_pdf=is_scanned_pdf,
        full_raster_page_ratio=full_raster_ratio,
        median_page_chars=med_chars,
        even_body_x0=even_body_x0,
        odd_body_x0=odd_body_x0,
        even_body_x1=even_body_x1,
        odd_body_x1=odd_body_x1,
    )


def _rgb_chroma(rgb: tuple[float, ...] | None) -> float:
    if not rgb or len(rgb) < 3:
        return 0.0
    return float(max(rgb[:3]) - min(rgb[:3]))


def _is_nonwhite_fill(rgb: tuple[float, ...] | None) -> bool:
    if not rgb or len(rgb) < 3:
        return False
    return min(rgb[:3]) < 0.992


def _rect_contains_center(outer: pymupdf.Rect, inner: pymupdf.Rect, pad: float = 2.0) -> bool:
    cx = (inner.x0 + inner.x1) * 0.5
    cy = (inner.y0 + inner.y1) * 0.5
    return (
        (outer.x0 - pad) <= cx <= (outer.x1 + pad)
        and (outer.y0 - pad) <= cy <= (outer.y1 + pad)
    )


def _rect_overlap_area(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    inter = a & b
    if inter.is_empty:
        return 0.0
    return float(inter.width * inter.height)


def _inspect_page_primitives(
    page: pymupdf.Page, profile: DocProfile
) -> dict[str, Any]:
    """Extract filled boxes, stroked/barred boxes, footnote rules, underscores, vectors, and rasters."""
    pw, ph = float(page.rect.width), float(page.rect.height)
    page_area = max(1.0, pw * ph)

    filled_boxes: list[tuple[pymupdf.Rect, float, bool]] = []  # (rect, chroma, is_gray)
    stroked_boxes: list[pymupdf.Rect] = []
    horiz_rules: list[pymupdf.Rect] = []
    vert_rules: list[pymupdf.Rect] = []
    footnote_rules_y: list[float] = []
    underscore_rules: list[pymupdf.Rect] = []
    fraction_bars: list[pymupdf.Rect] = []
    vector_rects: list[pymupdf.Rect] = []

    for dr in page.get_drawings():
        r = pymupdf.Rect(dr["rect"])
        w, h = float(r.width), float(r.height)
        # Note: in PyMuPDF, pure horizontal (h==0) or vertical (w==0) lines have r.is_empty == True!
        if w < 0.05 and h < 0.05:
            continue
        fill = dr.get("fill")
        stroke = dr.get("color")

        # 1. Thin baseline underscore rules (LaTeX _ drawn as 2.0..5.8pt horizontal rule)
        if 2.0 <= w <= 5.8 and h <= 1.25 and r.y0 > ph * 0.08 and r.y1 < ph * 0.92:
            underscore_rules.append(r)
            continue

        # 2. Horizontal rules: footnote separator, callout top/bottom bars, or stacked fraction bar
        if h <= 2.2 and w >= 8.0:
            if (
                0.08 * pw <= w <= 0.58 * pw
                and r.y0 >= ph * 0.48
                and r.y0 <= ph * 0.92
                and r.x0 <= profile.body_x0 + pw * 0.14
            ):
                footnote_rules_y.append(float(r.y0))
            elif 8.0 <= w <= 0.42 * pw and ph * 0.10 <= r.y0 <= ph * 0.88:
                fraction_bars.append(r)
            if w >= 0.35 * pw and ph * 0.08 <= r.y0 <= ph * 0.92:
                horiz_rules.append(r)
            continue

        # 3. Vertical accent rules (e.g., left-border callout bars or box sides)
        if w <= 3.0 and h >= 18.0 and ph * 0.08 <= r.y0 and r.y1 <= ph * 0.92:
            vert_rules.append(r)
            continue

        # 4. Large filled rectangles (callout / theorem / definition / gray output boxes)
        if _is_nonwhite_fill(fill) and w >= pw * 0.32 and h >= 12.0 and h <= ph * 0.88:
            chroma = _rgb_chroma(fill)
            is_gray = chroma < 0.04 and min(fill[:3]) > 0.70
            filled_boxes.append((r, chroma, is_gray))
            continue

        # 5. Large stroked rectangles (sidebars / framed callouts)
        if stroke and not _is_nonwhite_fill(fill) and w >= pw * 0.38 and h >= 20.0 and h <= ph * 0.85:
            stroked_boxes.append(r)
            continue

        # 6. Ignore full-page borders or tiny specks; record genuine local vector drawings
        if (w * h) / page_area < 0.82 and (w >= 4.0 or h >= 4.0) and r.y0 > ph * 0.07 and r.y1 < ph * 0.93:
            vector_rects.append(r)

    # Reconstruct top+bottom horizontal-bar callout/sidebar boxes (e.g., O'Reilly Tip/Note boxes)
    horiz_rules.sort(key=lambda r: r.y0)
    callout_bar_boxes: list[pymupdf.Rect] = []
    for i in range(len(horiz_rules) - 1):
        top = horiz_rules[i]
        bot = horiz_rules[i + 1]
        if (
            abs(top.x0 - bot.x0) <= 18.0
            and abs(top.x1 - bot.x1) <= 18.0
            and 22.0 <= (bot.y0 - top.y1) <= ph * 0.55
            and top.width >= pw * 0.45
        ):
            callout_bar_boxes.append(pymupdf.Rect(min(top.x0, bot.x0), top.y0, max(top.x1, bot.x1), bot.y1))

    # Extract raster images (distinguishing small repeated icons from content figures)
    raster_figs: list[pymupdf.Rect] = []
    icon_rects: list[pymupdf.Rect] = []
    for info in page.get_image_info(xrefs=True):
        bbox = info.get("bbox")
        if not bbox:
            continue
        r = pymupdf.Rect(bbox)
        area_ratio = (r.width * r.height) / page_area
        xref = int(info.get("xref", 0))
        if xref in profile.repeated_icon_xrefs or (r.width <= 46 and r.height <= 46):
            icon_rects.append(r)
        elif area_ratio >= 0.012:
            raster_figs.append(r)

    return {
        "filled_boxes": filled_boxes,
        "stroked_boxes": stroked_boxes,
        "callout_bar_boxes": callout_bar_boxes,
        "vert_rules": vert_rules,
        "footnote_rules_y": footnote_rules_y,
        "underscore_rules": underscore_rules,
        "fraction_bars": fraction_bars,
        "vector_rects": vector_rects,
        "raster_figs": raster_figs,
        "icon_rects": icon_rects,
    }


def _collect_clean_lines(
    page: pymupdf.Page,
    profile: DocProfile,
    underscore_rules: list[pymupdf.Rect],
) -> list[dict[str, Any]]:
    """Collect deduplicated text lines with restored LaTeX underscores and decoded glyphs."""
    raw_spans: list[dict[str, Any]] = []
    d = page.get_text("dict")
    for blk in d.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            for s in ln.get("spans", []):
                raw_text = s.get("text", "")
                if not raw_text:
                    continue
                bbox = tuple(float(v) for v in s["bbox"])
                font = s.get("font", "")
                size = float(s.get("size", profile.body_size))
                flags = int(s.get("flags", 0))
                color = int(s.get("color", 0))
                decoded = decode_span_text(font, raw_text, profile.font_maps)
                # Preserve tall math extension markers even if their glyphs are PUA.
                if is_math_ext_font(font) and not decoded.strip():
                    decoded = "\u200b"
                raw_spans.append(
                    {
                        "bbox": bbox,
                        "font": font,
                        "bfont": base_font(font),
                        "size": size,
                        "flags": flags,
                        "color": color,
                        "text": decoded,
                        "raw_text": raw_text,
                    }
                )

    # Deduplicate double-rendered glyphs at identical (x, y) (Antenna House bullets/dashes)
    deduped: list[dict[str, Any]] = []
    for sp in raw_spans:
        is_dup = False
        for prev in deduped[-8:]:
            if (
                prev["text"] == sp["text"]
                and abs(prev["bbox"][0] - sp["bbox"][0]) <= 0.8
                and abs(prev["bbox"][1] - sp["bbox"][1]) <= 0.8
            ):
                is_dup = True
                break
        if not is_dup:
            deduped.append(sp)

    # Inject synthetic `_` spans for LaTeX vector-drawn underscores and drop overlapping spaces.
    if underscore_rules:
        injected: list[dict[str, Any]] = []
        drop_indices: set[int] = set()
        for ur in underscore_rules:
            # Check if near at least one text span on same baseline
            neighbor = None
            for idx, sp in enumerate(deduped):
                sb = sp["bbox"]
                if abs(sb[3] - ur.y1) <= 3.8 and (
                    (ur.x0 - 10.0 <= sb[2] <= ur.x0 + 3.0)
                    or (ur.x1 - 3.0 <= sb[0] <= ur.x1 + 10.0)
                ):
                    neighbor = sp
                if (
                    not sp["text"].strip()
                    and abs(sb[3] - ur.y1) <= 4.0
                    and sb[0] <= ur.x1 + 1.5
                    and sb[2] >= ur.x0 - 1.5
                ):
                    drop_indices.add(idx)
            if neighbor is not None:
                injected.append(
                    {
                        "bbox": (float(ur.x0), neighbor["bbox"][1], float(ur.x1), neighbor["bbox"][3]),
                        "font": neighbor["font"],
                        "bfont": neighbor["bfont"],
                        "size": neighbor["size"],
                        "flags": neighbor["flags"],
                        "color": neighbor["color"],
                        "text": "_",
                        "raw_text": "_",
                    }
                )
        deduped = [sp for i, sp in enumerate(deduped) if i not in drop_indices] + injected

    # Group spans into horizontal lines by vertical midpoint proximity.
    deduped.sort(key=lambda s: (round((s["bbox"][1] + s["bbox"][3]) * 0.5, 1), s["bbox"][0]))
    lines: list[list[dict[str, Any]]] = []
    for sp in deduped:
        ymid = (sp["bbox"][1] + sp["bbox"][3]) * 0.5
        if lines:
            prev = lines[-1]
            pymid = sum((p["bbox"][1] + p["bbox"][3]) * 0.5 for p in prev) / len(prev)
            if abs(ymid - pymid) <= max(3.5, profile.body_size * 0.42):
                prev.append(sp)
                continue
        lines.append([sp])

    # Sort spans left-to-right inside each line and assemble line records.
    out_lines: list[dict[str, Any]] = []
    for grp in lines:
        grp.sort(key=lambda s: s["bbox"][0])
        x0 = min(s["bbox"][0] for s in grp)
        y0 = min(s["bbox"][1] for s in grp)
        x1 = max(s["bbox"][2] for s in grp)
        y1 = max(s["bbox"][3] for s in grp)
        parts: list[str] = []
        for idx, s in enumerate(grp):
            t = s["text"]
            if idx > 0:
                gap = s["bbox"][0] - grp[idx - 1]["bbox"][2]
                if gap > max(1.6, s["size"] * 0.16) and not t.startswith(" ") and not (
                    parts and parts[-1].endswith(" ")
                ):
                    parts.append(" ")
            parts.append(t)
        text = "".join(parts).strip()
        if not text and not any(is_math_ext_font(s["font"]) for s in grp):
            continue
        out_lines.append({"bbox": (x0, y0, x1, y1), "spans": grp, "text": text})
    out_lines.sort(key=lambda ln: (ln["bbox"][1], ln["bbox"][0]))
    return out_lines


def extract_page_blocks(
    doc: pymupdf.Document, page_idx: int, profile: DocProfile
) -> list[ExtractedBlock]:
    """Extract normalized visual line/region blocks and copyright-free `obs` dicts for one page."""
    page = doc[page_idx]
    pw, ph = float(page.rect.width), float(page.rect.height)
    page_area = max(1.0, pw * ph)
    prims = _inspect_page_primitives(page, profile)
    lines = _collect_clean_lines(page, profile, prims["underscore_rules"])

    # Detect 2-column page layout (e.g., Index) via horizontal column split
    mid_x = pw * 0.5
    left_narrow = sum(1 for ln in lines if ln["bbox"][2] < mid_x + 8.0 and (ln["bbox"][2] - ln["bbox"][0]) < pw * 0.44)
    right_narrow = sum(1 for ln in lines if ln["bbox"][0] > mid_x - 8.0 and (ln["bbox"][2] - ln["bbox"][0]) < pw * 0.44)
    is_two_col_page = left_narrow >= 6 and right_narrow >= 6

    fn_rule_y = min(prims["footnote_rules_y"]) if prims["footnote_rules_y"] else None

    blocks: list[ExtractedBlock] = []
    for idx, ln in enumerate(lines):
        bx0, by0, bx1, by1 = ln["bbox"]
        rect = pymupdf.Rect(bx0, by0, bx1, by1)
        spans = ln["spans"]
        text = ln["text"]
        clean_text = text.replace("\u200b", "").strip()

        # Weighted font properties
        total_chars = max(1, sum(max(1, len(s["text"].strip())) for s in spans))
        avg_size = sum(s["size"] * max(1, len(s["text"].strip())) for s in spans) / total_chars
        bold_chars = sum(
            len(s["text"].strip())
            for s in spans
            if (s["flags"] & 16) or ("bold" in s["bfont"].lower()) or ("bx" in s["bfont"].lower())
        )
        italic_chars = sum(
            len(s["text"].strip())
            for s in spans
            if (s["flags"] & 2) or ("ital" in s["bfont"].lower()) or ("obli" in s["bfont"].lower())
        )
        mono_chars = sum(len(s["text"].strip()) for s in spans if is_mono_font(s["font"]))
        math_sym_chars = sum(len(s["text"].strip()) for s in spans if is_math_sym_font(s["font"]))
        has_tall_math_ext = any(is_math_ext_font(s["font"]) for s in spans)
        nonblack_chars = sum(
            len(s["text"].strip())
            for s in spans
            if s["color"] not in (0, 0x000000, 0x111111, 0x222222, 0x231F20, 0x333333)
        )

        # Box/drawing context
        in_filled_rect = False
        filled_rect_chroma = 0.0
        filled_rect_gray = False
        filled_rect_h_norm = 0.0
        filled_rect_w_norm = 0.0
        for fr, chroma, is_gray in prims["filled_boxes"]:
            if _rect_contains_center(fr, rect, pad=3.0):
                in_filled_rect = True
                filled_rect_chroma = max(filled_rect_chroma, chroma)
                filled_rect_gray = filled_rect_gray or is_gray
                filled_rect_h_norm = max(filled_rect_h_norm, float(fr.height) / ph)
                filled_rect_w_norm = max(filled_rect_w_norm, float(fr.width) / pw)

        in_stroked_box = any(
            _rect_contains_center(sr, rect, pad=3.0)
            for sr in (prims["stroked_boxes"] + prims["callout_bar_boxes"])
        )

        # Local vector density within +/- 16pt vertically (excluding containing callout boxes)
        band = pymupdf.Rect(max(0.0, bx0 - 18.0), max(0.0, by0 - 14.0), min(pw, bx1 + 18.0), min(ph, by1 + 14.0))
        local_vecs = [vr for vr in prims["vector_rects"] if not (vr & band).is_empty]
        nearby_vector_count = len(local_vecs)
        if local_vecs:
            ux0 = min(v.x0 for v in local_vecs)
            uy0 = min(v.y0 for v in local_vecs)
            ux1 = max(v.x1 for v in local_vecs)
            uy1 = max(v.y1 for v in local_vecs)
            nearby_vector_area_ratio = round(((ux1 - ux0) * (uy1 - uy0)) / page_area, 5)
        else:
            nearby_vector_area_ratio = 0.0

        overlaps_raster = any(
            _rect_overlap_area(rect, rr) / max(1.0, rect.width * rect.height) > 0.15
            for rr in prims["raster_figs"]
        )
        has_icon_nearby = any(
            abs(ir.y0 - by0) <= 36.0 and ir.x0 <= bx0 + 48.0 for ir in prims["icon_rects"]
        )

        # Stacked fraction bar right under/over this line
        has_stacked_fraction_bar = any(
            abs(fb.y0 - by1) <= 6.0 and fb.x0 <= bx1 + 4.0 and fb.x1 >= bx0 - 4.0
            for fb in prims["fraction_bars"]
        )

        # Column gap count inside the line (detects wide 5-6 column tables)
        large_gaps = 0
        for s_i in range(1, len(spans)):
            if spans[s_i]["bbox"][0] - spans[s_i - 1]["bbox"][2] >= max(16.0, profile.body_size * 1.8):
                large_gaps += 1
        estimated_cols = large_gaps + 1

        # Vertical gaps to previous / next line
        gap_above = (by0 - lines[idx - 1]["bbox"][3]) / max(1.0, profile.body_size) if idx > 0 else 4.0
        gap_below = (lines[idx + 1]["bbox"][1] - by1) / max(1.0, profile.body_size) if idx + 1 < len(lines) else 4.0

        # Text-shape statistics (no raw text kept in obs!)
        char_count = len(clean_text)
        words = clean_text.split()
        word_count = len(words)
        alpha_cnt = sum(c.isalpha() for c in clean_text)
        digit_cnt = sum(c.isdigit() for c in clean_text)
        punct_cnt = sum((not c.isalnum() and not c.isspace()) for c in clean_text)
        alnum_ratio = round((alpha_cnt + digit_cnt) / max(1, char_count), 3)
        digit_ratio = round(digit_cnt / max(1, char_count), 3)
        punct_ratio = round(punct_cnt / max(1, char_count), 3)

        first_span = spans[0]
        starts_with_sup_num = (
            first_span["text"].strip().isdigit()
            and first_span["size"] <= profile.body_size * 0.84
            and first_span["bbox"][1] <= by0 + 2.5
        )
        starts_with_fn_num = bool(starts_with_sup_num or FN_NUM_RE.match(clean_text))

        # Protect short left-margin trailing prose lines from diagram bbox swallowing
        page_x0 = (profile.even_body_x0 if page_idx % 2 == 0 else profile.odd_body_x0) or profile.body_x0
        page_x1 = (profile.even_body_x1 if page_idx % 2 == 0 else profile.odd_body_x1) or profile.body_x1
        indent_rel = round((bx0 - page_x0) / max(1.0, pw), 4)
        right_indent_rel = round((page_x1 - bx1) / max(1.0, pw), 4)
        font_size_ratio = round(avg_size / max(1.0, profile.body_size), 3)
        is_short_left_prose = bool(
            abs(indent_rel) <= 0.045
            and 0.88 <= font_size_ratio <= 1.12
            and mono_chars / total_chars < 0.5
            and not has_tall_math_ext
            and not in_filled_rect
            and word_count >= 1
            and alpha_cnt >= 3
            and (clean_text.endswith((".", ":", ",", ";", "?", "!")) or word_count >= 4)
        )

        # Check if lead span is bold environment header (e.g., "Lemma 2.1.", "Definition 1.3.")
        lead_text = "".join(s["text"] for s in spans[:3]).strip()
        lead_is_bold = bool((first_span["flags"] & 16) or ("bold" in first_span["bfont"].lower()) or ("bx" in first_span["bfont"].lower()))

        obs: dict[str, Any] = {
            "y_norm": round(by0 / ph, 4),
            "y1_norm": round(by1 / ph, 4),
            "x0_norm": round(bx0 / pw, 4),
            "x1_norm": round(bx1 / pw, 4),
            "width_norm": round((bx1 - bx0) / pw, 4),
            "height_norm": round((by1 - by0) / ph, 4),
            "indent_rel": indent_rel,
            "right_indent_rel": right_indent_rel,
            "prev_same_indent": 0,
            "next_same_indent": 0,
            "x_center_offset": round(abs(((bx0 + bx1) * 0.5) / pw - 0.5), 4),
            "font_size_ratio": font_size_ratio,
            "bold_ratio": round(bold_chars / total_chars, 3),
            "italic_ratio": round(italic_chars / total_chars, 3),
            "mono_ratio": round(mono_chars / total_chars, 3),
            "math_sym_ratio": round(math_sym_chars / total_chars, 3),
            "nonblack_ratio": round(nonblack_chars / total_chars, 3),
            "has_tall_math_ext": int(has_tall_math_ext),
            "has_pua_or_symbol": int(has_pua_or_control(clean_text)),
            "in_filled_rect": int(in_filled_rect),
            "filled_rect_chroma": round(filled_rect_chroma, 4),
            "filled_rect_gray": int(filled_rect_gray),
            "filled_rect_h_norm": round(filled_rect_h_norm, 4),
            "filled_rect_w_norm": round(filled_rect_w_norm, 4),
            "in_stroked_box": int(in_stroked_box),
            "nearby_vector_count": nearby_vector_count,
            "nearby_vector_area_ratio": nearby_vector_area_ratio,
            "overlaps_raster": int(overlaps_raster),
            "has_icon_nearby": int(has_icon_nearby),
            "has_footnote_rule_above": int(fn_rule_y is not None and by0 >= fn_rule_y - 2.0),
            "has_stacked_fraction_bar": int(has_stacked_fraction_bar),
            "matches_repeat_header_y": int(by1 / ph <= profile.repeat_header_y_max),
            "matches_repeat_footer_y": int(by0 / ph >= profile.repeat_footer_y_min),
            "char_count": char_count,
            "word_count": word_count,
            "alnum_ratio": alnum_ratio,
            "digit_ratio": digit_ratio,
            "punct_ratio": punct_ratio,
            "is_page_num_only": int(bool(PAGE_NUM_RE.match(clean_text))),
            "starts_with_bullet": int(bool(BULLET_RE.match(clean_text))),
            "starts_with_enum": int(bool(ENUM_RE.match(clean_text))),
            "starts_with_fn_num": int(starts_with_fn_num),
            "starts_with_caption_kw": int(bool(CAPTION_RE.match(clean_text))),
            "starts_with_env_kw": int(bool(ENV_KW_RE.match(lead_text))),
            "lead_is_bold": int(lead_is_bold),
            "has_def_eq_marker": int(bool(DEF_EQ_RE.search(clean_text))),
            "has_section_num_prefix": int(bool(SECTION_NUM_RE.match(clean_text))),
            "is_all_caps": int(alpha_cnt >= 3 and clean_text == clean_text.upper()),
            "is_short_left_prose": int(is_short_left_prose),
            "is_in_back_matter_notes": int(page_idx in profile.back_matter_note_pages),
            "is_two_col_page": int(is_two_col_page),
            "estimated_cols": estimated_cols,
            "has_code_syntax_tokens": int(bool(CODE_TOKEN_RE.search(clean_text))),
            "line_gap_above_ratio": round(max(-1.0, min(8.0, gap_above)), 3),
            "line_gap_below_ratio": round(max(-1.0, min(8.0, gap_below)), 3),
            "ends_with_hyphen_u2010": int(clean_text.endswith("\u2010")),
            "ends_with_ascii_hyphen": int(clean_text.endswith("-")),
            "is_visual_only": 0,
        }

        blocks.append(
            ExtractedBlock(
                page_idx=page_idx,
                block_idx=len(blocks),
                bbox=(bx0, by0, bx1, by1),
                text=clean_text,
                spans=spans,
                obs=obs,
                is_visual_only=False,
            )
        )

    # Record vertical indent continuity across adjacent same-size lines (separates 1-line
    # paragraph indents from sustained hanging-indent lists and inset admonition blocks).
    for i in range(len(blocks)):
        cur_o = blocks[i].obs
        if i > 0:
            prev_o = blocks[i - 1].obs
            if (
                abs(cur_o["indent_rel"] - prev_o["indent_rel"]) <= 0.012
                and abs(cur_o["font_size_ratio"] - prev_o["font_size_ratio"]) <= 0.08
                and cur_o["line_gap_above_ratio"] <= 1.35
            ):
                cur_o["prev_same_indent"] = 1
        if i + 1 < len(blocks):
            next_o = blocks[i + 1].obs
            if (
                abs(cur_o["indent_rel"] - next_o["indent_rel"]) <= 0.012
                and abs(cur_o["font_size_ratio"] - next_o["font_size_ratio"]) <= 0.08
                and cur_o["line_gap_below_ratio"] <= 1.35
            ):
                cur_o["next_same_indent"] = 1

    # Propagate paragraph-head lead cues across tight wrapped continuation lines so wrapped
    # lines of bullets, captions, footnotes, and theorem/callout boxes do not lose their head signal.
    for i in range(1, len(blocks)):
        prev_o = blocks[i - 1].obs
        cur_o = blocks[i].obs
        starts_new_struct = bool(
            cur_o["starts_with_bullet"]
            or cur_o["starts_with_enum"]
            or cur_o["starts_with_caption_kw"]
            or cur_o["starts_with_env_kw"]
            or cur_o["starts_with_fn_num"]
            or cur_o["matches_repeat_header_y"]
            or cur_o["matches_repeat_footer_y"]
            or cur_o["font_size_ratio"] >= 1.15
        )
        same_para = (
            not starts_new_struct
            and cur_o["line_gap_above_ratio"] <= 0.78
            and abs(cur_o["font_size_ratio"] - prev_o["font_size_ratio"]) <= 0.10
            and cur_o["in_filled_rect"] == prev_o["in_filled_rect"]
            and cur_o["in_stroked_box"] == prev_o["in_stroked_box"]
            and (cur_o["indent_rel"] - prev_o["indent_rel"]) <= 0.018
        )
        if same_para:
            for key in (
                "starts_with_bullet",
                "starts_with_enum",
                "starts_with_caption_kw",
                "starts_with_env_kw",
                "has_def_eq_marker",
                "has_icon_nearby",
                "has_footnote_rule_above",
            ):
                if prev_o[key]:
                    cur_o[key] = 1
            if prev_o["starts_with_env_kw"] and prev_o["lead_is_bold"]:
                cur_o["lead_is_bold"] = 1
            if prev_o["starts_with_fn_num"] and (
                cur_o["has_footnote_rule_above"]
                or cur_o["is_in_back_matter_notes"]
                or cur_o["font_size_ratio"] <= 0.90
            ):
                cur_o["starts_with_fn_num"] = 1

    # Also emit pure visual regions (rasters or large vector clusters not already covered by text)
    for rr in prims["raster_figs"]:
        covered = any(
            _rect_overlap_area(pymupdf.Rect(b.bbox), rr) / max(1.0, rr.width * rr.height) > 0.4
            for b in blocks
        )
        if covered:
            continue
        obs = _visual_region_obs(rr, pw, ph, overlaps_raster=True, vector_count=0, vector_area=0.0)
        blocks.append(
            ExtractedBlock(
                page_idx=page_idx,
                block_idx=len(blocks),
                bbox=(float(rr.x0), float(rr.y0), float(rr.x1), float(rr.y1)),
                text="",
                spans=[],
                obs=obs,
                is_visual_only=True,
            )
        )

    blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
    return blocks


def _visual_region_obs(
    rect: pymupdf.Rect,
    pw: float,
    ph: float,
    *,
    overlaps_raster: bool,
    vector_count: int,
    vector_area: float,
) -> dict[str, Any]:
    """Build a zero-text numeric observation for a standalone raster/vector figure."""
    return {
        "y_norm": round(float(rect.y0) / ph, 4),
        "y1_norm": round(float(rect.y1) / ph, 4),
        "x0_norm": round(float(rect.x0) / pw, 4),
        "x1_norm": round(float(rect.x1) / pw, 4),
        "width_norm": round(float(rect.width) / pw, 4),
        "height_norm": round(float(rect.height) / ph, 4),
        "indent_rel": 0.0,
        "right_indent_rel": 0.0,
        "prev_same_indent": 0,
        "next_same_indent": 0,
        "x_center_offset": round(abs(((rect.x0 + rect.x1) * 0.5) / pw - 0.5), 4),
        "font_size_ratio": 0.0,
        "bold_ratio": 0.0,
        "italic_ratio": 0.0,
        "mono_ratio": 0.0,
        "math_sym_ratio": 0.0,
        "nonblack_ratio": 0.0,
        "has_tall_math_ext": 0,
        "has_pua_or_symbol": 0,
        "in_filled_rect": 0,
        "filled_rect_chroma": 0.0,
        "filled_rect_gray": 0,
        "filled_rect_h_norm": 0.0,
        "filled_rect_w_norm": 0.0,
        "in_stroked_box": 0,
        "nearby_vector_count": vector_count,
        "nearby_vector_area_ratio": round(vector_area, 5),
        "overlaps_raster": int(overlaps_raster),
        "has_icon_nearby": 0,
        "has_footnote_rule_above": 0,
        "has_stacked_fraction_bar": 0,
        "matches_repeat_header_y": 0,
        "matches_repeat_footer_y": 0,
        "char_count": 0,
        "word_count": 0,
        "alnum_ratio": 0.0,
        "digit_ratio": 0.0,
        "punct_ratio": 0.0,
        "is_page_num_only": 0,
        "starts_with_bullet": 0,
        "starts_with_enum": 0,
        "starts_with_fn_num": 0,
        "starts_with_caption_kw": 0,
        "starts_with_env_kw": 0,
        "lead_is_bold": 0,
        "has_def_eq_marker": 0,
        "has_section_num_prefix": 0,
        "is_all_caps": 0,
        "is_short_left_prose": 0,
        "is_in_back_matter_notes": 0,
        "is_two_col_page": 0,
        "estimated_cols": 1,
        "has_code_syntax_tokens": 0,
        "line_gap_above_ratio": 2.0,
        "line_gap_below_ratio": 2.0,
        "ends_with_hyphen_u2010": 0,
        "ends_with_ascii_hyphen": 0,
        "is_visual_only": 1,
    }


def math_hypot_norm(a: float, b: float) -> float:
    return math.hypot(a, b)
