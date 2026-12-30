"""Two-tier automated quality gate for converted EPUB 3 books.

Tier 1 (Quantitative Scorecard):
  - Text retention vs. source PDF, snapshot density, paragraph fragmentation,
    element ratios (`p / h / pre / box / li`), TOC depth, and global `#p-XXX` page-anchor uniqueness.

Tier 2 (Headless Chrome iPhone 390x844 @2x Light & Dark Visual QA):
  - Extracts representative chapters, injects Light & Dark viewport styling,
    renders PNG screenshots via headless Chrome, checks DOM/image integrity,
    and stitches a single scannable contact-sheet PNG across a batch of books.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from pdf2epub.audit import EpubAuditResult, audit_epub


@dataclass
class BookQualityReport:
    """Combined structural, quantitative, and optional visual QA metrics for one EPUB."""

    book_name: str
    audit: EpubAuditResult
    pdf_pages: int
    text_retention: float
    snaps_per_page: float
    avg_para_words: float
    p_count: int
    h_count: int
    pre_count: int
    box_count: int
    li_count: int
    toc_entries: int
    dup_page_anchors: int
    flags: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.audit.passed and self.dup_page_anchors == 0 and not any(
            f in self.flags for f in ("DUP_PAGES", "LOW_TEXT", "HIGH_TEXT", "OVER_BULLET", "HIGH_H")
        )


def score_epub_quality(epub_path: Path, pdf_path: Path | None = None) -> BookQualityReport:
    """Run Tier-1 quantitative + structural quality checks on an EPUB (optionally vs source PDF)."""
    audit = audit_epub(epub_path)

    pdf_pages = 0
    pdf_words = 0.0
    if pdf_path is not None and pdf_path.exists():
        doc = pymupdf.open(pdf_path)
        pdf_pages = len(doc)
        step = max(1, pdf_pages // 80)
        samp = list(range(0, pdf_pages, step))
        pdf_words = sum(len(doc[p].get_text("text").split()) for p in samp) * (
            pdf_pages / max(1, len(samp))
        )
        doc.close()

    p_cnt = h_cnt = pre_cnt = box_cnt = li_cnt = fig_cnt = toc_cnt = 0
    p_words: list[int] = []
    epub_words = 0
    page_anchor_counts: Counter[int] = Counter()

    with zipfile.ZipFile(epub_path, "r") as zf:
        for nm in zf.namelist():
            if nm.endswith("nav.xhtml"):
                root = ET.fromstring(zf.read(nm))
                toc_cnt = sum(1 for e in root.iter() if e.tag.endswith("}a"))
            elif nm.endswith(".xhtml") and "cover" not in nm:
                raw = zf.read(nm).decode("utf-8", errors="replace")
                for m in re.findall(r'id="p-(\d+)"', raw):
                    page_anchor_counts[int(m)] += 1
                root = ET.fromstring(raw)
                epub_words += len("".join(root.itertext()).split())
                for elem in root.iter():
                    tag = elem.tag.rsplit("}", 1)[-1]
                    if tag == "p":
                        p_cnt += 1
                        p_words.append(len("".join(elem.itertext()).split()))
                    elif tag in ("h2", "h3"):
                        h_cnt += 1
                    elif tag == "pre":
                        pre_cnt += 1
                    elif tag == "aside" and "callout" in elem.attrib.get("class", ""):
                        box_cnt += 1
                    elif tag == "li":
                        li_cnt += 1
                    elif tag == "figure":
                        fig_cnt += 1

    dup_page_anchors = sum(1 for cnt in page_anchor_counts.values() if cnt > 1)
    effective_pages = pdf_pages or max(1, len(page_anchor_counts))
    ret = (epub_words / pdf_words) if pdf_words > 0 else 1.0
    snap_pp = fig_cnt / max(1, effective_pages)
    avg_pw = sum(p_words) / max(1, len(p_words))

    flags: list[str] = []
    if not audit.passed:
        flags.append("AUDIT_FAIL")
    if dup_page_anchors > 0:
        flags.append("DUP_PAGES")
    if pdf_words > 0 and ret < 0.72:
        flags.append("LOW_TEXT")
    if pdf_words > 0 and ret > 1.25:
        flags.append("HIGH_TEXT")
    if p_cnt > 50 and li_cnt > p_cnt * 0.85:
        flags.append("OVER_BULLET")
    if p_cnt > 50 and h_cnt > p_cnt * 0.45:
        flags.append("HIGH_H")
    if snap_pp > 2.2:
        flags.append("HIGH_SNAP")
    if avg_pw < 16.0 and p_cnt > 50:
        flags.append("FRAG_P")
    if toc_cnt < 8:
        flags.append("LOW_TOC")

    return BookQualityReport(
        book_name=epub_path.name,
        audit=audit,
        pdf_pages=effective_pages,
        text_retention=round(ret, 4),
        snaps_per_page=round(snap_pp, 2),
        avg_para_words=round(avg_pw, 1),
        p_count=p_cnt,
        h_count=h_cnt,
        pre_count=pre_cnt,
        box_count=box_cnt,
        li_count=li_cnt,
        toc_entries=toc_cnt,
        dup_page_anchors=dup_page_anchors,
        flags=flags,
    )


def _find_chrome() -> str | None:
    for cand in ("google-chrome", "chromium", "chromium-browser", "/usr/bin/google-chrome"):
        found = shutil.which(cand)
        if found:
            return found
    return None


def render_iphone_contact_sheet(
    epub_paths: list[Path],
    out_png: Path,
    *,
    dark_mode: bool = False,
    viewport_w: int = 390,
    viewport_h: int = 844,
    cols: int = 5,
) -> Path:
    """Render a dense mid-book chapter of each EPUB at iPhone 390x844 in Chrome and stitch a contact sheet."""
    chrome = _find_chrome()
    if chrome is None:
        raise RuntimeError("Headless Chrome/Chromium binary not found on PATH.")

    tiles: list[tuple[str, Image.Image]] = []
    with tempfile.TemporaryDirectory(prefix="pdf2epub_qa_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, ep_path in enumerate(epub_paths):
            book_dir = tmp / f"b{idx:02d}"
            book_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(ep_path, "r") as zf:
                zf.extractall(book_dir)

            oebps = book_dir / "OEBPS"
            ch_files = sorted(
                p for p in oebps.glob("ch*.xhtml") if p.stat().st_size > 2000
            ) if oebps.exists() else []
            if not ch_files:
                continue
            # Pick a representative content chapter (~35% into the book)
            target_ch = ch_files[min(len(ch_files) - 1, max(0, int(len(ch_files) * 0.35)))]

            # Wrap/patch CSS for explicit Light or Dark viewport preview in headless Chrome
            preview_html = book_dir / "OEBPS" / f"_qa_preview_{'dark' if dark_mode else 'light'}.html"
            raw = target_ch.read_text(encoding="utf-8", errors="replace")
            theme_css = (
                "<style>html,body{background:#121212 !important;color:#eaeaea !important;}</style>"
                if dark_mode
                else "<style>html,body{background:#ffffff !important;color:#111111 !important;}</style>"
            )
            patched = raw.replace("</head>", f"{theme_css}</head>")
            preview_html.write_text(patched, encoding="utf-8")

            shot_png = book_dir / f"shot_{'dark' if dark_mode else 'light'}.png"
            cmd = [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--window-size={viewport_w},{viewport_h}",
                "--force-device-scale-factor=1",
                f"--screenshot={shot_png}",
                preview_html.as_uri(),
            ]
            subprocess.run(cmd, capture_output=True, check=False, timeout=25)
            if shot_png.exists() and shot_png.stat().st_size > 0:
                img = Image.open(io.BytesIO(shot_png.read_bytes())).convert("RGB")
                tiles.append((ep_path.stem[:34], img))

    if not tiles:
        raise RuntimeError("No EPUB preview tiles rendered.")

    tile_w, tile_h = viewport_w, viewport_h
    header_h = 34
    pad = 14
    rows = (len(tiles) + cols - 1) // cols
    sheet_w = cols * tile_w + (cols + 1) * pad
    sheet_h = rows * (tile_h + header_h) + (rows + 1) * pad
    bg_col = (24, 24, 28) if dark_mode else (238, 240, 244)
    fg_col = (240, 240, 245) if dark_mode else (25, 25, 30)

    sheet = Image.new("RGB", (sheet_w, sheet_h), bg_col)
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (tile_w + pad)
        y = pad + r * (tile_h + header_h + pad)
        draw.text((x + 4, y + 8), label, fill=fg_col)
        sheet.paste(img, (x, y + header_h))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png, format="PNG", optimize=True)
    return out_png


def main(argv: list[str] | None = None) -> int:
    """CLI entry point (`uv run pdf2epub-qa <epub>... [--pdf-dir DIR] [--sheet out.png]`)."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="pdf2epub-qa",
        description="Run Tier-1 quantitative scorecard and optional Tier-2 iPhone Chrome contact sheet.",
    )
    parser.add_argument("epubs", nargs="+", type=Path, help="One or more .epub files to audit")
    parser.add_argument("--pdf", type=Path, default=None, help="Optional matching source PDF (single-book mode)")
    parser.add_argument("--sheet", type=Path, default=None, help="Optional Light-mode iPhone contact sheet PNG")
    parser.add_argument("--dark-sheet", type=Path, default=None, help="Optional Dark-mode iPhone contact sheet PNG")
    args = parser.parse_args(argv)

    failed = 0
    for ep in args.epubs:
        src_pdf = args.pdf if (len(args.epubs) == 1 and args.pdf) else None
        rep = score_epub_quality(ep, src_pdf)
        status = "PASS" if rep.ok else "FLAG"
        if not rep.ok:
            failed += 1
        flags_s = ",".join(rep.flags) if rep.flags else "OK"
        print(
            f"[{status}] {rep.book_name[:44]:44s} | ret={rep.text_retention:5.1%} | "
            f"snap/pp={rep.snaps_per_page:4.2f} | avgP={rep.avg_para_words:4.1f} | "
            f"p={rep.p_count} h={rep.h_count} li={rep.li_count} toc={rep.toc_entries} | "
            f"dup_pg={rep.dup_page_anchors} | {flags_s}"
        )

    if args.sheet:
        render_iphone_contact_sheet(args.epubs, args.sheet, dark_mode=False)
        print(f"Wrote Light contact sheet: {args.sheet}")
    if args.dark_sheet:
        render_iphone_contact_sheet(args.epubs, args.dark_sheet, dark_mode=True)
        print(f"Wrote Dark contact sheet:  {args.dark_sheet}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
