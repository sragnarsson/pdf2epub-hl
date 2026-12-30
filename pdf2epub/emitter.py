"""Unified Apple Books iPhone EPUB 3 emitter driven by `policy/current.py`.

Fixed deterministic plumbing (EPUB 3 packaging, Light/Dark CSS, white-card PNG snapshot
rendering, de-hyphenation, footnote popups, URI normalization, dual TOC) paired with the
HL-synthesized pure-code policy `decide(obs, state)`.
"""

from __future__ import annotations

import html
import importlib.util
import io
import re
import uuid
import zipfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import pymupdf
from PIL import Image, ImageChops

from pdf2epub.audit import EpubAuditResult, audit_epub
from pdf2epub.extract import ExtractedBlock, extract_doc_profile, extract_page_blocks

COMPOUND_HYPHEN_PREFIXES = frozenset(
    {
        "self",
        "non",
        "pre",
        "post",
        "anti",
        "multi",
        "sub",
        "co",
        "re",
        "cross",
        "real",
        "high",
        "low",
        "open",
        "well",
        "full",
        "fine",
        "zero",
        "one",
        "two",
        "three",
        "n",
        "k",
    }
)

APPLE_BOOKS_CSS = """\
:root {
  color-scheme: light dark;
}
html, body {
  margin: 0;
  padding: 0;
  font-family: Georgia, "Iowan Old Style", serif;
  line-height: 1.55;
  -webkit-text-size-adjust: 100%;
}
body {
  padding: 0.4rem 0.6rem;
}
h1, h2, h3, h4 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
  line-height: 1.25;
  break-after: avoid;
  page-break-after: avoid;
  margin-top: 1.3em;
  margin-bottom: 0.5em;
}
h1 { font-size: 1.45em; }
h2 { font-size: 1.22em; }
h3 { font-size: 1.08em; }
p {
  margin: 0 0 0.72em 0;
  text-align: left;
  hyphens: auto;
  -webkit-hyphens: auto;
}
.math-sym {
  font-family: "STIXGeneral", "Cambria Math", "Apple Symbols", serif;
}
pre.code-block {
  font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  font-size: 0.80em;
  line-height: 1.42;
  background: rgba(128, 128, 128, 0.10);
  border-left: 3px solid rgba(128, 128, 128, 0.35);
  border-radius: 6px;
  padding: 0.65em 0.75em;
  overflow-x: auto;
  white-space: pre;
  margin: 0.85em 0;
  break-inside: avoid;
}
aside.callout {
  background: rgba(128, 128, 128, 0.09);
  border-left: 3.5px solid rgba(70, 120, 190, 0.75);
  border-radius: 6px;
  padding: 0.7em 0.85em;
  margin: 0.95em 0;
}
aside.callout p:last-child {
  margin-bottom: 0;
}
figure.snap-figure {
  margin: 1.0em 0;
  text-align: center;
  break-inside: avoid;
}
figure.snap-figure img {
  max-width: 100%;
  height: auto;
  background: #ffffff;
  border-radius: 6px;
  padding: 6px;
  box-sizing: border-box;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.14);
}
figcaption {
  font-family: -apple-system, BlinkMacSystemFont, sans-serif;
  font-size: 0.86em;
  opacity: 0.82;
  margin-top: 0.4em;
  text-align: left;
}
ul.book-list {
  margin: 0.5em 0 0.8em 0;
  padding-left: 1.35em;
}
ul.book-list li {
  margin-bottom: 0.35em;
}
section.footnotes {
  margin-top: 1.8em;
  padding-top: 0.8em;
  border-top: 1px solid rgba(128, 128, 128, 0.3);
  font-size: 0.88em;
}
aside.footnote {
  margin: 0.45em 0;
}
table {
  width: 100%;
  border-collapse: collapse;
  word-break: normal;
  overflow-wrap: break-word;
}
td a, p a {
  overflow-wrap: anywhere;
}
@media (prefers-color-scheme: dark) {
  pre.code-block {
    background: rgba(255, 255, 255, 0.08);
    border-left-color: rgba(255, 255, 255, 0.30);
  }
  aside.callout {
    background: rgba(255, 255, 255, 0.07);
    border-left-color: rgba(120, 175, 255, 0.80);
  }
  figure.snap-figure img {
    background: #ffffff;
  }
}
"""


def _load_policy(policy_path: Path | None) -> ModuleType:
    if policy_path is None:
        from policy import current as policy_mod

        return policy_mod
    spec = importlib.util.spec_from_file_location("pdf2epub_runtime_policy", policy_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load policy from {policy_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ue000-\uf8ff\ufffd]")


def _esc(text: str) -> str:
    cleaned = (
        XML_ILLEGAL_RE.sub("", text)
        .replace("\u2010", "-")
        .replace("7→", "↦")
        .replace("7\u2192", "↦")
        .replace("\u0338=", "≠")
    )
    return html.escape(cleaned, quote=True)


def _normalize_url(url: str) -> str:
    if url.lower().startswith("arxiv:"):
        ident = url.split(":", 1)[1].strip()
        return f"https://arxiv.org/abs/{ident}"
    return url


def _join_lines_dehyphen(lines: list[str]) -> str:
    """Join wrapped prose lines, cleanly stripping U+2010 and non-compound ASCII hyphens."""
    out = ""
    for raw in lines:
        s = raw.strip()
        if not s:
            continue
        if not out:
            out = s
            continue
        if out.endswith("\u2010"):
            out = out[:-1] + s
        elif out.endswith("-") and len(out) >= 2 and out[-2].isalpha() and s[0].islower():
            last_word = re.split(r"[^A-Za-z]+", out[:-1])[-1].lower()
            if last_word in COMPOUND_HYPHEN_PREFIXES:
                out = out + s
            else:
                out = out[:-1] + s
        else:
            out = out + " " + s
    return out.replace("\u2010", "-")


def _render_snapshot_png(page: pymupdf.Page, rect: pymupdf.Rect, dpi: int = 240) -> bytes:
    """Render a white-card auto-trimmed PNG snapshot for diagrams, tall math, or wide tables."""
    clip = rect & page.rect
    if clip.is_empty or clip.width < 4 or clip.height < 4:
        return b""
    padded = pymupdf.Rect(
        max(page.rect.x0, clip.x0 - 6.0),
        max(page.rect.y0, clip.y0 - 6.0),
        min(page.rect.x1, clip.x1 + 6.0),
        min(page.rect.y1, clip.y1 + 6.0),
    )
    pix = page.get_pixmap(dpi=dpi, clip=padded, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    bg = Image.new("RGB", img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg)
    bbox = diff.getbbox()
    if bbox:
        pad_px = 10
        x0 = max(0, bbox[0] - pad_px)
        y0 = max(0, bbox[1] - pad_px)
        x1 = min(img.width, bbox[2] + pad_px)
        y1 = min(img.height, bbox[3] + pad_px)
        img = img.crop((x0, y0, x1, y1))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


@dataclass
class BuildSummary:
    """Result returned by `convert_pdf_to_epub`."""

    output_epub: Path
    pages_processed: int
    chapters: int
    action_counts: dict[str, int]
    snapshots_emitted: int
    audit: EpubAuditResult


def convert_pdf_to_epub(
    pdf_path: Path,
    epub_path: Path,
    *,
    policy_path: Path | None = None,
    title: str | None = None,
    author: str | None = None,
    max_pages: int | None = None,
    dpi: int = 240,
) -> BuildSummary:
    """Convert a PDF to an Apple Books iPhone EPUB 3 using the HL `policy/current.py`."""
    policy_mod = _load_policy(policy_path)
    doc = pymupdf.open(pdf_path)
    profile = extract_doc_profile(doc)

    meta = doc.metadata or {}
    book_title = (title or meta.get("title") or pdf_path.stem).strip() or pdf_path.stem
    book_author = (author or meta.get("author") or "Unknown Author").strip() or "Unknown Author"
    n_pages = min(len(doc), max_pages) if max_pages else len(doc)

    # Determine chapter split pages from top-level PDF TOC (fallback: every 30 pages)
    raw_toc = doc.get_toc()
    split_starts: list[tuple[int, str]] = []
    seen_starts: set[int] = set()
    for lvl, ttitle, p1 in raw_toc:
        p0 = max(0, p1 - 1)
        if lvl == 1 and p0 < n_pages and p0 not in seen_starts:
            split_starts.append((p0, ttitle.strip() or f"Section {len(split_starts) + 1}"))
            seen_starts.add(p0)
    if not split_starts:
        for p0 in range(0, n_pages, 30):
            split_starts.append((p0, f"Part {len(split_starts) + 1}"))
    elif split_starts[0][0] > 0:
        split_starts.insert(0, (0, "Front Matter"))

    # Build chapter ranges
    chapters_spec: list[tuple[str, str, int, int]] = []
    for idx, (start_p, ch_title) in enumerate(split_starts):
        end_p = split_starts[idx + 1][0] if idx + 1 < len(split_starts) else n_pages
        if start_p >= end_p:
            continue
        fname = f"ch{idx + 1:02d}.xhtml"
        chapters_spec.append((fname, ch_title, start_p, end_p))

    action_counts: dict[str, int] = {}
    images_map: dict[str, bytes] = {}
    chapter_xhtmls: dict[str, str] = {}
    nav_entries: list[tuple[str, str]] = []
    state: dict[str, Any] = {}
    snap_counter = 0

    for fname, ch_title, start_p, end_p in chapters_spec:
        body_parts: list[str] = [f'<h1 id="top">{_esc(ch_title)}</h1>']
        footnotes_html: list[str] = []
        fn_counter = 0
        nav_entries.append((fname, ch_title))

        for pno in range(start_p, end_p):
            p1 = pno + 1
            body_parts.append(f'<span id="p-{p1}" class="page-anchor"></span>')
            blocks: list[ExtractedBlock] = extract_page_blocks(doc, pno, profile)

            # Classify every block with the pure-code HL policy
            labeled: list[tuple[str, ExtractedBlock]] = []
            for blk in blocks:
                action, _ = policy_mod.decide(dict(blk.obs), state)
                action_counts[action] = action_counts.get(action, 0) + 1
                labeled.append((action, blk))

            # Emit semantic HTML, merging adjacent runs of code / callout / list_item / snapshot / body
            i = 0
            page = doc[pno]
            while i < len(labeled):
                action, blk = labeled[i]

                if action == "running_chrome":
                    i += 1
                    continue

                if action == "snapshot":
                    # Merge adjacent snapshot blocks vertically into one clean diagram/math band
                    rx0, ry0, rx1, ry1 = blk.bbox
                    j = i + 1
                    while j < len(labeled) and labeled[j][0] == "snapshot":
                        nb = labeled[j][1].bbox
                        if nb[1] - ry1 <= 28.0:
                            rx0 = min(rx0, nb[0])
                            ry0 = min(ry0, nb[1])
                            rx1 = max(rx1, nb[2])
                            ry1 = max(ry1, nb[3])
                            j += 1
                        else:
                            break
                    png = _render_snapshot_png(page, pymupdf.Rect(rx0, ry0, rx1, ry1), dpi=dpi)
                    if png:
                        snap_counter += 1
                        img_name = f"images/snap_{snap_counter:04d}.png"
                        images_map[img_name] = png
                        cap_html = ""
                        if j < len(labeled) and labeled[j][0] == "caption":
                            cap_html = f"<figcaption>{_esc(labeled[j][1].text)}</figcaption>"
                            j += 1
                        body_parts.append(
                            f'<figure class="snap-figure"><img src="{img_name}" alt="Diagram or formula" />{cap_html}</figure>'
                        )
                    i = j
                    continue

                if action == "heading":
                    h_lines = [blk.text]
                    j = i + 1
                    while (
                        j < len(labeled)
                        and labeled[j][0] == "heading"
                        and abs(labeled[j][1].obs["font_size_ratio"] - blk.obs["font_size_ratio"]) <= 0.12
                        and labeled[j][1].bbox[1] - labeled[j - 1][1].bbox[3] <= profile.body_size * 1.4
                    ):
                        h_lines.append(labeled[j][1].text)
                        j += 1
                    tag = "h2" if blk.obs["font_size_ratio"] >= 1.25 else "h3"
                    body_parts.append(f"<{tag}>{_esc(_join_lines_dehyphen(h_lines))}</{tag}>")
                    i = j
                    continue

                if action == "code":
                    code_blks = [blk]
                    j = i + 1
                    while j < len(labeled) and labeled[j][0] == "code":
                        code_blks.append(labeled[j][1])
                        j += 1
                    base_x = min(b.bbox[0] for b in code_blks)
                    char_w = max(4.2, profile.body_size * 0.54)
                    rendered = []
                    for cb in code_blks:
                        spaces = max(0, min(40, round((cb.bbox[0] - base_x) / char_w)))
                        rendered.append((" " * spaces) + cb.text)
                    body_parts.append(f'<pre class="code-block">{_esc(chr(10).join(rendered))}</pre>')
                    i = j
                    continue

                if action == "callout":
                    c_lines = [blk.text]
                    j = i + 1
                    while j < len(labeled) and labeled[j][0] == "callout":
                        c_lines.append(labeled[j][1].text)
                        j += 1
                    body_parts.append(
                        f'<aside class="callout"><p>{_esc(_join_lines_dehyphen(c_lines))}</p></aside>'
                    )
                    i = j
                    continue

                if action == "list_item":
                    items_html: list[str] = []
                    j = i
                    while j < len(labeled) and labeled[j][0] == "list_item":
                        items_html.append(f"<li>{_esc(labeled[j][1].text)}</li>")
                        j += 1
                    body_parts.append(f'<ul class="book-list">{"".join(items_html)}</ul>')
                    i = j
                    continue

                if action == "caption":
                    body_parts.append(f'<p class="caption"><em>{_esc(blk.text)}</em></p>')
                    i += 1
                    continue

                if action == "footnote":
                    fn_lines = [blk.text]
                    j = i + 1
                    while j < len(labeled) and labeled[j][0] == "footnote" and not labeled[j][1].obs["starts_with_fn_num"]:
                        fn_lines.append(labeled[j][1].text)
                        j += 1
                    fn_counter += 1
                    fid = f"fn-{p1}-{fn_counter}"
                    footnotes_html.append(
                        f'<aside id="{fid}" epub:type="footnote" class="footnote">'
                        f"<p>{_esc(_join_lines_dehyphen(fn_lines))}</p></aside>"
                    )
                    i = j
                    continue

                # Default: reflowable body paragraph grouping
                p_lines = [blk.text]
                j = i + 1
                while j < len(labeled) and labeled[j][0] == "body":
                    prev_b = labeled[j - 1][1]
                    cur_b = labeled[j][1]
                    gap = (cur_b.bbox[1] - prev_b.bbox[3]) / max(1.0, profile.body_size)
                    new_para_indent = cur_b.obs["indent_rel"] > 0.018 and prev_b.text.endswith((".", "!", "?", ":", '"', "”"))
                    if gap > 0.95 or new_para_indent:
                        break
                    p_lines.append(cur_b.text)
                    j += 1
                body_parts.append(f"<p>{_esc(_join_lines_dehyphen(p_lines))}</p>")
                i = j

        if footnotes_html:
            body_parts.append('<section class="footnotes"><h3>Notes</h3>' + "\n".join(footnotes_html) + "</section>")

        xhtml = (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en">\n'
            "<head>\n"
            f"  <title>{_esc(ch_title)}</title>\n"
            '  <link rel="stylesheet" type="text/css" href="styles.css" />\n'
            "</head>\n"
            "<body>\n"
            + "\n".join(body_parts)
            + "\n</body>\n</html>\n"
        )
        # Normalize any bare arXiv links if ever emitted
        xhtml = re.sub(r'href="(arXiv:[^"]+)"', lambda m: f'href="{_normalize_url(m.group(1))}"', xhtml)
        chapter_xhtmls[fname] = xhtml

    # Render page 1 as cover image
    cover_png = _render_snapshot_png(doc[0], doc[0].rect, dpi=180)
    if cover_png:
        images_map["images/cover.png"] = cover_png

    doc.close()

    # Package EPUB 3 compliant ZIP (mimetype entry 0 uncompressed)
    book_uuid = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'pdf2epub-hl:{book_title}')}"
    epub_path.parent.mkdir(parents=True, exist_ok=True)

    nav_items = "\n".join(f'      <li><a href="{fn}">{_esc(t)}</a></li>' for fn, t in nav_entries)
    nav_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" lang="en">\n'
        '<head><title>Table of Contents</title><link rel="stylesheet" type="text/css" href="styles.css" /></head>\n'
        '<body><nav epub:type="toc" id="toc"><h1>Contents</h1><ol>\n'
        f"{nav_items}\n"
        "</ol></nav></body></html>\n"
    )

    ncx_points = "\n".join(
        f'    <navPoint id="np-{idx}" playOrder="{idx}"><navLabel><text>{_esc(t)}</text></navLabel><content src="{fn}"/></navPoint>'
        for idx, (fn, t) in enumerate(nav_entries, start=1)
    )
    toc_ncx = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        f'  <head><meta name="dtb:uid" content="{book_uuid}"/></head>\n'
        f"  <docTitle><text>{_esc(book_title)}</text></docTitle>\n"
        f"  <navMap>\n{ncx_points}\n  </navMap>\n</ncx>\n"
    )

    manifest_items = [
        '<item id="css" href="styles.css" media-type="text/css"/>',
        '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
    ]
    spine_items: list[str] = []

    if "images/cover.png" in images_map:
        manifest_items.append(
            '<item id="cover-img" href="images/cover.png" media-type="image/png" properties="cover-image"/>'
        )
        manifest_items.append(
            '<item id="cover" href="cover.xhtml" media-type="application/xhtml+xml"/>'
        )
        spine_items.append('<itemref idref="cover"/>')

    for idx, (fn, _, _, _) in enumerate(chapters_spec, start=1):
        cid = f"ch{idx:02d}"
        manifest_items.append(f'<item id="{cid}" href="{fn}" media-type="application/xhtml+xml"/>')
        spine_items.append(f'<itemref idref="{cid}"/>')

    for img_idx, img_name in enumerate(sorted(images_map), start=1):
        if img_name == "images/cover.png":
            continue
        manifest_items.append(
            f'<item id="img{img_idx:04d}" href="{img_name}" media-type="image/png"/>'
        )

    content_opf = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid" '
        'prefix="ibooks: http://vocabulary.itunes.apple.com/rdf/ibooks/vocabulary-extensions-1.0/">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'    <dc:identifier id="uid">{book_uuid}</dc:identifier>\n'
        f"    <dc:title>{_esc(book_title)}</dc:title>\n"
        f"    <dc:creator>{_esc(book_author)}</dc:creator>\n"
        "    <dc:language>en</dc:language>\n"
        '    <meta property="dcterms:modified">2026-12-30T00:00:00Z</meta>\n'
        '    <meta property="ibooks:specified-fonts">false</meta>\n'
        "  </metadata>\n"
        "  <manifest>\n    "
        + "\n    ".join(manifest_items)
        + "\n  </manifest>\n"
        '  <spine toc="ncx">\n    '
        + "\n    ".join(spine_items)
        + "\n  </spine>\n"
        "</package>\n"
    )

    container_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        "  <rootfiles>\n"
        '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        "  </rootfiles>\n"
        "</container>\n"
    )

    cover_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" lang="en">\n'
        '<head><title>Cover</title><style>html,body{margin:0;padding:0;height:100%;text-align:center;}'
        'img{max-width:100%;max-height:100%;object-fit:contain;}</style></head>\n'
        '<body><img src="images/cover.png" alt="Cover"/></body></html>\n'
    )

    with zipfile.ZipFile(epub_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", content_opf)
        zf.writestr("OEBPS/styles.css", APPLE_BOOKS_CSS)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml)
        zf.writestr("OEBPS/toc.ncx", toc_ncx)
        if "images/cover.png" in images_map:
            zf.writestr("OEBPS/cover.xhtml", cover_xhtml)
        for fn, xhtml in chapter_xhtmls.items():
            zf.writestr(f"OEBPS/{fn}", xhtml)
        for img_name, png_bytes in images_map.items():
            zf.writestr(f"OEBPS/{img_name}", png_bytes)

    audit = audit_epub(epub_path)
    return BuildSummary(
        output_epub=epub_path,
        pages_processed=n_pages,
        chapters=len(chapters_spec),
        action_counts=action_counts,
        snapshots_emitted=snap_counter,
        audit=audit,
    )
