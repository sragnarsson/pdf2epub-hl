"""Deterministic structural, referential, and typographic audit for generated EPUB 3 files."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

GARBLE_PATTERNS = [
    ("cmsy_mapsto_garble", re.compile(r"7→|7\u2192")),
    ("overlaid_neq_garble", re.compile(r"\u0338=")),
    ("stray_u2010", re.compile(r"\u2010")),
    ("raw_arxiv_uri", re.compile(r'href="arXiv:', re.IGNORECASE)),
    ("replacement_char", re.compile(r"\ufffd")),
]


@dataclass
class EpubAuditResult:
    """Comprehensive pass/fail audit summary for an EPUB 3 package."""

    epub_path: str
    valid_mimetype: bool
    xhtml_files: int
    xml_errors: list[str] = field(default_factory=list)
    dup_ids: list[str] = field(default_factory=list)
    broken_links: list[str] = field(default_factory=list)
    missing_manifest_files: list[str] = field(default_factory=list)
    garble_hits: dict[str, int] = field(default_factory=dict)
    pua_chars: int = 0
    total_images: int = 0
    total_footnotes: int = 0
    total_internal_links: int = 0
    total_text_chars: int = 0
    dup_page_anchors: int = 0

    @property
    def passed(self) -> bool:
        return (
            self.valid_mimetype
            and not self.xml_errors
            and not self.dup_ids
            and self.dup_page_anchors == 0
            and not self.broken_links
            and not self.missing_manifest_files
            and sum(self.garble_hits.values()) == 0
            and self.pua_chars == 0
        )


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def audit_epub(epub_path: Path) -> EpubAuditResult:
    """Run strict XML, ID uniqueness, internal link, manifest, and glyph-hygiene audits."""
    xml_errors: list[str] = []
    dup_ids: list[str] = []
    broken_links: list[str] = []
    missing_manifest: list[str] = []
    garble_hits: dict[str, int] = {name: 0 for name, _ in GARBLE_PATTERNS}
    pua_chars = 0
    total_images = 0
    total_footnotes = 0
    total_internal_links = 0
    total_text_chars = 0
    xhtml_files = 0
    seen_page_anchors: set[str] = set()
    dup_page_anchors = 0

    with zipfile.ZipFile(epub_path, "r") as zf:
        infos = zf.infolist()
        valid_mimetype = (
            bool(infos)
            and infos[0].filename == "mimetype"
            and infos[0].compress_type == zipfile.ZIP_STORED
            and zf.read("mimetype").strip() == b"application/epub+zip"
        )
        all_names = set(zf.namelist())

        # Parse OPF manifest if present
        opf_names = [n for n in all_names if n.endswith(".opf")]
        for opf in opf_names:
            opf_dir = opf.rsplit("/", 1)[0] + "/" if "/" in opf else ""
            raw_opf = zf.read(opf).decode("utf-8", errors="replace")
            try:
                opf_root = ET.fromstring(raw_opf)
                for item in opf_root.iter():
                    if _strip_ns(item.tag) == "item":
                        href = item.attrib.get("href", "")
                        full = opf_dir + href
                        if full not in all_names:
                            missing_manifest.append(full)
                        if item.attrib.get("media-type", "").startswith("image/"):
                            total_images += 1
            except ET.ParseError as exc:
                xml_errors.append(f"{opf}: {exc}")

        # Pass 1: parse all XHTML/NCX files and collect all IDs per file
        ids_by_file: dict[str, set[str]] = {}
        links_by_file: dict[str, list[str]] = {}

        for name in sorted(all_names):
            if not name.endswith((".xhtml", ".ncx")):
                continue
            raw = zf.read(name).decode("utf-8", errors="replace")
            try:
                root = ET.fromstring(raw)
            except ET.ParseError as exc:
                xml_errors.append(f"{name}: {exc}")
                continue

            if name.endswith(".xhtml"):
                xhtml_files += 1
                for gname, pat in GARBLE_PATTERNS:
                    garble_hits[gname] += len(pat.findall(raw))

                file_ids: set[str] = set()
                file_links: list[str] = []
                for elem in root.iter():
                    eid = elem.attrib.get("id")
                    if eid:
                        if eid in file_ids:
                            dup_ids.append(f"{name}#{eid}")
                        file_ids.add(eid)
                        if eid.startswith("p-") and eid[2:].isdigit():
                            if eid in seen_page_anchors:
                                dup_page_anchors += 1
                            else:
                                seen_page_anchors.add(eid)
                    tag = _strip_ns(elem.tag)
                    if tag == "a":
                        href = elem.attrib.get("href", "")
                        if href and not href.startswith(("http://", "https://", "mailto:")):
                            file_links.append(href)
                    if tag == "aside" and (
                        elem.attrib.get("{http://www.idpf.org/2007/ops}type") == "footnote"
                        or "footnote" in elem.attrib.get("class", "").split()
                    ):
                        total_footnotes += 1

                text_body = "".join(root.itertext())
                total_text_chars += len(text_body.strip())
                for ch in text_body:
                    o = ord(ch)
                    if 0xE000 <= o <= 0xF8FF:
                        pua_chars += 1

                ids_by_file[name] = file_ids
                links_by_file[name] = file_links

        # Pass 2: verify every internal href resolves to a real file + target ID
        for src_file, hrefs in links_by_file.items():
            base_dir = src_file.rsplit("/", 1)[0] + "/" if "/" in src_file else ""
            for href in hrefs:
                total_internal_links += 1
                if href.startswith("#"):
                    target_file = src_file
                    frag = href[1:]
                elif "#" in href:
                    rel, frag = href.split("#", 1)
                    target_file = base_dir + rel
                else:
                    target_file = base_dir + href
                    frag = ""
                if target_file not in ids_by_file:
                    broken_links.append(f"{src_file} -> {href} (missing file)")
                elif frag and frag not in ids_by_file[target_file]:
                    broken_links.append(f"{src_file} -> {href} (missing id)")

    return EpubAuditResult(
        epub_path=str(epub_path),
        valid_mimetype=valid_mimetype,
        xhtml_files=xhtml_files,
        xml_errors=xml_errors,
        dup_ids=dup_ids,
        broken_links=broken_links,
        missing_manifest_files=missing_manifest,
        garble_hits=garble_hits,
        pua_chars=pua_chars,
        total_images=total_images,
        total_footnotes=total_footnotes,
        total_internal_links=total_internal_links,
        total_text_chars=total_text_chars,
        dup_page_anchors=dup_page_anchors,
    )
