"""Build copyright-free dev & golden HL datasets by aligning verified EPUBs to source PDFs.

Reads local source PDFs and their visually-verified Apple Books EPUB 3 outputs, aligns
each PDF page via `#p-XXX` anchors to ground-truth semantic HTML roles, and exports ONLY
purely numeric/boolean structural feature vectors (`obs`) — zero raw book text is written.
"""

from __future__ import annotations

import json
import random
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pymupdf

from pdf2epub.extract import extract_doc_profile, extract_page_blocks

SCRATCH_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "b5b744de-14a4-4477-af9f-eda913f46402/scratch"
)

BOOKS = [
    {
        "producer": "oreilly_ah",
        "split": "train",
        "pdf": SCRATCH_ROOT / "book" / "source.pdf",
        "epub": SCRATCH_ROOT / "book" / "Hands-On Large Language Models.epub",
    },
    {
        "producer": "latex_cm_euler",
        "split": "train",
        "pdf": SCRATCH_ROOT / "book2" / "source.pdf",
        "epub": SCRATCH_ROOT / "book2" / "Elements of Programming.epub",
    },
    {
        "producer": "mit_acrobat",
        "split": "train",
        "pdf": SCRATCH_ROOT / "book3" / "source.pdf",
        "epub": SCRATCH_ROOT / "book3" / "Building Ontologies with Basic Formal Ontology.epub",
    },
    {
        "producer": "latex_newpx_tikz",
        "split": "val",
        "pdf": SCRATCH_ROOT / "book4" / "source.pdf",
        "epub": SCRATCH_ROOT / "book4" / "Seven Sketches in Compositionality.epub",
    },
]

CALLOUT_CLASSES = {
    "callout",
    "callout-note",
    "callout-tip",
    "callout-box",
    "sidebar",
    "output-block",
    "theorem",
    "concept-def",
    "def-block",
    "box-def",
    "box-ex",
    "box-thm",
}
CAPTION_CLASSES = {"table-caption", "table-cap-top"}
HEADING_CLASSES = {"chapter-num", "chapter-title", "part-num", "part-title", "front-title"}
LIST_CLASSES = {"letter-item"}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w]+", " ", s.lower())).strip()


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _index_epub_pages(epub_path: Path) -> tuple[dict[int, dict[str, list[str]]], list[str], dict[int, int]]:
    """Parse verified EPUB XHTML files and collect normalized text per (page_1idx, role)."""
    page_role_texts: dict[int, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    all_footnotes: list[str] = []
    page_fig_counts: Counter[int] = Counter()

    with zipfile.ZipFile(epub_path) as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".xhtml") or "nav" in name or "cover" in name:
                continue
            raw = zf.read(name).decode("utf-8", errors="ignore")
            try:
                root = ET.fromstring(raw)
            except ET.ParseError:
                continue

            cur_page = 0

            def walk(elem: ET.Element, inherited_role: str | None) -> None:
                nonlocal cur_page
                tag = _strip_ns(elem.tag)
                eid = elem.attrib.get("id", "")
                if eid.startswith("p-") and eid[2:].isdigit():
                    cur_page = int(eid[2:])

                cls_set = set(elem.attrib.get("class", "").split())
                role = inherited_role

                if tag == "aside" and ("footnote" in cls_set or elem.attrib.get("{http://www.idpf.org/2007/ops}type") == "footnote"):
                    ft = _norm("".join(elem.itertext()))
                    if ft:
                        all_footnotes.append(ft)
                    return

                if tag == "figure":
                    if cur_page > 0:
                        page_fig_counts[cur_page] += 1
                    for child in elem:
                        if _strip_ns(child.tag) == "figcaption":
                            ct = _norm("".join(child.itertext()))
                            if ct and cur_page > 0:
                                page_role_texts[cur_page]["caption"].append(ct)
                    return

                if tag in {"h1", "h2", "h3", "h4"} or (cls_set & HEADING_CLASSES):
                    role = "heading"
                elif tag == "pre" or "code-block" in cls_set:
                    role = "code"
                elif cls_set & CAPTION_CLASSES or tag == "figcaption":
                    role = "caption"
                elif cls_set & CALLOUT_CLASSES:
                    role = "callout"
                elif tag == "li" or (cls_set & LIST_CLASSES):
                    role = "list_item"
                elif tag == "p" and role is None:
                    role = "body"

                # Record leaf-level block text for the active page (and adjacent page for split blocks)
                if tag in {"h1", "h2", "h3", "h4", "pre", "p", "li", "figcaption"} or (
                    tag == "div" and (cls_set & (CALLOUT_CLASSES | HEADING_CLASSES))
                ):
                    txt = _norm("".join(elem.itertext()))
                    if txt and cur_page > 0 and role:
                        page_role_texts[cur_page][role].append(txt)

                for child in elem:
                    walk(child, role)

            walk(root, None)

    return page_role_texts, all_footnotes, dict(page_fig_counts)


def _text_in_bucket(norm_line: str, bucket: list[str]) -> bool:
    if len(norm_line) < 12:
        return any(norm_line == b for b in bucket)
    probe = norm_line[:48]
    for b in bucket:
        if probe in b or (len(b) >= 12 and b in norm_line):
            return True
    return False


def _match_block_label(
    norm_text: str,
    obs: dict[str, Any],
    p1: int,
    page_roles: dict[int, dict[str, list[str]]],
    all_footnotes: list[str],
    page_fig_counts: dict[int, int],
) -> str | None:
    """Determine ground-truth label for an extracted block from verified EPUB alignment."""
    # Pure visual figure/raster block
    if obs["is_visual_only"]:
        return "snapshot" if page_fig_counts.get(p1, 0) > 0 else None

    if not norm_text:
        return "snapshot" if obs["has_tall_math_ext"] and page_fig_counts.get(p1, 0) > 0 else None

    # Gather candidate buckets from this page (+/- 1 page for cross-page merges)
    merged: dict[str, list[str]] = defaultdict(list)
    for adj in (p1, p1 - 1, p1 + 1):
        for role, texts in page_roles.get(adj, {}).items():
            merged[role].extend(texts)

    # 0. Strict running header/footer margin check BEFORE heading text matching
    #    (running headers literally repeat the chapter <h1> text in the top margin!)
    if (
        (obs["y1_norm"] <= 0.088 and obs["font_size_ratio"] < 1.18 and obs["line_gap_below_ratio"] >= 1.1)
        or (obs["y_norm"] >= 0.915 and obs["is_page_num_only"])
        or (obs["matches_repeat_footer_y"] and obs["y_norm"] >= 0.90 and not obs["has_footnote_rule_above"] and not obs["is_in_back_matter_notes"])
    ):
        return "running_chrome"

    # 1. Check footnote/endnote matches (exact against verified EPUB footnote corpus)
    if (
        obs["has_footnote_rule_above"]
        or obs["is_in_back_matter_notes"]
        or (obs["y_norm"] >= 0.72 and obs["font_size_ratio"] <= 0.92)
    ) and _text_in_bucket(norm_text, all_footnotes):
        return "footnote"

    # 2. Check explicit semantic roles in priority order
    for role in ("caption", "heading", "code", "callout", "list_item", "body"):
        if _text_in_bucket(norm_text, merged.get(role, [])):
            return role

    # 3. Not found in any EPUB text on this page -> either running_chrome or snapshot!
    if (obs["matches_repeat_header_y"] or obs["matches_repeat_footer_y"] or obs["is_page_num_only"]) and (
        obs["y_norm"] < 0.12 or obs["y1_norm"] > 0.88
    ):
        return "running_chrome"

    if page_fig_counts.get(p1, 0) > 0 and (
        obs["overlaps_raster"]
        or obs["has_tall_math_ext"]
        or obs["has_stacked_fraction_bar"]
        or obs["nearby_vector_count"] >= 3
        or obs["estimated_cols"] >= 4
    ):
        return "snapshot"

    return None


def main() -> None:
    rng = random.Random(2026)
    per_book_by_label: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for cfg in BOOKS:
        producer = cfg["producer"]
        split = cfg["split"]
        pdf_path = cfg["pdf"]
        epub_path = cfg["epub"]
        print(f"Aligning {producer} ({split}) from {pdf_path.name} <-> {epub_path.name} ...")

        page_roles, all_footnotes, page_fig_counts = _index_epub_pages(epub_path)
        doc = pymupdf.open(pdf_path)
        profile = extract_doc_profile(doc)

        # Sample across the whole book (skip first 4 title/copyright pages, keep notes/chapters)
        n_pages = len(doc)
        step = max(1, n_pages // 85)
        candidate_pages = sorted(
            set(range(4, n_pages - 2, step))
            | set(sorted(profile.back_matter_note_pages)[:10])
        )

        counts = Counter()
        for pno in candidate_pages:
            p1 = pno + 1
            blocks = extract_page_blocks(doc, pno, profile)
            for blk in blocks:
                norm_t = _norm(blk.text)
                label = _match_block_label(
                    norm_t, blk.obs, p1, page_roles, all_footnotes, page_fig_counts
                )
                if label is None:
                    continue
                counts[label] += 1
                per_book_by_label[(producer, label)].append(
                    {
                        "producer": producer,
                        "split": split,
                        "page_bucket": int(pno // 25),
                        "obs": blk.obs,
                        "target": label,
                    }
                )
        doc.close()
        print(f"  aligned counts ({producer}): {dict(sorted(counts.items()))}")

    # Stratified balanced sample: up to 16 per (producer, label) so rare classes (footnote,
    # caption, snapshot, callout, code, heading, running_chrome) carry real weight alongside body.
    dataset: list[dict[str, Any]] = []
    idx = 0
    for (producer, label), items in sorted(per_book_by_label.items()):
        cap = 14 if label == "body" else 12
        rng.shuffle(items)
        chosen = items[:cap]
        for item in chosen:
            idx += 1
            dataset.append(
                {
                    "sample_id": f"{item['split']}-{producer[:4]}-{label[:4]}-{idx:03d}",
                    "obs": item["obs"],
                    "target": item["target"],
                    "metadata": {
                        "split": item["split"],
                        "producer_group": item["producer"],
                    },
                }
            )

    out_path = Path("task/dev_dataset.json")
    out_path.write_text(json.dumps(dataset, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Summary stats
    by_split = Counter(d["metadata"]["split"] for d in dataset)
    by_label = Counter(d["target"] for d in dataset)
    print(f"\nWrote {len(dataset)} copyright-free samples to {out_path}")
    print(f"  by split: {dict(by_split)}")
    print(f"  by label: {dict(sorted(by_label.items()))}")


if __name__ == "__main__":
    main()
