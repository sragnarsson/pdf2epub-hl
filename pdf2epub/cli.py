"""Command-line interface for converting PDFs to Apple Books EPUB 3 using the HL policy."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pdf2epub.emitter import convert_pdf_to_epub


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pdf2epub",
        description="Convert a technical PDF to an Apple Books iPhone EPUB 3 via policy/current.py",
    )
    parser.add_argument("input_pdf", type=Path, help="Input PDF file path")
    parser.add_argument("output_epub", type=Path, help="Output EPUB 3 file path")
    parser.add_argument("--policy", type=Path, default=None, help="Optional policy .py path")
    parser.add_argument("--title", type=str, default=None, help="Override book title")
    parser.add_argument("--author", type=str, default=None, help="Override book author")
    parser.add_argument("--max-pages", type=int, default=None, help="Limit pages for fast QA")
    parser.add_argument("--dpi", type=int, default=240, help="Snapshot DPI (default: 240)")
    args = parser.parse_args(argv)

    summary = convert_pdf_to_epub(
        args.input_pdf,
        args.output_epub,
        policy_path=args.policy,
        title=args.title,
        author=args.author,
        max_pages=args.max_pages,
        dpi=args.dpi,
    )
    a = summary.audit
    status = "PASS" if a.passed else "FAIL"
    print(f"[{status}] {summary.output_epub} ({summary.pages_processed} pp, {summary.chapters} ch)")
    print(
        f"  xhtml={a.xhtml_files} | images={a.total_images} | snapshots={summary.snapshots_emitted} "
        f"| footnotes={a.total_footnotes} | text_chars={a.total_text_chars}"
    )
    print(
        f"  xml_err={len(a.xml_errors)} | dup_ids={len(a.dup_ids)} "
        f"| broken_links={len(a.broken_links)} | pua={a.pua_chars} | garbles={sum(a.garble_hits.values())}"
    )
    print(f"  actions={dict(sorted(summary.action_counts.items()))}")
    return 0 if a.passed else 1


if __name__ == "__main__":
    sys.exit(main())
