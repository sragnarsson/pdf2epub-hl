# `pdf2epub-hl` — Heuristic Learning PDF → Apple Books EPUB 3 Engine

Built from [`sragnarsson/hl-template`](https://github.com/sragnarsson/hl-template). Uses offline **Heuristic Learning (HL)** to synthesize, contrastively debug, and compress a pure-Python, zero-LLM layout classification policy ([`policy/current.py`](policy/current.py)) paired with a deterministic Apple Books iPhone EPUB 3 extractor, emitter, and auditor ([`pdf2epub/`](pdf2epub/)).

## Architecture

1. **Deterministic Extractor (`pdf2epub/extract.py`)**
   - Producer-agnostic document fingerprinting (body font/size, margin x-bands, recurring header/footer y-bands, repeated icon xrefs, back-matter endnotes).
   - Embedded Type 1 `.pfb` glyph auto-decoder, LaTeX vector underscore restoration, double-rendered glyph deduplication.
   - Outputs **100% copyright-free** numeric/boolean `obs` dictionaries (zero raw book text or publisher names).
2. **HL Pure-Code Policy (`policy/current.py`)**
   - `decide(obs, state) -> (action, diag)` classifies each visual block/region into one of 9 semantic actions: `running_chrome`, `heading`, `body`, `code`, `callout`, `footnote`, `list_item`, `caption`, `snapshot`.
   - Evaluated via `uv run hl eval` on 393 real-book-aligned observations with **leave-one-producer-out validation** (`train`: O'Reilly Antenna House, classic pdfTeX+Euler, MIT Press Acrobat/iText; `val`: unseen modern pdfTeX+`newpxmath`+TikZ) plus 20 non-negotiable visual-QA regressions in `task/golden.json`.
3. **Unified Apple Books EPUB 3 Emitter & Auditor (`pdf2epub/emitter.py`, `pdf2epub/audit.py`)**
   - Converts any PDF end-to-end via `uv run pdf2epub input.pdf output.epub`.
   - Uncompressed `mimetype`, `ibooks:specified-fonts=false`, Light + Dark Mode CSS, auto-trimmed white-card PNG snapshots, de-hyphenation, native `epub:type="footnote"` popups, strict XML + referential integrity audit.

## Quickstart

```bash
uv sync
uv run hl status
uv run hl eval --kind explore --hypothesis "Check current policy"
uv run pdf2epub /path/to/book.pdf out/book.epub
uv run pytest
```
