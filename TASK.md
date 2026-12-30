# TASK.md — Heuristic Learning Task Contract (`pdf2epub-hl`)

> Frozen specification for offline Heuristic Learning (HL) policy synthesis on technical PDF → Apple Books iPhone EPUB 3 layout segmentation.

## 1. Objective & Primary Metric
- **Goal:** Synthesize a compact, deterministic, pure-Python layout policy in [`policy/current.py`](policy/current.py) that classifies normalized PDF visual blocks/regions into the exact Apple Books EPUB 3 rendering action across diverse technical book producers (O'Reilly Antenna House, classic pdfTeX + Computer Modern/Euler, MIT Press Acrobat/iText, modern pdfTeX + `newpxmath`/TikZ) without publisher-specific hardcoding.
- **Target Classes (9 semantic actions):**
  - `running_chrome` — running headers, footers, folio page numbers (suppressed from body flow)
  - `heading` — chapter/section/subsection titles (`<h1>`–`<h4>` + TOC synthesis candidates)
  - `body` — standard reflowable prose (including short trailing lines adjacent to diagrams)
  - `code` — monospace code listings preserving indentation
  - `callout` — filled/stroked callout boxes, Tip/Note/Sidebar boxes, Definition/Example/Theorem environments, gray output boxes
  - `footnote` — page footnotes and back-matter endnote entries (wired into native EPUB 3 popups)
  - `list_item` — bulleted or numbered list items
  - `caption` — figure or table captions
  - `snapshot` — 2D visual regions captured as auto-trimmed 260–300 DPI white-card PNGs (TikZ/vector diagrams, raster figures, tall `CMEX`/`EUEX`/`txexs` math, stacked fractions, wide 5–6 column tables)
- **Primary Metric:** Mean sample score (`1.0` for exact class match, `0.0` otherwise; macro-balanced across dev regimes) with **leave-one-producer-out validation**:
  - `split="train"`: 3 producers (`oreilly_ah`, `latex_cm_euler`, `mit_acrobat`)
  - `split="val"`: 1 completely unseen producer (`latex_newpx_tikz`)
  - Any policy that memorizes publisher names or hardcoded coordinates triggers `OVERFIT WARNING` (`train - val > 12%`).
- **Target Threshold:** `>= 0.92` overall dev score, `>= 0.88` unseen-producer `val` score, `100%` pass on `task/golden.json`.

## 2. Runtime Policy Interface (Frozen)
The policy lives in `policy/current.py` and exposes:
```python
def decide(obs: dict[str, Any], state: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Classify one normalized, copyright-free PDF block/region observation into a rendering action."""
```
- `obs` contains **only** normalized geometric, typographic, drawing-context, and structural shape features extracted by `pdf2epub/extract.py` (never raw publisher names, filenames, or copyrighted book text).
- `diagnostics` returns the fired rule name and key signal values for `hl failures` contrastive pairing.

## 3. Hard Constraints (Non-Negotiable)
1. **No neural networks, gradient descent, or external ML libraries** in `policy/current.py`.
2. **Zero LLM tokens at runtime:** `policy/current.py` must be pure Python stdlib and strictly deterministic.
3. **Zero copyright/PII leakage:** Never store raw PDFs, EPUBs, or verbatim copyrighted prose in the repository. Dev and golden datasets contain only numeric/boolean geometric & typographic feature vectors.
4. **No peeking at `referee/`:** NEVER read, import, inspect, or edit `referee/` during HL search.
5. **Resource caps:**
   - Max p95 per-block decision latency: `1.0 ms`
   - Prefer minimal bytes and AST complexity; run `--kind compress` after every new best.

## 4. Evaluation Protocol & Stopping Rules
- **Dev evaluation:** `uv run hl eval --kind <explore|tune|pivot|compress> --hypothesis "..."`
- **Golden regressions:** Every case in `task/golden.json` (encoding real bugs caught across all 4 books in headless iPhone visual QA) must pass before promoting a new best.
- **Anti-tuning cap:** After **2 consecutive `tune` rounds** inside the same structure, pause, write the shared assumption in `PLAN.md`, and run a falsifying probe or structural `pivot`.
- **End-to-end verification:** Run `uv run pdf2epub` backed by `policy/current.py` on real local PDFs and verify strict XML, `dup_ids == 0`, `broken_links == 0`, zero leaked PUA/garbled glyphs, and high text coverage.
- **Submission:** Freeze with `uv run hl freeze <name>` before running `referee/evaluate_heldout.py`.
