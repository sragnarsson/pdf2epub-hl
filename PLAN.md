# PLAN.md — Active Hypotheses, Assumptions & Compression Board (`pdf2epub-hl`)

> Preserve history in this file. Never delete past hypotheses—mark them `confirmed`, `falsified`, or `superseded` with the corresponding trial ID.

## Current Best
- **Trial ID:** `T0007` (`freeze/v2`, `sha256=bc92abbe2ad4`)
- **Structure:** `regime-v3` (compressed, 90 LOC / 5,229 B / 977 AST nodes, p95 = 0.006 ms)
- **Primary Metric:** `dev_score = 0.9109` (`train = 0.9349`, unseen-producer `val = 0.8256`, `overfit_gap = +0.1093`), `golden = 20/20`

## Shared Structural Assumptions Under Test
1. **Assumption A (Seed):** Simple font-size thresholds (`font_size_ratio >= 1.25` → heading, `mono >= 0.65` → code, `overlaps_raster` → snapshot) suffice across producers.
   - **Falsifying probe (`T0001`):** **Falsified** (`dev = 0.2824`, `golden = 3/20`). Uncovered PyMuPDF `rect.is_empty == True` dropping 0-height horizontal rules and single-line extraction discarding paragraph-head lead cues.
2. **Assumption B (`regime-v1`):** Filled rectangles always mean `callout`, and stroked/horizontal-rule brackets precede `heading`.
   - **Falsifying probe (`T0002` → `T0003`):** **Falsified** on `train` contrastive pairs. Filled diagram nodes route to `snapshot`, headings precede loose stroked rules, running chrome guards monospace `code`.
3. **Assumption C (`regime-v2`):** Single-line `indent_rel` alone separates first-line paragraph indents from hanging-indent lists and inset admonition blocks.
   - **Falsifying probe (`T0004` → `T0006`):** **Falsified** on `train`. Adding geometric vertical continuity (`prev_same_indent`, `next_same_indent`) cleanly separates multi-line inset admonitions (`indent >= 0.095, 0.82 <= sz <= 0.96, same_ind`) and hanging-indent list continuations (including tight-above / gap-below final wrapped list lines) from 1-line paragraph indents and centered single-line equations.

## Active Hypothesis Queue
| ID | Kind (`explore`/`tune`/`pivot`/`compress`) | Hypothesis | Diverging Case (Where it differs from current best) | Status | Trial ID |
| :--- | :--- | :--- | :--- | :--- | :--- |
| H1 | `explore` | Establish naive size/mono/raster baseline and catalog shared failures across 4 producers | All dev + golden samples | `confirmed` (baseline + feature-erasure fix) | `T0001` |
| H2 | `pivot` | Producer-agnostic 9-class regime policy | All 17 failing golden cases + 210 dev flips (`0.2824 -> 0.7913`) | `confirmed` | `T0002` |
| H3 | `pivot` | Separate filled diagram nodes from callouts, guard chrome from code, prioritize headings before stroked rules, add hanging-indent list detection | 27 dev fixes vs 3 regressions (`0.7913 -> 0.8524`, unseen `val: 0.7442 -> 0.8140`) | `confirmed` | `T0003` |
| H4 | `compress` | Merge redundant predicates and alias lookups in `regime-v2` | `0` fixed / `0` regressed (`-25%` B, `-41%` LOC, `-185` AST) | `confirmed` (`freeze/v1`) | `T0004` |
| H5 | `pivot` | Add inset admonition rule, unify filled+stroked diagram nodes, protect Notes subheadings, add vertical indent continuity (`prev_same_indent`/`next_same_indent`) | 23 fixes vs 6 regressions (`0.8524 -> 0.8957`, unseen `val: 0.8140 -> 0.8256`) | `confirmed` | `T0005` |
| H6 | `tune` | Require multi-line `same_ind` on inset admonitions and allow any word count on tight-above / gap-below final wrapped hanging-indent list lines | Fixes all 6 `T0005` regressions with 0 new regressions (`0.8957 -> 0.9109`) | `confirmed` | `T0006` |
| H7 | `compress` | Drop unused `r_indent` and merge snapshot/footnote/list clauses in `regime-v3` | `0` fixed / `0` regressed (`-219 B`, `-59 AST`) | `confirmed` (`freeze/v2`) | `T0007` |

## Compression & Refactoring Log
- **`T0004` (`regime-v2`):** `6,252 B -> 4,679 B` (`-1,573 B`), `116 LOC -> 68 LOC` (`-48 LOC`), `1,086 -> 901 AST nodes` (`-185`) with `0` regressions.
- **`T0007` (`regime-v3`):** `5,448 B -> 5,229 B` (`-219 B`), `1,036 -> 977 AST nodes` (`-59`) with `0` regressions.
