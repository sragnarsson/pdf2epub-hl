# Meta-Rules (Task-Independent Experiment Selection Heuristics)

> At the end of every HL milestone, distill one reusable experiment-selection rule (trigger, minimal check, boundary) that does not depend on this specific task's solution. Treat each entry as a hypothesis to test on the next project.

## Seed Meta-Rules (From `explore-policy`)
1. **Trigger:** Two consecutive tuning rounds only re-order existing candidates without closing the gap.
   - **Check:** Measure how many failing samples don't even contain the right answer in the candidate set.
   - **Boundary:** Fix feature extraction or candidate generation before touching ranking weights again.
2. **Trigger:** Combining two individually helpful mechanisms (`A` and `B`) destabilizes or shrinks total gain.
   - **Check:** Run a 2×2 ablation (`none`, `A`, `B`, `A+B`) at exact deployment precision on identical inputs.
   - **Boundary:** Keep only mechanisms that retain unique fixes in the full deployment setup.

## Distilled Meta-Rules (`pdf2epub-hl` Milestone 1–2)
3. **Trigger:** `hl failures` shows failed and passing samples with near-zero feature distance (`dist < 0.01`) on `train`, or expected binary geometric signals read `0.00` across an entire class.
   - **Check:** Audit both upstream geometry extraction (e.g., library quirks like `rect.is_empty == True` on 0-height vector lines, or missing paragraph-head propagation across wrapped lines) and ground-truth label alignment noise (e.g., short substring collisions or running headers repeating chapter titles) BEFORE writing policy branches.
   - **Boundary:** Only iterate `policy/current.py` once `train` class-conditional feature distributions actually carry the physical signal.
4. **Trigger:** An unseen document passes structural XML/link audits cleanly, yet its predicted action histogram collapses (e.g., `heading` outnumbering `body` 30:1, or `text_chars ≈ 0`).
   - **Check:** Inspect document-level normalization assumptions (`body_size` candidate bounds on scaled canvases, `full_raster_page_ratio` on scanned/ABBYY OCR PDFs) before modifying per-block thresholds.
   - **Boundary:** Fix document normalization (`extract_doc_profile`) rather than adding per-publisher policy exceptions.
