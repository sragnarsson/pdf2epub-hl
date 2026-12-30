"""Pure-code PDF -> Apple Books EPUB 3 layout policy (zero NN, zero LLM tokens)."""

from __future__ import annotations

from typing import Any


def decide(obs: dict[str, Any], state: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]]:
    """Classify one normalized PDF block observation into one of 9 EPUB 3 rendering actions."""
    g = obs.get
    y, y1 = float(g("y_norm", 0.5)), float(g("y1_norm", 0.52))
    sz = float(g("font_size_ratio", 1.0))
    bold, italic, mono = float(g("bold_ratio", 0.0)), float(g("italic_ratio", 0.0)), float(g("mono_ratio", 0.0))
    indent, width = float(g("indent_rel", 0.0)), float(g("width_norm", 0.5))
    vecs, vec_area = int(g("nearby_vector_count", 0)), float(g("nearby_vector_area_ratio", 0.0))
    words, chars = int(g("word_count", 0)), int(g("char_count", 0))
    gap_above, gap_below = float(g("line_gap_above_ratio", 0.4)), float(g("line_gap_below_ratio", 0.4))

    in_fill, in_stroke = bool(g("in_filled_rect")), bool(g("in_stroked_box"))
    fn_rule, endnote_pg = bool(g("has_footnote_rule_above")), bool(g("is_in_back_matter_notes"))
    short_prose, env_kw = bool(g("is_short_left_prose")), bool(g("starts_with_env_kw"))
    sec_num, icon, page_num = bool(g("has_section_num_prefix")), bool(g("has_icon_nearby")), bool(g("is_page_num_only"))
    same_ind = bool(g("prev_same_indent")) or bool(g("next_same_indent"))

    # 1. Running headers, footers, and page folios (never swallow code or large titles)
    if mono < 0.60 and sz < 1.22:
        if g("matches_repeat_header_y") or (page_num and y < 0.13):
            return "running_chrome", {"rule": "running_header", "y": y}
        if not fn_rule and not endnote_pg and sz < 1.20 and (
            g("matches_repeat_footer_y") or (page_num and y1 > 0.87)
        ):
            return "running_chrome", {"rule": "running_footer", "y1": y1}

    # 2. Footnotes and back-matter endnotes (preserve bold section headings inside Notes)
    if (
        (fn_rule and sz <= 0.96)
        or (
            endnote_pg
            and sz < 1.15
            and not (bold >= 0.85 and gap_above >= 1.2 and words <= 10)
            and (g("starts_with_fn_num") or sz <= 0.95)
        )
        or (y >= 0.72 and sz <= 0.88 and g("starts_with_fn_num") and not in_fill)
    ):
        return "footnote", {"rule": "footnote_or_endnote", "y": y, "sz": sz}

    # 3. Monospace code blocks (precedes callout so shaded code stays `code`)
    if mono >= 0.60 or (mono >= 0.35 and g("has_code_syntax_tokens")):
        return "code", {"rule": "monospace_code", "mono": mono}

    # 4. Figure / Table captions
    if g("starts_with_caption_kw") and sz <= 1.14:
        return "caption", {"rule": "caption_prefix"}

    # 5. 2D Visual Snapshots (rasters, tall math, fractions, wide tables, filled/stroked diagram nodes)
    if (
        g("is_visual_only")
        or g("overlaps_raster")
        or g("has_tall_math_ext")
        or g("has_stacked_fraction_bar")
        or (int(g("estimated_cols", 1)) >= 4 and not in_fill)
        or (
            (in_fill or in_stroke)
            and vecs >= 3
            and not env_kw
            and not icon
            and (width < 0.42 or indent > 0.15 or words <= 3 or g("is_two_col_page"))
        )
        or (
            (vecs >= 6 or (vecs >= 3 and (vec_area >= 0.03 or (width < 0.15 and words <= 2))))
            and not short_prose
            and not in_fill
            and not env_kw
        )
    ):
        return "snapshot", {"rule": "visual_snapshot", "vecs": vecs}

    # 6. Large or standalone bold headings (precedes stroked-box & env-kw callouts)
    if (sz >= 1.15 and words <= 22 and chars <= 150) or (
        bold >= 0.85 and words <= 14 and not in_fill and not icon and (sec_num or gap_above >= 1.25 or sz >= 1.03)
    ):
        return "heading", {"rule": "primary_heading", "sz": sz, "bold": bold}

    # 7. Callout / Theorem / Definition / Sidebar / Multi-line inset admonitions
    if (
        in_fill
        or icon
        or g("has_def_eq_marker")
        or (in_stroke and (env_kw or sz <= 0.95 or bold >= 0.50 or indent >= 0.02 or width <= 0.68))
        or (env_kw and (g("lead_is_bold") or italic >= 0.35))
        or (indent >= 0.095 and 0.82 <= sz <= 0.96 and width <= 0.64 and same_ind)
        or (italic >= 0.72 and 0.90 <= sz <= 1.08 and not short_prose and chars >= 4)
    ):
        return "callout", {"rule": "callout_or_env"}

    # 8. Secondary bold headings
    if bold >= 0.70 and words <= 16 and not env_kw and (sec_num or gap_above >= 1.0):
        return "heading", {"rule": "secondary_bold_heading", "bold": bold}

    # 9. Bulleted, numbered, and sustained hanging-indent list items (never 1-line para indents)
    if (
        g("starts_with_bullet")
        or g("starts_with_enum")
        or (
            0.025 <= indent <= 0.095
            and 0.90 <= sz <= 1.08
            and italic < 0.55
            and not env_kw
            and (same_ind or (gap_above <= 0.65 and gap_below >= 0.75))
        )
    ):
        return "list_item", {"rule": "list_item"}

    # 10. Default reflowable prose (protects short left-margin lines adjacent to diagrams)
    return "body", {"rule": "default_body", "short_prose": short_prose}
