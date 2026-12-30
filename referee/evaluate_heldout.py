"""Blind held-out referee script for `pdf2epub-hl`.

Agents must NOT read or run this during HL search. Run only on SHA-256 frozen artifacts:
    uv run python referee/evaluate_heldout.py freeze/<name>
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

from hl.harness import evaluate_samples, load_module_from_path, verify_frozen_manifest
from hl.protocol import Sample
from task.adapter import score_sample, summarize_obs


class _HeldoutAdapter:
    score_sample = staticmethod(score_sample)
    summarize_obs = staticmethod(summarize_obs)


def _base_obs() -> dict[str, Any]:
    return {
        "y_norm": 0.45,
        "y1_norm": 0.47,
        "x0_norm": 0.14,
        "x1_norm": 0.85,
        "width_norm": 0.71,
        "height_norm": 0.02,
        "indent_rel": 0.0,
        "x_center_offset": 0.01,
        "font_size_ratio": 1.0,
        "bold_ratio": 0.0,
        "italic_ratio": 0.0,
        "mono_ratio": 0.0,
        "math_sym_ratio": 0.0,
        "nonblack_ratio": 0.0,
        "has_tall_math_ext": 0,
        "has_pua_or_symbol": 0,
        "in_filled_rect": 0,
        "filled_rect_chroma": 0.0,
        "filled_rect_gray": 0,
        "filled_rect_h_norm": 0.0,
        "filled_rect_w_norm": 0.0,
        "in_stroked_box": 0,
        "nearby_vector_count": 0,
        "nearby_vector_area_ratio": 0.0,
        "overlaps_raster": 0,
        "has_icon_nearby": 0,
        "has_footnote_rule_above": 0,
        "has_stacked_fraction_bar": 0,
        "matches_repeat_header_y": 0,
        "matches_repeat_footer_y": 0,
        "char_count": 64,
        "word_count": 11,
        "alnum_ratio": 0.84,
        "digit_ratio": 0.01,
        "punct_ratio": 0.04,
        "is_page_num_only": 0,
        "starts_with_bullet": 0,
        "starts_with_enum": 0,
        "starts_with_fn_num": 0,
        "starts_with_caption_kw": 0,
        "starts_with_env_kw": 0,
        "lead_is_bold": 0,
        "has_def_eq_marker": 0,
        "has_section_num_prefix": 0,
        "is_all_caps": 0,
        "is_short_left_prose": 1,
        "is_in_back_matter_notes": 0,
        "is_two_col_page": 0,
        "estimated_cols": 1,
        "has_code_syntax_tokens": 0,
        "line_gap_above_ratio": 0.35,
        "line_gap_below_ratio": 0.35,
        "ends_with_hyphen_u2010": 0,
        "ends_with_ascii_hyphen": 0,
        "is_visual_only": 0,
    }


HELDOUT_MANNING_PATH = Path(__file__).resolve().parent / "heldout_manning.json"


def load_heldout_samples() -> list[Sample]:
    """Load real unseen-publisher Manning samples (if present) + unseen-publisher stress split."""
    samples: list[Sample] = []
    if HELDOUT_MANNING_PATH.exists():
        raw = json.loads(HELDOUT_MANNING_PATH.read_text(encoding="utf-8"))
        for item in raw:
            samples.append(
                Sample(
                    sample_id=item["sample_id"],
                    obs=item["obs"],
                    target=item["target"],
                    metadata=item.get("metadata", {"publisher": "manning_unseen"}),
                )
            )
    rng = random.Random(90210)

    def add(prefix: str, target: str, overrides: dict[str, Any]) -> None:
        obs = _base_obs()
        obs.update(overrides)
        samples.append(
            Sample(
                sample_id=f"ho-{prefix}-{len(samples):03d}",
                obs=obs,
                target=target,
                metadata={"publisher": "synthetic_unseen"},
            )
        )

    for _ in range(10):
        add(
            "hdr",
            "running_chrome",
            {
                "y_norm": round(rng.uniform(0.035, 0.075), 4),
                "y1_norm": round(rng.uniform(0.055, 0.095), 4),
                "matches_repeat_header_y": 1,
                "font_size_ratio": round(rng.uniform(0.78, 0.92), 3),
                "char_count": rng.randint(12, 48),
                "word_count": rng.randint(2, 7),
                "is_short_left_prose": 0,
            },
        )
        add(
            "ftr",
            "running_chrome",
            {
                "y_norm": round(rng.uniform(0.915, 0.955), 4),
                "y1_norm": round(rng.uniform(0.935, 0.970), 4),
                "matches_repeat_footer_y": 1,
                "is_page_num_only": 1,
                "char_count": rng.randint(1, 4),
                "word_count": 1,
                "digit_ratio": 1.0,
                "width_norm": 0.03,
                "is_short_left_prose": 0,
            },
        )
        add(
            "hdg",
            "heading",
            {
                "font_size_ratio": round(rng.uniform(1.18, 1.75), 3),
                "bold_ratio": 1.0,
                "has_section_num_prefix": rng.choice([0, 1]),
                "word_count": rng.randint(2, 8),
                "char_count": rng.randint(12, 52),
                "width_norm": round(rng.uniform(0.20, 0.62), 3),
                "line_gap_above_ratio": round(rng.uniform(1.3, 3.2), 3),
                "is_short_left_prose": 0,
            },
        )
        add(
            "code",
            "code",
            {
                "mono_ratio": round(rng.uniform(0.82, 1.0), 3),
                "font_size_ratio": round(rng.uniform(0.80, 0.96), 3),
                "has_code_syntax_tokens": rng.choice([0, 1]),
                "indent_rel": round(rng.uniform(0.0, 0.14), 4),
                "is_short_left_prose": 0,
            },
        )
        add(
            "box",
            "callout",
            {
                "in_filled_rect": 1,
                "filled_rect_chroma": round(rng.uniform(0.05, 0.22), 4),
                "filled_rect_w_norm": round(rng.uniform(0.65, 0.85), 3),
                "filled_rect_h_norm": round(rng.uniform(0.08, 0.28), 3),
                "starts_with_env_kw": rng.choice([0, 1]),
                "lead_is_bold": rng.choice([0, 1]),
                "is_short_left_prose": 0,
            },
        )
        add(
            "fn",
            "footnote",
            {
                "y_norm": round(rng.uniform(0.81, 0.885), 4),
                "y1_norm": round(rng.uniform(0.825, 0.898), 4),
                "has_footnote_rule_above": 1,
                "font_size_ratio": round(rng.uniform(0.75, 0.88), 3),
                "starts_with_fn_num": rng.choice([0, 1]),
                "is_short_left_prose": 0,
            },
        )
        add(
            "cap",
            "caption",
            {
                "starts_with_caption_kw": 1,
                "font_size_ratio": round(rng.uniform(0.82, 0.96), 3),
                "word_count": rng.randint(5, 18),
                "char_count": rng.randint(30, 110),
                "is_short_left_prose": 0,
            },
        )
        add(
            "lst",
            "list_item",
            {
                "starts_with_bullet": 1,
                "indent_rel": round(rng.uniform(0.02, 0.08), 4),
                "font_size_ratio": round(rng.uniform(0.95, 1.04), 3),
                "is_short_left_prose": 0,
            },
        )
        add(
            "snap",
            "snapshot",
            {
                "nearby_vector_count": rng.randint(10, 45),
                "nearby_vector_area_ratio": round(rng.uniform(0.05, 0.28), 4),
                "math_sym_ratio": round(rng.uniform(0.15, 0.65), 3),
                "char_count": rng.randint(2, 18),
                "word_count": rng.randint(1, 3),
                "is_short_left_prose": 0,
            },
        )
        add(
            "body",
            "body",
            {
                "y_norm": round(rng.uniform(0.16, 0.78), 4),
                "font_size_ratio": round(rng.uniform(0.96, 1.04), 3),
                "nearby_vector_count": rng.choice([0, 0, 2, 4]),
                "nearby_vector_area_ratio": round(rng.uniform(0.0, 0.02), 4),
                "is_short_left_prose": 1,
                "word_count": rng.randint(5, 16),
                "char_count": rng.randint(28, 92),
            },
        )
    return samples


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Blind held-out referee for frozen HL policies")
    parser.add_argument("freeze_dir", type=Path, help="Path to frozen artifact dir (e.g. freeze/v1)")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output")
    args = parser.parse_args(argv)

    manifest = verify_frozen_manifest(args.freeze_dir)
    policy_path = args.freeze_dir / "policy.py"
    policy_mod = load_module_from_path("hl_frozen_policy", policy_path)

    samples = load_heldout_samples()
    outcomes = evaluate_samples(policy_mod, _HeldoutAdapter, samples)
    mean_score = sum(o.score for o in outcomes) / max(1, len(outcomes))
    pass_count = sum(o.passed for o in outcomes)
    pass_rate = pass_count / max(1, len(outcomes))
    p_bytes = manifest["policy_metrics"]["bytes"]

    manning_outcomes = [o for o in outcomes if o.sample_id.startswith("manning-")]
    manning_score = (
        sum(o.score for o in manning_outcomes) / len(manning_outcomes) if manning_outcomes else None
    )

    print(f"Referee verified SHA-256 for '{manifest['name']}' ({p_bytes} B)")
    if manning_score is not None:
        m_pass = sum(o.passed for o in manning_outcomes)
        print(f"  Real Manning unseen book: {manning_score:.4f} ({m_pass}/{len(manning_outcomes)})")
    print(f"  Combined held-out score:  {mean_score:.4f} ({pass_count}/{len(outcomes)}, {pass_rate:.1%})")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "name": manifest["name"],
            "policy_bytes": p_bytes,
            "manning_real_score": round(manning_score, 6) if manning_score is not None else None,
            "heldout_score": round(mean_score, 6),
            "heldout_pass_rate": round(pass_rate, 6),
            "passed": pass_count,
            "total": len(outcomes),
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
