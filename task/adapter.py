"""Domain adapter for `pdf2epub-hl` (PDF -> Apple Books EPUB 3 layout policy).

Loads anonymized numeric/boolean block observations aligned from 4 verified books:
  - `split="train"`: 3 producers (`oreilly_ah`, `latex_cm_euler`, `mit_acrobat`)
  - `split="val"`: 1 unseen producer (`latex_newpx_tikz`) for cross-publisher overfit detection
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hl.protocol import Sample

SPLIT_REGIME = "unseen_producer"
DEV_DATASET_PATH = Path(__file__).resolve().parent / "dev_dataset.json"

VALID_ACTIONS = frozenset(
    {
        "running_chrome",
        "heading",
        "body",
        "code",
        "callout",
        "footnote",
        "list_item",
        "caption",
        "snapshot",
    }
)


def _load_json_samples(path: Path) -> list[Sample]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Sample(
            sample_id=item["sample_id"],
            obs=item["obs"],
            target=item["target"],
            metadata=item.get("metadata", {}),
        )
        for item in raw
    ]


def load_dev_samples() -> list[Sample]:
    """Return deterministic, copyright-free dev split (`train` + unseen-producer `val`)."""
    return _load_json_samples(DEV_DATASET_PATH)


def load_golden_samples(golden_path: Path) -> list[Sample]:
    """Load non-negotiable anonymized regression cases from `task/golden.json`."""
    return _load_json_samples(golden_path)


def score_sample(sample: Sample, prediction: Any) -> tuple[bool, float, str | None]:
    """Exact semantic layout action match with diagnostic failure tag."""
    if prediction == sample.target:
        return True, 1.0, None
    pred_s = str(prediction) if prediction in VALID_ACTIONS else f"invalid({prediction})"
    return False, 0.0, f"pred:{pred_s}__target:{sample.target}"


def summarize_obs(obs: dict[str, Any]) -> dict[str, Any]:
    """Compact high-signal feature view used by `hl failures` contrastive pairing."""
    return {
        "y_norm": obs.get("y_norm", 0.0),
        "sz_ratio": obs.get("font_size_ratio", 1.0),
        "bold": obs.get("bold_ratio", 0.0),
        "mono": obs.get("mono_ratio", 0.0),
        "fill": obs.get("in_filled_rect", 0),
        "stroke": obs.get("in_stroked_box", 0),
        "vecs": obs.get("nearby_vector_count", 0),
        "vec_area": obs.get("nearby_vector_area_ratio", 0.0),
        "raster": obs.get("overlaps_raster", 0),
        "tall_math": obs.get("has_tall_math_ext", 0),
        "fn_rule": obs.get("has_footnote_rule_above", 0),
        "endnote": obs.get("is_in_back_matter_notes", 0),
        "cap_kw": obs.get("starts_with_caption_kw", 0),
        "env_kw": obs.get("starts_with_env_kw", 0),
        "bullet": obs.get("starts_with_bullet", 0),
        "enum": obs.get("starts_with_enum", 0),
        "left_prose": obs.get("is_short_left_prose", 0),
        "cols": obs.get("estimated_cols", 1),
    }
