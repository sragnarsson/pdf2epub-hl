"""Append-only HL ledger, contrastive diffing, compact formatting, and guardrails."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hl.protocol import SampleOutcome, TrialRecord

SUMMARY_COLUMNS = [
    "trial_id",
    "timestamp_utc",
    "kind",
    "structure_tag",
    "dev_score",
    "dev_train_score",
    "dev_val_score",
    "overfit_gap",
    "pass_rate",
    "golden_passed",
    "golden_total",
    "p95_latency_ms",
    "policy_bytes",
    "policy_loc",
    "policy_ast_nodes",
    "is_new_best",
    "status",
    "hypothesis",
]


@dataclass(frozen=True)
class DiffSummary:
    """Sample-level comparison between two HL trials."""

    trial_a: str
    trial_b: str
    fixed: list[tuple[SampleOutcome, SampleOutcome]]
    regressed: list[tuple[SampleOutcome, SampleOutcome]]
    persistent_failures: list[tuple[SampleOutcome, SampleOutcome]]
    stable_passes: int
    failure_tag_counts_b: dict[str, int]


@dataclass(frozen=True)
class GuardrailStatus:
    """Status of Weng's 2-round anti-tuning rule within the active structure."""

    should_pause: bool
    consecutive_tunes: int
    active_structure: str | None
    message: str


IGNORED_DIST_KEYS = frozenset({"seed", "id", "sample_id"})


def compact_value(
    val: Any,
    *,
    max_str: int = 80,
    max_list: int = 4,
    max_dict: int = 6,
    depth: int = 0,
) -> Any:
    """Summarize large nested traces (e.g., 140-pt trajectories) to keep CLI output token-safe."""
    if depth >= 3:
        text = repr(val)
        return text if len(text) <= max_str else text[: max_str - 3] + "..."
    if isinstance(val, str):
        return val if len(val) <= max_str else val[: max_str - 3] + "..."
    if isinstance(val, list):
        if len(val) <= max_list:
            return [
                compact_value(x, max_str=max_str, max_list=max_list, max_dict=max_dict, depth=depth + 1)
                for x in val
            ]
        head = compact_value(val[0], max_str=24, max_list=3, max_dict=max_dict, depth=depth + 1)
        tail = compact_value(val[-1], max_str=24, max_list=3, max_dict=max_dict, depth=depth + 1)
        return f"<list len={len(val)} {head!r}..{tail!r}>"
    if isinstance(val, dict):
        items = list(val.items())
        out = {
            str(k): compact_value(
                v, max_str=max_str, max_list=max_list, max_dict=max_dict, depth=depth + 1
            )
            for k, v in items[:max_dict]
        }
        if len(items) > max_dict:
            out["..."] = f"+{len(items) - max_dict}"
        return out
    return val


def downsample_sequence(
    seq: list[Any],
    waypoints: int = 12,
    *,
    trim_constant_tail: bool = True,
) -> list[dict[str, Any]]:
    """Return evenly spaced waypoints including active endpoints, trimming padded tails."""
    n = len(seq)
    if n == 0:
        return []
    effective_end = n - 1
    trimmed = 0
    if trim_constant_tail and n >= 3:
        while effective_end > 0 and seq[effective_end - 1] == seq[-1]:
            effective_end -= 1
        trimmed = (n - 1) - effective_end
        if trimmed < 2:
            effective_end = n - 1
            trimmed = 0

    active_len = effective_end + 1
    if waypoints <= 1 or active_len == 1:
        result: list[dict[str, Any]] = [{"step": 0, "value": seq[0]}]
    elif active_len <= waypoints:
        result = [{"step": i, "value": seq[i]} for i in range(active_len)]
    else:
        indices = sorted({round(i * (active_len - 1) / (waypoints - 1)) for i in range(waypoints)})
        result = [{"step": idx, "value": seq[idx]} for idx in indices]

    if trimmed >= 2:
        result[-1]["repeated_until_step"] = n - 1
    return result


def check_overfit_warning(record: TrialRecord, max_gap: float = 0.12) -> str | None:
    """Warn when internal dev-train vs dev-val relative generalization gap exceeds threshold."""
    if record.dev_train_score is None or record.dev_val_score is None or record.overfit_gap is None:
        return None
    if record.dev_train_score <= 0 and record.dev_val_score <= 0:
        return None
    if record.dev_val_score < 0 and record.pass_rate < 0.5:
        return None
    scale = max(1.0, abs(record.dev_train_score), abs(record.dev_val_score))
    rel_gap = record.overfit_gap / scale
    if rel_gap > max_gap:
        if record.split_regime == "stress":
            return (
                f"STRESS-SPLIT GAP: dev_train={record.dev_train_score:.4f} vs "
                f"dev_val={record.dev_val_score:.4f} (gap=+{record.overfit_gap:.4f}, "
                f"{rel_gap:.1%} relative > {max_gap:.0%}). "
                "Policy underperforms on harder val regime; inspect `uv run hl failures --split val`."
            )
        return (
            f"OVERFIT WARNING: dev_train={record.dev_train_score:.4f} vs "
            f"dev_val={record.dev_val_score:.4f} (gap=+{record.overfit_gap:.4f}, "
            f"{rel_gap:.1%} relative > {max_gap:.0%}). "
            "Check for train-split memorization or brittle thresholds before freezing."
        )
    return None


def trials_path(ledger_dir: Path) -> Path:
    return ledger_dir / "trials.jsonl"


def summary_csv_path(ledger_dir: Path) -> Path:
    return ledger_dir / "summary.csv"


def trace_path(ledger_dir: Path, trial_id: str) -> Path:
    return ledger_dir / "traces" / f"{trial_id}.jsonl"


def policy_snapshot_path(ledger_dir: Path, trial_id: str) -> Path:
    return ledger_dir / "policies" / f"{trial_id}.py"


def load_trials(ledger_dir: Path) -> list[TrialRecord]:
    path = trials_path(ledger_dir)
    if not path.exists():
        return []
    records: list[TrialRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(TrialRecord.from_dict(json.loads(line)))
    return records


def next_trial_id(existing: list[TrialRecord]) -> str:
    return f"T{len(existing) + 1:04d}"


def best_valid_trial(trials: list[TrialRecord]) -> TrialRecord | None:
    valid = [t for t in trials if t.status != "rejected_golden"]
    if not valid:
        return None
    return max(valid, key=lambda t: (round(t.dev_score, 9), -t.policy.ast_nodes, -t.policy.bytes))


def append_trial(
    ledger_dir: Path,
    record: TrialRecord,
    outcomes: list[SampleOutcome],
    *,
    policy_bytes: bytes | None = None,
) -> None:
    ledger_dir.mkdir(parents=True, exist_ok=True)
    t_path = trials_path(ledger_dir)
    with t_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")

    traces_dir = ledger_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    with trace_path(ledger_dir, record.trial_id).open("w", encoding="utf-8") as fh:
        for outcome in outcomes:
            fh.write(json.dumps(outcome.to_dict(), sort_keys=False) + "\n")

    if policy_bytes is not None:
        snap_path = policy_snapshot_path(ledger_dir, record.trial_id)
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        snap_path.write_bytes(policy_bytes)

    _rewrite_summary_csv(ledger_dir, load_trials(ledger_dir))


def _rewrite_summary_csv(ledger_dir: Path, trials: list[TrialRecord]) -> None:
    c_path = summary_csv_path(ledger_dir)
    with c_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for t in trials:
            writer.writerow(
                {
                    "trial_id": t.trial_id,
                    "timestamp_utc": t.timestamp_utc,
                    "kind": t.kind,
                    "structure_tag": t.structure_tag,
                    "dev_score": f"{t.dev_score:.6f}",
                    "dev_train_score": "" if t.dev_train_score is None else f"{t.dev_train_score:.6f}",
                    "dev_val_score": "" if t.dev_val_score is None else f"{t.dev_val_score:.6f}",
                    "overfit_gap": "" if t.overfit_gap is None else f"{t.overfit_gap:.6f}",
                    "pass_rate": f"{t.pass_rate:.6f}",
                    "golden_passed": t.golden_passed,
                    "golden_total": t.golden_total,
                    "p95_latency_ms": f"{t.p95_latency_ms:.4f}",
                    "policy_bytes": t.policy.bytes,
                    "policy_loc": t.policy.loc,
                    "policy_ast_nodes": t.policy.ast_nodes,
                    "is_new_best": t.is_new_best,
                    "status": t.status,
                    "hypothesis": t.hypothesis,
                }
            )


def load_trace(ledger_dir: Path, trial_id: str) -> list[SampleOutcome]:
    path = trace_path(ledger_dir, trial_id)
    if not path.exists():
        raise FileNotFoundError(f"Trace file not found for {trial_id}: {path}")
    outcomes: list[SampleOutcome] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        outcomes.append(SampleOutcome.from_dict(json.loads(line)))
    return outcomes


def diff_trials(
    ledger_dir: Path,
    trial_a: str,
    trial_b: str,
) -> DiffSummary:
    outcomes_a = {o.sample_id: o for o in load_trace(ledger_dir, trial_a)}
    outcomes_b = {o.sample_id: o for o in load_trace(ledger_dir, trial_b)}
    common_ids = sorted(set(outcomes_a) & set(outcomes_b))

    fixed: list[tuple[SampleOutcome, SampleOutcome]] = []
    regressed: list[tuple[SampleOutcome, SampleOutcome]] = []
    persistent: list[tuple[SampleOutcome, SampleOutcome]] = []
    stable_passes = 0
    tag_counts: Counter[str] = Counter()

    for sid in common_ids:
        a = outcomes_a[sid]
        b = outcomes_b[sid]
        if not b.passed:
            tag_counts[b.failure_tag or "unclassified"] += 1
        if not a.passed and b.passed:
            fixed.append((a, b))
        elif a.passed and not b.passed:
            regressed.append((a, b))
        elif not a.passed and not b.passed:
            persistent.append((a, b))
        else:
            stable_passes += 1

    return DiffSummary(
        trial_a=trial_a,
        trial_b=trial_b,
        fixed=fixed,
        regressed=regressed,
        persistent_failures=persistent,
        stable_passes=stable_passes,
        failure_tag_counts_b=dict(tag_counts.most_common()),
    )


def check_anti_tuning_guardrail(
    trials: list[TrialRecord],
    max_consecutive_tunes: int = 2,
) -> GuardrailStatus:
    """Enforce the 2-round tuning pause from Weng's explore-policy protocol."""
    if not trials:
        return GuardrailStatus(
            should_pause=False,
            consecutive_tunes=0,
            active_structure=None,
            message="No trials recorded yet. Start with `--kind explore`.",
        )

    active_structure = trials[-1].structure_tag
    consecutive = 0
    for record in reversed(trials):
        if record.structure_tag != active_structure:
            break
        if record.kind == "tune":
            consecutive += 1
        elif record.kind == "compress":
            continue
        else:
            break

    if consecutive >= max_consecutive_tunes:
        return GuardrailStatus(
            should_pause=True,
            consecutive_tunes=consecutive,
            active_structure=active_structure,
            message=(
                f"PAUSE: {consecutive} consecutive tuning rounds inside structure "
                f"'{active_structure}'. List the shared assumption in PLAN.md and run "
                "a falsifying probe or structural `--kind pivot` before tuning further."
            ),
        )

    return GuardrailStatus(
        should_pause=False,
        consecutive_tunes=consecutive,
        active_structure=active_structure,
        message=(
            f"OK ({consecutive}/{max_consecutive_tunes} consecutive tuning rounds in "
            f"structure '{active_structure}')."
        ),
    )


def _is_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def find_contrastive_pairs(
    outcomes: list[SampleOutcome],
    limit: int = 5,
    *,
    split: str | None = None,
    tag: str | None = None,
) -> list[dict[str, Any]]:
    """Pair failing samples with their closest passing neighbor using mixed numeric + categorical RMS distance."""
    failures = [
        o
        for o in outcomes
        if not o.passed
        and (split is None or o.split == split)
        and (tag is None or o.failure_tag == tag)
    ]
    passes = [o for o in outcomes if o.passed]
    pairs: list[dict[str, Any]] = []

    # Compute min/max spans for numeric (non-bool) features across all outcomes so scales stay comparable.
    spans: dict[str, float] = {}
    all_keys: set[str] = set()
    for o in outcomes:
        all_keys.update(o.obs_summary.keys())
    for key in all_keys - IGNORED_DIST_KEYS:
        nums = [float(o.obs_summary[key]) for o in outcomes if key in o.obs_summary and _is_num(o.obs_summary[key])]
        if nums:
            spans[key] = max(max(nums) - min(nums), 1e-9)

    for fail in failures[:limit]:
        f_obs = fail.obs_summary
        f_keys = {k for k in f_obs if k not in IGNORED_DIST_KEYS}
        nearest: SampleOutcome | None = None
        best_dist = float("inf")
        if f_keys and passes:
            for cand in passes:
                c_obs = cand.obs_summary
                shared = f_keys & (set(c_obs.keys()) - IGNORED_DIST_KEYS)
                if not shared:
                    continue
                sq_sum = 0.0
                for key in shared:
                    fv, cv = f_obs[key], c_obs[key]
                    if _is_num(fv) and _is_num(cv) and key in spans:
                        d_k = abs(float(fv) - float(cv)) / spans[key]
                    else:
                        d_k = 0.0 if fv == cv else 1.0
                    sq_sum += d_k * d_k
                dist = (sq_sum / len(shared)) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    nearest = cand
        pairs.append(
            {
                "failure": fail,
                "nearest_pass": nearest,
                "distance": round(best_dist, 4) if nearest is not None else None,
            }
        )
    return pairs
