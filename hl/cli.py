"""Command-line interface for Heuristic Learning (HL) projects."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from hl.harness import (
    freeze_policy,
    restore_policy,
    run_ablation,
    run_dev_eval,
    verify_frozen_manifest,
)
from hl.ledger import (
    best_valid_trial,
    check_anti_tuning_guardrail,
    check_overfit_warning,
    compact_value,
    diff_trials,
    downsample_sequence,
    find_contrastive_pairs,
    load_trace,
    load_trials,
    policy_snapshot_path,
)


def _repo_root() -> Path:
    return Path.cwd()


def cmd_eval(args: argparse.Namespace) -> int:
    root = _repo_root()
    report = run_dev_eval(
        root,
        kind=args.kind,
        hypothesis=args.hypothesis,
        structure_tag=args.structure,
        policy_path=Path(args.policy) if args.policy else None,
        dry_run=args.dry_run,
    )
    r = report.record
    badge = "NEW BEST" if r.is_new_best else r.status.upper()
    print(f"[{r.trial_id}] {badge} | kind={r.kind} | structure={r.structure_tag}")
    print(
        f"  dev_score={r.dev_score:.4f} | pass_rate={r.pass_rate:.1%} ({r.n_samples} samples) "
        f"| golden={r.golden_passed}/{r.golden_total}"
    )
    if r.dev_train_score is not None and r.dev_val_score is not None and r.overfit_gap is not None:
        print(
            f"  inner split: train={r.dev_train_score:.4f} | val={r.dev_val_score:.4f} "
            f"| gap={r.overfit_gap:+.4f}"
        )
    print(
        f"  policy: {r.policy.bytes} B, {r.policy.loc} LOC, {r.policy.ast_nodes} AST nodes "
        f"| p95={r.p95_latency_ms:.3f} ms"
    )
    if report.golden_failures:
        print("  GOLDEN REGRESSIONS:")
        for fail in report.golden_failures:
            pred = compact_value(fail.prediction, max_dict=12)
            print(f"    - {fail.sample_id}: pred={pred!r} target={fail.target!r}")

    overfit_msg = check_overfit_warning(r)
    if overfit_msg:
        print(f"  WARNING: {overfit_msg}")

    if not args.dry_run:
        guard = check_anti_tuning_guardrail(load_trials(root / "ledger"))
        if guard.should_pause:
            print(f"  WARNING: {guard.message}")
    return 1 if (report.golden_failures and not args.allow_golden_fail) else 0


def cmd_status(_args: argparse.Namespace) -> int:
    root = _repo_root()
    ledger_dir = root / "ledger"
    trials = load_trials(ledger_dir)
    if not trials:
        print("No trials recorded yet. Run `uv run hl eval --kind explore --hypothesis ...`.")
        return 0

    best = best_valid_trial(trials)
    guard = check_anti_tuning_guardrail(trials)
    print(f"Trials recorded: {len(trials)}")
    if best:
        print(
            f"Current best:    {best.trial_id} | score={best.dev_score:.4f} "
            f"| pass={best.pass_rate:.1%} | {best.policy.bytes} B ({best.policy.loc}L/{best.policy.ast_nodes}A) "
            f"| structure={best.structure_tag}"
        )
    top_raw = max(trials, key=lambda t: round(t.dev_score, 9))
    if top_raw.status == "rejected_golden" and (
        best is None or round(top_raw.dev_score, 9) > round(best.dev_score, 9)
    ):
        print(
            f"Note:            highest raw dev_score is {top_raw.trial_id} "
            f"({top_raw.dev_score:.4f}, rejected_golden)"
        )
    print(f"Guardrail:       {guard.message}")
    print("\nRecent trials:")
    for t in trials[-8:]:
        mark = "*" if best and t.trial_id == best.trial_id else " "
        gap_str = f" gap={t.overfit_gap:+.3f}" if t.overfit_gap is not None else ""
        print(
            f"  {mark} {t.trial_id} [{t.kind:8s}|{t.structure_tag}] "
            f"score={t.dev_score:.4f} pass={t.pass_rate:.1%}{gap_str} "
            f"golden={t.golden_passed}/{t.golden_total} "
            f"{t.policy.bytes}B/{t.policy.loc}L/{t.policy.ast_nodes}A — {t.hypothesis}"
        )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    root = _repo_root()
    ledger_dir = root / "ledger"
    trials = {t.trial_id: t for t in load_trials(ledger_dir)}
    summary = diff_trials(ledger_dir, args.trial_a, args.trial_b)

    if args.trial_a in trials and args.trial_b in trials:
        ta, tb = trials[args.trial_a], trials[args.trial_b]
        print(
            f"Diff {ta.trial_id} -> {tb.trial_id}: "
            f"score {ta.dev_score:.4f} -> {tb.dev_score:.4f} ({tb.dev_score - ta.dev_score:+.4f}) | "
            f"golden {ta.golden_passed}/{ta.golden_total} -> {tb.golden_passed}/{tb.golden_total} | "
            f"bytes {ta.policy.bytes} -> {tb.policy.bytes} ({tb.policy.bytes - ta.policy.bytes:+d} B) | "
            f"loc {ta.policy.loc} -> {tb.policy.loc} ({tb.policy.loc - ta.policy.loc:+d}) | "
            f"ast {ta.policy.ast_nodes} -> {tb.policy.ast_nodes} ({tb.policy.ast_nodes - ta.policy.ast_nodes:+d})"
        )
    print(
        f"  Fixed: {len(summary.fixed)} | Regressed: {len(summary.regressed)} "
        f"| Persistent failures: {len(summary.persistent_failures)} | Stable passes: {summary.stable_passes}"
    )

    if summary.fixed:
        header = (
            f"\nFixed (wrong -> right, showing {args.limit} of {len(summary.fixed)}; use --limit N):"
            if len(summary.fixed) > args.limit
            else "\nFixed (wrong -> right):"
        )
        print(header)
        for a, b in summary.fixed[: args.limit]:
            print(
                f"  + {b.sample_id}: {compact_value(a.prediction, max_dict=12)!r} -> "
                f"{compact_value(b.prediction, max_dict=12)!r} (target={b.target!r})"
            )
    if summary.regressed:
        header = (
            f"\nRegressed (right -> wrong, showing {args.limit} of {len(summary.regressed)}; use --limit N):"
            if len(summary.regressed) > args.limit
            else "\nRegressed (right -> wrong):"
        )
        print(header)
        for a, b in summary.regressed[: args.limit]:
            print(
                f"  - {b.sample_id}: {compact_value(a.prediction, max_dict=12)!r} -> "
                f"{compact_value(b.prediction, max_dict=12)!r} (target={b.target!r})"
            )
    if summary.failure_tag_counts_b:
        print("\nRemaining failure tags:")
        for tag, count in summary.failure_tag_counts_b.items():
            print(f"  * {tag}: {count}")
    return 0


def cmd_failures(args: argparse.Namespace) -> int:
    root = _repo_root()
    ledger_dir = root / "ledger"
    trial_id = args.trial_id or args.trial_flag
    if not trial_id:
        trials = load_trials(ledger_dir)
        if not trials:
            print("No trials recorded yet.")
            return 1
        trial_id = trials[-1].trial_id

    outcomes = load_trace(ledger_dir, trial_id)
    matching_failures = [
        o
        for o in outcomes
        if not o.passed
        and (args.split is None or o.split == args.split)
        and (args.tag is None or o.failure_tag == args.tag)
    ]
    total_matching = len(matching_failures)
    tag_counts = Counter(o.failure_tag or "unclassified" for o in matching_failures)
    pairs = find_contrastive_pairs(outcomes, limit=args.limit, split=args.split, tag=args.tag)

    filters = []
    if args.split:
        filters.append(f"split={args.split}")
    if args.tag:
        filters.append(f"tag={args.tag}")
    filter_note = f" [{', '.join(filters)}]" if filters else ""
    showing = (
        f"(showing {len(pairs)} of {total_matching}; use --limit N)"
        if total_matching > len(pairs)
        else f"(showing {len(pairs)} of {total_matching})"
    )

    print(
        f"Contrastive failure analysis for {trial_id}{filter_note}: "
        f"{total_matching} failures {showing}"
    )
    if tag_counts:
        tags_str = ", ".join(f"{t}={c}" for t, c in tag_counts.most_common())
        print(f"  Tags: {tags_str}")
    if not pairs:
        print("  Zero matching failures!")
        return 0

    seen_near: set[str] = set()
    for item in pairs:
        f = item["failure"]
        p = item["nearest_pass"]
        print(
            f"\n  FAIL {f.sample_id} [tag={f.failure_tag}] score={f.score:.3f} target={f.target!r}"
        )
        print(f"       obs={compact_value(f.obs_summary)} diag={compact_value(f.diagnostics)}")
        if p is not None:
            if p.sample_id in seen_near:
                print(
                    f"  NEAR {p.sample_id} (dist={item['distance']}, same passing neighbor as above)"
                )
            else:
                seen_near.add(p.sample_id)
                print(
                    f"  NEAR {p.sample_id} (dist={item['distance']}) score={p.score:.3f} target={p.target!r}"
                )
                print(
                    f"       obs={compact_value(p.obs_summary)} diag={compact_value(p.diagnostics)}"
                )
    return 0


def _downsample_diag(obj: Any, waypoints: int, *, trim_constant_tail: bool = True) -> Any:
    if isinstance(obj, list):
        if len(obj) > waypoints:
            return downsample_sequence(
                obj, waypoints=waypoints, trim_constant_tail=trim_constant_tail
            )
        return [_downsample_diag(x, waypoints, trim_constant_tail=trim_constant_tail) for x in obj]
    if isinstance(obj, dict):
        return {
            k: _downsample_diag(v, waypoints, trim_constant_tail=trim_constant_tail)
            for k, v in obj.items()
        }
    return obj


def cmd_trace(args: argparse.Namespace) -> int:
    root = _repo_root()
    outcomes = load_trace(root / "ledger", args.trial_id)
    match = next((o for o in outcomes if o.sample_id == args.sample_id), None)
    if match is None:
        print(f"Sample '{args.sample_id}' not found in trace {args.trial_id}.", file=sys.stderr)
        return 1

    print(
        f"Trace {args.trial_id} / {match.sample_id} | split={match.split} "
        f"| passed={match.passed} | score={match.score:.4f} | target={match.target!r} "
        f"| tag={match.failure_tag} | latency_ms={match.latency_ms:.4f}"
    )
    print(f"  prediction:  {json.dumps(match.prediction)}")
    print(f"  obs_summary: {json.dumps(match.obs_summary)}")
    diag = (
        match.diagnostics
        if args.raw
        else _downsample_diag(match.diagnostics, args.waypoints, trim_constant_tail=not args.no_trim)
    )
    print(f"  diagnostics: {json.dumps(diag)}")
    return 0


def _resolve_policy_arg(root: Path, raw: str) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    snap = policy_snapshot_path(root / "ledger", raw)
    return snap if snap.exists() else path


def cmd_ablate(args: argparse.Namespace) -> int:
    root = _repo_root()
    base, variants = run_ablation(
        root,
        _resolve_policy_arg(root, args.base),
        [_resolve_policy_arg(root, v) for v in args.variants],
    )
    print(
        f"BASE {base.name:20s} | score={base.dev_score:8.4f} | pass={base.pass_rate:5.1%} "
        f"| gold={base.golden_passed}/{base.golden_total} | {base.bytes} B"
    )
    for v in variants:
        print(
            f"VAR  {v.name:20s} | score={v.dev_score:8.4f} ({v.delta_vs_base:+.4f}) "
            f"| pass={v.pass_rate:5.1%} | gold={v.golden_passed}/{v.golden_total} "
            f"| +{len(v.fixed_ids)}/-{len(v.regressed_ids)} (unique={len(v.unique_fixes)}) | {v.bytes} B"
        )
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    root = _repo_root()
    dest = Path(args.policy) if args.policy else None
    try:
        r = restore_policy(root, args.target, policy_path=dest)
    except (ValueError, FileNotFoundError) as exc:
        print(f"RESTORE FAILED: {exc}", file=sys.stderr)
        return 1

    dest_label = str(dest) if dest else "policy/current.py"
    print(f"Restored {r.trial_id} -> {dest_label} (SHA-256 verified: {r.policy.sha256[:12]})")
    print(
        f"  score={r.dev_score:.4f} | pass={r.pass_rate:.1%} "
        f"| golden={r.golden_passed}/{r.golden_total} "
        f"| {r.policy.bytes} B, {r.policy.loc} LOC, {r.policy.ast_nodes} AST | status={r.status}"
    )
    return 0


def cmd_freeze(args: argparse.Namespace) -> int:
    root = _repo_root()
    extra = [Path(p) for p in args.artifact]
    try:
        dest = freeze_policy(
            root,
            args.name,
            policy_path=Path(args.policy) if args.policy else None,
            extra_artifacts=extra,
            allow_non_best=args.force,
        )
    except ValueError as exc:
        print(f"FREEZE BLOCKED: {exc}", file=sys.stderr)
        return 1

    manifest = verify_frozen_manifest(dest)
    pm = manifest["policy_metrics"]
    best = manifest.get("best_dev_trial")
    best_str = f"{best['trial_id']} ({best['dev_score']:.4f})" if best else "none"
    matched_str = manifest.get("matched_trial_id") or "none"
    print(f"Frozen submission '{manifest['name']}' -> {dest} (SHA-256 verified)")
    print(
        f"  policy.py: {pm['bytes']} B, {pm['loc']} LOC, {pm['ast_nodes']} AST "
        f"| sha256={pm['sha256'][:12]} | matched={matched_str} "
        f"| best={best_str} matches_best={manifest.get('matches_best_dev_trial')}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hl", description="Heuristic Learning (HL) CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate policy/current.py on dev split + golden cases")
    p_eval.add_argument("--kind", choices=["explore", "tune", "pivot", "compress"], required=True)
    p_eval.add_argument("--hypothesis", required=True, help="What this change tests")
    p_eval.add_argument(
        "--structure",
        "--structure-tag",
        dest="structure",
        default="default",
        help="Current policy structure family",
    )
    p_eval.add_argument("--policy", default=None, help="Optional alternate policy file path")
    p_eval.add_argument("--dry-run", action="store_true", help="Evaluate without writing to ledger")
    p_eval.add_argument(
        "--allow-golden-fail",
        action="store_true",
        help="Return exit code 0 even on golden regression (still recorded as rejected_golden)",
    )
    p_eval.set_defaults(func=cmd_eval)

    p_status = sub.add_parser("status", help="Show best trial, history, and 2-round guardrail")
    p_status.set_defaults(func=cmd_status)

    p_diff = sub.add_parser("diff", help="Compare per-sample flips between two trials")
    p_diff.add_argument("trial_a")
    p_diff.add_argument("trial_b")
    p_diff.add_argument("--limit", type=int, default=10)
    p_diff.set_defaults(func=cmd_diff)

    p_fail = sub.add_parser(
        "failures",
        help="Show failing samples paired with nearest passing neighbors for contrastive diagnosis",
    )
    p_fail.add_argument("trial_id", nargs="?", default=None)
    p_fail.add_argument("--trial", dest="trial_flag", default=None, help="Alias for positional trial_id")
    p_fail.add_argument("--limit", type=int, default=5)
    p_fail.add_argument("--split", default=None, help="Filter failures by split (e.g. train, val)")
    p_fail.add_argument("--tag", default=None, help="Filter failures by failure_tag")
    p_fail.set_defaults(func=cmd_failures)

    p_trace = sub.add_parser(
        "trace",
        help="Inspect one sample's execution trace with downsampled sequence waypoints",
    )
    p_trace.add_argument("trial_id")
    p_trace.add_argument("sample_id")
    p_trace.add_argument("--waypoints", type=int, default=12)
    p_trace.add_argument("--raw", action="store_true", help="Print raw undownsampled diagnostics")
    p_trace.add_argument(
        "--no-trim",
        action="store_true",
        help="Keep constant-padded trailing steps when downsampling",
    )
    p_trace.set_defaults(func=cmd_trace)

    p_ablate = sub.add_parser(
        "ablate",
        help="Run controlled multi-variant ablation on identical dev + golden splits",
    )
    p_ablate.add_argument("--base", required=True, help="Baseline policy path or trial ID")
    p_ablate.add_argument(
        "variants", nargs="+", help="One or more candidate variant policy paths or trial IDs"
    )
    p_ablate.set_defaults(func=cmd_ablate)

    p_restore = sub.add_parser(
        "restore",
        help="Restore policy/current.py byte-for-byte from a recorded trial snapshot",
    )
    p_restore.add_argument("target", help="Trial ID (e.g. T0004), 'best', or 'best-raw'")
    p_restore.add_argument(
        "--policy", default=None, help="Optional destination policy path (default: policy/current.py)"
    )
    p_restore.set_defaults(func=cmd_restore)

    p_freeze = sub.add_parser("freeze", help="Freeze policy + SHA-256 manifest for blind referee")
    p_freeze.add_argument("name", help="Submission name under freeze/<name>/")
    p_freeze.add_argument("--policy", default=None)
    p_freeze.add_argument("--artifact", action="append", default=[], help="Extra artifact files")
    p_freeze.add_argument(
        "--force",
        action="store_true",
        help="Allow freezing even when policy SHA-256 does not match best valid dev trial",
    )
    p_freeze.set_defaults(func=cmd_freeze)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
