"""Evaluation harness, policy complexity profiler, ablation runner, and SHA-256 freeze/verify."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import math
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

from hl.ledger import (
    append_trial,
    best_valid_trial,
    load_trials,
    next_trial_id,
    policy_snapshot_path,
)
from hl.protocol import (
    EvalReport,
    PolicyMetrics,
    Sample,
    SampleOutcome,
    TrialKind,
    TrialRecord,
    TrialStatus,
)


@dataclass(frozen=True)
class AblationEntry:
    """Comparison metrics for a single policy variant in `hl ablate`."""

    name: str
    path: str
    dev_score: float
    delta_vs_base: float
    pass_rate: float
    golden_passed: int
    golden_total: int
    bytes: int
    ast_nodes: int
    fixed_ids: list[str]
    regressed_ids: list[str]
    unique_fixes: list[str]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def measure_policy(policy_path: Path) -> PolicyMetrics:
    source = policy_path.read_text(encoding="utf-8")
    raw = source.encode("utf-8")
    tree = ast.parse(source, filename=str(policy_path))
    ast_nodes = sum(1 for _ in ast.walk(tree))
    loc = sum(
        1
        for line in source.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    return PolicyMetrics(
        bytes=len(raw),
        loc=loc,
        ast_nodes=ast_nodes,
        sha256=hashlib.sha256(raw).hexdigest(),
    )


def load_module_from_path(module_name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def current_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def evaluate_samples(
    policy_module: ModuleType,
    adapter_module: ModuleType,
    samples: list[Sample],
) -> list[SampleOutcome]:
    if not hasattr(policy_module, "decide"):
        raise AttributeError("Policy module must define `decide(obs, state=None) -> (pred, diag)`")

    outcomes: list[SampleOutcome] = []
    has_runner = hasattr(adapter_module, "run_sample")
    has_summarizer = hasattr(adapter_module, "summarize_obs")
    summarizer_takes_pred = (
        has_summarizer and len(inspect.signature(adapter_module.summarize_obs).parameters) >= 2
    )
    for sample in samples:
        if has_runner:
            prediction, diagnostics, elapsed_ms = adapter_module.run_sample(policy_module, sample)
        else:
            state: dict[str, Any] = {}
            t0 = time.perf_counter()
            result = policy_module.decide(dict(sample.obs), state)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if isinstance(result, tuple) and len(result) == 2:
                prediction, diagnostics = result
            else:
                prediction, diagnostics = result, {}

        passed, score, failure_tag = adapter_module.score_sample(sample, prediction)
        if summarizer_takes_pred:
            obs_summary = adapter_module.summarize_obs(sample.obs, prediction)
        elif has_summarizer:
            obs_summary = adapter_module.summarize_obs(sample.obs)
        else:
            obs_summary = dict(sample.obs)
        split_tag = sample.metadata.get("split") if isinstance(sample.metadata, dict) else None
        outcomes.append(
            SampleOutcome(
                sample_id=sample.sample_id,
                passed=bool(passed),
                score=float(score),
                prediction=prediction,
                target=sample.target,
                diagnostics=diagnostics if isinstance(diagnostics, dict) else {"raw": diagnostics},
                latency_ms=round(elapsed_ms, 4),
                failure_tag=failure_tag,
                obs_summary=obs_summary,
                split=str(split_tag) if split_tag is not None else None,
            )
        )
    return outcomes


def _split_scores(outcomes: list[SampleOutcome]) -> tuple[float | None, float | None, float | None]:
    train = [o.score for o in outcomes if o.split == "train"]
    val = [o.score for o in outcomes if o.split == "val"]
    if not train or not val:
        return None, None, None
    tr_mean = sum(train) / len(train)
    va_mean = sum(val) / len(val)
    return round(tr_mean, 6), round(va_mean, 6), round(tr_mean - va_mean, 6)


def run_dev_eval(
    repo_root: Path,
    *,
    kind: TrialKind,
    hypothesis: str,
    structure_tag: str = "default",
    policy_path: Path | None = None,
    adapter_path: Path | None = None,
    golden_path: Path | None = None,
    ledger_dir: Path | None = None,
    dry_run: bool = False,
) -> EvalReport:
    policy_path = policy_path or (repo_root / "policy" / "current.py")
    adapter_path = adapter_path or (repo_root / "task" / "adapter.py")
    golden_path = golden_path or (repo_root / "task" / "golden.json")
    ledger_dir = ledger_dir or (repo_root / "ledger")

    policy_mod = load_module_from_path("hl_policy_runtime", policy_path)
    adapter_mod = load_module_from_path("hl_task_adapter", adapter_path)

    dev_samples: list[Sample] = adapter_mod.load_dev_samples()
    dev_outcomes = evaluate_samples(policy_mod, adapter_mod, dev_samples)

    golden_samples: list[Sample] = adapter_mod.load_golden_samples(golden_path)
    golden_outcomes = evaluate_samples(policy_mod, adapter_mod, golden_samples)
    golden_failures = [o for o in golden_outcomes if not o.passed]

    dev_score = sum(o.score for o in dev_outcomes) / max(1, len(dev_outcomes))
    dev_train_score, dev_val_score, overfit_gap = _split_scores(dev_outcomes)
    pass_rate = sum(1 for o in dev_outcomes if o.passed) / max(1, len(dev_outcomes))
    p95_latency = _percentile([o.latency_ms for o in dev_outcomes], 0.95)
    metrics = measure_policy(policy_path)

    existing = load_trials(ledger_dir)
    prev_best = best_valid_trial(existing)
    trial_id = next_trial_id(existing)
    parent_id = existing[-1].trial_id if existing else None

    if golden_failures:
        status: TrialStatus = "rejected_golden"
        is_new_best = False
    elif prev_best is None:
        status = "baseline"
        is_new_best = True
    else:
        status = "kept"
        better_score = round(dev_score, 9) > round(prev_best.dev_score, 9)
        tied_smaller = round(dev_score, 9) == round(prev_best.dev_score, 9) and (
            (metrics.ast_nodes, metrics.bytes) < (prev_best.policy.ast_nodes, prev_best.policy.bytes)
        )
        is_new_best = better_score or tied_smaller

    split_regime = str(getattr(adapter_mod, "SPLIT_REGIME", "iid"))
    record = TrialRecord(
        trial_id=trial_id,
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        git_commit=current_git_commit(repo_root),
        kind=kind,
        structure_tag=structure_tag,
        hypothesis=hypothesis,
        parent_id=parent_id,
        dev_score=round(dev_score, 6),
        pass_rate=round(pass_rate, 6),
        n_samples=len(dev_outcomes),
        golden_passed=len(golden_outcomes) - len(golden_failures),
        golden_total=len(golden_outcomes),
        p95_latency_ms=round(p95_latency, 4),
        policy=metrics,
        is_new_best=is_new_best,
        status=status,
        dev_train_score=dev_train_score,
        dev_val_score=dev_val_score,
        overfit_gap=overfit_gap,
        split_regime=split_regime,
    )

    if not dry_run:
        append_trial(ledger_dir, record, dev_outcomes, policy_bytes=policy_path.read_bytes())

    return EvalReport(record=record, outcomes=dev_outcomes, golden_failures=golden_failures)


def run_ablation(
    repo_root: Path,
    base_policy: Path,
    variant_policies: list[Path],
    *,
    adapter_path: Path | None = None,
    golden_path: Path | None = None,
) -> tuple[AblationEntry, list[AblationEntry]]:
    """Run controlled multi-variant ablation on identical dev + golden splits."""
    adapter_path = adapter_path or (repo_root / "task" / "adapter.py")
    golden_path = golden_path or (repo_root / "task" / "golden.json")
    adapter_mod = load_module_from_path("hl_ablate_adapter", adapter_path)
    dev_samples: list[Sample] = adapter_mod.load_dev_samples()
    golden_samples: list[Sample] = adapter_mod.load_golden_samples(golden_path)

    def _eval_one(idx: int, path: Path) -> tuple[PolicyMetrics, list[SampleOutcome], int]:
        mod = load_module_from_path(f"hl_ablate_pol_{idx}", path)
        dev_out = evaluate_samples(mod, adapter_mod, dev_samples)
        gold_out = evaluate_samples(mod, adapter_mod, golden_samples)
        gold_ok = sum(1 for o in gold_out if o.passed)
        return measure_policy(path), dev_out, gold_ok

    base_m, base_out, base_gold = _eval_one(0, base_policy)
    base_score = sum(o.score for o in base_out) / max(1, len(base_out))
    base_pass_map = {o.sample_id: o.passed for o in base_out}
    base_entry = AblationEntry(
        name=base_policy.stem,
        path=str(base_policy),
        dev_score=round(base_score, 6),
        delta_vs_base=0.0,
        pass_rate=round(sum(base_pass_map.values()) / max(1, len(base_out)), 6),
        golden_passed=base_gold,
        golden_total=len(golden_samples),
        bytes=base_m.bytes,
        ast_nodes=base_m.ast_nodes,
        fixed_ids=[],
        regressed_ids=[],
        unique_fixes=[],
    )

    raw_variants = []
    for idx, vpath in enumerate(variant_policies, start=1):
        vm, vout, vgold = _eval_one(idx, vpath)
        vscore = sum(o.score for o in vout) / max(1, len(vout))
        fixed = [o.sample_id for o in vout if o.passed and not base_pass_map[o.sample_id]]
        regressed = [o.sample_id for o in vout if not o.passed and base_pass_map[o.sample_id]]
        raw_variants.append((vpath, vm, vout, vgold, vscore, fixed, regressed))

    entries: list[AblationEntry] = []
    for i, (vpath, vm, vout, vgold, vscore, fixed, regressed) in enumerate(raw_variants):
        others_fixed = set().union(*(set(rv[5]) for j, rv in enumerate(raw_variants) if j != i))
        unique = sorted(set(fixed) - others_fixed)
        entries.append(
            AblationEntry(
                name=vpath.stem,
                path=str(vpath),
                dev_score=round(vscore, 6),
                delta_vs_base=round(vscore - base_score, 6),
                pass_rate=round(sum(1 for o in vout if o.passed) / max(1, len(vout)), 6),
                golden_passed=vgold,
                golden_total=len(golden_samples),
                bytes=vm.bytes,
                ast_nodes=vm.ast_nodes,
                fixed_ids=fixed,
                regressed_ids=regressed,
                unique_fixes=unique,
            )
        )
    return base_entry, entries


def restore_policy(
    repo_root: Path,
    target: str,
    *,
    policy_path: Path | None = None,
    ledger_dir: Path | None = None,
) -> TrialRecord:
    """Restore a policy file byte-for-byte from a SHA-256-verified trial snapshot."""
    policy_path = policy_path or (repo_root / "policy" / "current.py")
    ledger_dir = ledger_dir or (repo_root / "ledger")

    trials = load_trials(ledger_dir)
    if not trials:
        raise ValueError("No trials recorded in ledger.")

    if target == "best":
        record = best_valid_trial(trials)
        if record is None:
            raise ValueError(
                "No golden-passing trial recorded in ledger. Specify a trial ID or 'best-raw'."
            )
    elif target == "best-raw":
        record = max(
            trials, key=lambda t: (round(t.dev_score, 9), -t.policy.ast_nodes, -t.policy.bytes)
        )
    else:
        record = next((t for t in trials if t.trial_id == target), None)
        if record is None:
            raise ValueError(f"Trial '{target}' not found in ledger.")

    snap = policy_snapshot_path(ledger_dir, record.trial_id)
    if not snap.exists():
        raise FileNotFoundError(f"Policy snapshot not found for {record.trial_id}: {snap}")
    actual = sha256_file(snap)
    if actual != record.policy.sha256:
        raise ValueError(
            f"Snapshot SHA-256 mismatch for {record.trial_id}: "
            f"expected {record.policy.sha256[:12]}, got {actual[:12]}"
        )

    policy_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(snap, policy_path)
    return record


def freeze_policy(
    repo_root: Path,
    name: str,
    *,
    policy_path: Path | None = None,
    extra_artifacts: list[Path] | None = None,
    ledger_dir: Path | None = None,
    freeze_root: Path | None = None,
    allow_non_best: bool = False,
) -> Path:
    """Snapshot policy + optional learned artifacts with SHA-256 manifest for blind refereeing."""
    policy_path = policy_path or (repo_root / "policy" / "current.py")
    ledger_dir = ledger_dir or (repo_root / "ledger")
    freeze_root = freeze_root or (repo_root / "freeze")

    metrics = measure_policy(policy_path)
    trials = load_trials(ledger_dir)
    best = best_valid_trial(trials)
    matches_best = best is not None and metrics.sha256 == best.policy.sha256
    matched_trial = next((t for t in reversed(trials) if t.policy.sha256 == metrics.sha256), None)

    if trials and not matches_best and not allow_non_best:
        if best is None:
            raise ValueError(
                "No golden-passing trial recorded in ledger. Iterate until golden passes or pass --force."
            )
        raise ValueError(
            f"Policy {policy_path.name} (sha256={metrics.sha256[:12]}) does not match best valid trial "
            f"{best.trial_id} (sha256={best.policy.sha256[:12]}, score={best.dev_score:.4f}). "
            "Run `uv run hl eval` first or pass --force to freeze anyway."
        )

    dest = freeze_root / name
    dest.mkdir(parents=True, exist_ok=True)
    frozen_policy = dest / "policy.py"
    shutil.copy2(policy_path, frozen_policy)

    files_manifest: dict[str, dict[str, Any]] = {
        "policy.py": {
            "sha256": sha256_file(frozen_policy),
            "bytes": frozen_policy.stat().st_size,
        }
    }

    for artifact in extra_artifacts or []:
        target = dest / artifact.name
        shutil.copy2(artifact, target)
        files_manifest[artifact.name] = {
            "sha256": sha256_file(target),
            "bytes": target.stat().st_size,
        }

    manifest = {
        "name": name,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": current_git_commit(repo_root),
        "policy_metrics": metrics.to_dict(),
        "best_dev_trial": best.to_dict() if best else None,
        "matches_best_dev_trial": matches_best,
        "matched_trial_id": matched_trial.trial_id if matched_trial else None,
        "forced": bool(allow_non_best and trials and not matches_best),
        "files": files_manifest,
    }
    (dest / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return dest


def verify_frozen_manifest(freeze_dir: Path) -> dict[str, Any]:
    """Verify every file listed in manifest.json matches its recorded SHA-256 checksum."""
    manifest_path = freeze_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in {freeze_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_name, meta in manifest["files"].items():
        fpath = freeze_dir / rel_name
        if not fpath.exists():
            raise FileNotFoundError(f"Frozen file missing: {fpath}")
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {rel_name}: expected {meta['sha256']}, got {actual}"
            )
    return manifest
