"""Meta-HL evaluator: scores `hl-template` itself across 10 real-world harness probes.

Run:
    uv run python meta/evaluate_template.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path

from hl.cli import main as cli_main
from hl.harness import (
    freeze_policy,
    restore_policy,
    run_ablation,
    run_dev_eval,
    sha256_file,
    verify_frozen_manifest,
)
from hl.ledger import (
    check_anti_tuning_guardrail,
    check_overfit_warning,
    find_contrastive_pairs,
    load_trace,
    load_trials,
    policy_snapshot_path,
)
from hl.protocol import PolicyMetrics, SampleOutcome, TrialRecord

REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = REPO_ROOT / "meta" / "tasks"


@dataclass(frozen=True)
class MetaCheck:
    name: str
    passed: bool
    detail: str


def _probe_prompt_budget() -> MetaCheck:
    agents_lines = len((REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines())
    skill_lines = len(
        (REPO_ROOT / ".agents" / "skills" / "explore-policy" / "SKILL.md")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    ok = agents_lines <= 120 and skill_lines <= 80
    return MetaCheck(
        name="prompt_context_budget",
        passed=ok,
        detail=f"AGENTS.md={agents_lines}/120 lines, SKILL.md={skill_lines}/80 lines",
    )


def _probe_episodic_and_trace_compactness(tmp: Path) -> MetaCheck:
    ledger = tmp / "lander_ledger"
    pol = tmp / "naive_lander.py"
    pol.write_text("def decide(o, s=None): return (2 if o['vy'] < -0.3 else 0), {}\n", encoding="utf-8")
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    rep = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Naive lander baseline",
        policy_path=pol,
        adapter_path=TASKS_DIR / "lunar_physics.py",
        golden_path=golden,
        ledger_dir=ledger,
    )
    buf_fail = io.StringIO()
    buf_trace = io.StringIO()
    buf_trace_notrim = io.StringIO()
    cwd_orig = Path.cwd()
    try:
        ws = tmp / "ws_lander"
        ws.mkdir()
        (ws / "ledger").symlink_to(ledger)
        os.chdir(ws)
        with redirect_stdout(buf_fail):
            cli_main(["failures", "T0001", "--limit", "5"])
        with redirect_stdout(buf_trace):
            rc_trace = cli_main(["trace", "T0001", "lander-100", "--waypoints", "8"])
        with redirect_stdout(buf_trace_notrim):
            cli_main(["trace", "T0001", "lander-100", "--waypoints", "8", "--no-trim"])
    finally:
        os.chdir(cwd_orig)

    fail_out = buf_fail.getvalue()
    trace_out = buf_trace.getvalue()
    trace_notrim_out = buf_trace_notrim.getvalue()
    ok = (
        rep.record.n_samples == 20
        and len(fail_out) < 3000
        and "<list len=" in fail_out
        and "use --limit N" in fail_out
        and rc_trace == 0
        and '"repeated_until_step": 139' in trace_out
        and '"step": 139' not in trace_out
        and '"step": 139' in trace_notrim_out
    )
    return MetaCheck(
        name="episodic_and_compact_traces",
        passed=ok,
        detail=(
            f"episodes={rep.record.n_samples}, hl_failures_chars={len(fail_out)} (cap <3000), "
            f"hl_trace_rc={rc_trace}, tail_trimmed={('"repeated_until_step": 139' in trace_out)}"
        ),
    )


def _probe_overfit_detection(tmp: Path) -> MetaCheck:
    ledger = tmp / "triage_ledger"
    pol = tmp / "overfit_triage.py"
    pol.write_text(
        """MEM = {
    'parcelco.com': 'Shipping', 'shopfast.com': 'Receipts', 'grocerly.com': 'Receipts',
    'bankone.com': 'Auth & Alerts', 'utilgrid.com': 'Bills', 'dailybrief.io': 'Newsletters',
    'techdigest.io': 'Newsletters', 'cloudid.com': 'AI & Dev', 'modelhub.ai': 'AI & Dev',
}
def decide(obs, s=None):
    return MEM.get(obs['root_domain'], 'Receipts'), {}
""",
        encoding="utf-8",
    )
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    rep = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Domain memorizer (should trigger overfit warning)",
        policy_path=pol,
        adapter_path=TASKS_DIR / "shifting_triage.py",
        golden_path=golden,
        ledger_dir=ledger,
    )
    warn_triage = check_overfit_warning(rep.record)

    pm = PolicyMetrics(bytes=100, loc=5, ast_nodes=20, sha256="0" * 64)
    benign_return = TrialRecord(
        trial_id="T0001", timestamp_utc="", git_commit="", kind="tune", structure_tag="s",
        hypothesis="", parent_id=None, dev_score=201.0, pass_rate=0.9, n_samples=30,
        golden_passed=3, golden_total=3, p95_latency_ms=0.01, policy=pm, is_new_best=True,
        status="kept", dev_train_score=205.0, dev_val_score=195.0, overfit_gap=10.0,
    )
    neg_baseline = TrialRecord(
        trial_id="T0001", timestamp_utc="", git_commit="", kind="explore", structure_tag="s",
        hypothesis="", parent_id=None, dev_score=-109.0, pass_rate=0.03, n_samples=30,
        golden_passed=0, golden_total=3, p95_latency_ms=0.01, policy=pm, is_new_best=False,
        status="rejected_golden", dev_train_score=-91.0, dev_val_score=-145.0, overfit_gap=54.0,
    )
    crash_sign_cross = TrialRecord(
        trial_id="T0001", timestamp_utc="", git_commit="", kind="pivot", structure_tag="s",
        hypothesis="", parent_id=None, dev_score=18.93, pass_rate=0.40, n_samples=30,
        golden_passed=1, golden_total=3, p95_latency_ms=0.01, policy=pm, is_new_best=False,
        status="rejected_golden", dev_train_score=45.49, dev_val_score=-34.19, overfit_gap=79.68,
    )
    stress_gap = TrialRecord(
        trial_id="T0002", timestamp_utc="", git_commit="", kind="pivot", structure_tag="s",
        hypothesis="", parent_id=None, dev_score=216.76, pass_rate=0.967, n_samples=30,
        golden_passed=3, golden_total=3, p95_latency_ms=0.01, policy=pm, is_new_best=True,
        status="kept", dev_train_score=227.19, dev_val_score=195.90, overfit_gap=31.29,
        split_regime="stress",
    )
    warn_benign = check_overfit_warning(benign_return)
    warn_neg = check_overfit_warning(neg_baseline)
    warn_crash = check_overfit_warning(crash_sign_cross)
    warn_stress = check_overfit_warning(stress_gap)

    stress_ok = warn_stress is not None and "STRESS-SPLIT GAP" in warn_stress and "OVERFIT WARNING" not in warn_stress
    ok = warn_triage is not None and warn_benign is None and warn_neg is None and warn_crash is None and stress_ok
    return MetaCheck(
        name="inner_overfit_detection",
        passed=ok,
        detail=(
            f"triage_warn={warn_triage is not None}, benign={warn_benign is not None}, "
            f"neg={warn_neg is not None}, crash_cross={warn_crash is not None}, stress_ok={stress_ok}"
        ),
    )


def _probe_ablation_isolation(tmp: Path) -> MetaCheck:
    base = tmp / "base.py"
    var_a = tmp / "var_a.py"
    var_b = tmp / "var_b.py"
    var_ab = tmp / "var_ab.py"
    base.write_text("def decide(o, s=None): return 'Receipts', {}\n", encoding="utf-8")
    var_a.write_text(
        "def decide(o, s=None): return ('Shipping' if 'shipped' in o['subject'].lower() else 'Receipts'), {}\n",
        encoding="utf-8",
    )
    var_b.write_text(
        "def decide(o, s=None): return ('Bills' if 'billing' in o['subject'].lower() else 'Receipts'), {}\n",
        encoding="utf-8",
    )
    var_ab.write_text(
        "def decide(o, s=None): s2=o['subject'].lower(); return ('Shipping' if 'shipped' in s2 else 'Bills' if 'billing' in s2 else 'Receipts'), {}\n",
        encoding="utf-8",
    )
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    b_ent, variants = run_ablation(
        REPO_ROOT,
        base,
        [var_a, var_b, var_ab],
        adapter_path=TASKS_DIR / "shifting_triage.py",
        golden_path=golden,
    )
    va, vb, vab = variants
    ok = vab.dev_score > va.dev_score > b_ent.dev_score and vab.dev_score > vb.dev_score
    return MetaCheck(
        name="ablation_isolation",
        passed=ok,
        detail=f"base={b_ent.dev_score:.3f}, A={va.dev_score:.3f}, B={vb.dev_score:.3f}, A+B={vab.dev_score:.3f}",
    )


def _probe_guardrail_and_compression_immunity(tmp: Path) -> MetaCheck:
    ledger = tmp / "guard_ledger"
    pol = tmp / "p.py"
    pol.write_text("def decide(o, s=None): return 'Receipts', {}\n", encoding="utf-8")
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    for kind in ("pivot", "tune", "compress", "tune"):
        run_dev_eval(
            REPO_ROOT,
            kind=kind,
            hypothesis=f"step {kind}",
            structure_tag="s1",
            policy_path=pol,
            adapter_path=TASKS_DIR / "shifting_triage.py",
            golden_path=golden,
            ledger_dir=ledger,
        )
    paused = check_anti_tuning_guardrail(load_trials(ledger)).should_pause
    run_dev_eval(
        REPO_ROOT,
        kind="pivot",
        hypothesis="reset on pivot",
        structure_tag="s2",
        policy_path=pol,
        adapter_path=TASKS_DIR / "shifting_triage.py",
        golden_path=golden,
        ledger_dir=ledger,
    )
    reset_ok = not check_anti_tuning_guardrail(load_trials(ledger)).should_pause
    return MetaCheck(
        name="guardrail_2round_and_reset",
        passed=paused and reset_ok,
        detail=f"paused_after_2_tunes={paused}, reset_after_pivot={reset_ok}",
    )


def _probe_golden_and_freeze_integrity(tmp: Path) -> MetaCheck:
    ledger = tmp / "freeze_ledger"
    pol = tmp / "good.py"
    pol.write_text(
        """def decide(o, s=None):
    t = (o['subject'] + ' ' + o['snippet']).lower()
    if 'sign-in' in t or 'verification' in t: return 'Auth & Alerts', {}
    if 'billing' in t or 'payment due' in t: return 'Bills', {}
    return 'Receipts', {}
""",
        encoding="utf-8",
    )
    other = tmp / "other.py"
    other.write_text("def decide(o, s=None): return 'Shipping', {}\n", encoding="utf-8")
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")
    rep = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Golden check",
        policy_path=pol,
        adapter_path=TASKS_DIR / "shifting_triage.py",
        golden_path=golden,
        ledger_dir=ledger,
    )
    # Non-best policy must be blocked unless allow_non_best=True
    mismatch_blocked = False
    try:
        freeze_policy(
            REPO_ROOT, "meta-bad", policy_path=other, ledger_dir=ledger, freeze_root=tmp / "freeze"
        )
    except ValueError:
        mismatch_blocked = True

    exported = freeze_policy(
        REPO_ROOT, "meta-v1", policy_path=pol, ledger_dir=ledger, freeze_root=tmp / "freeze"
    )
    verify_frozen_manifest(exported)
    (exported / "policy.py").write_text("# tampered\n", encoding="utf-8")
    tamper_caught = False
    try:
        verify_frozen_manifest(exported)
    except ValueError:
        tamper_caught = True
    ok = rep.record.golden_passed == rep.record.golden_total and mismatch_blocked and tamper_caught
    return MetaCheck(
        name="golden_and_tamper_proof_freeze",
        passed=ok,
        detail=(
            f"golden={rep.record.golden_passed}/{rep.record.golden_total}, "
            f"mismatch_blocked={mismatch_blocked}, tamper_caught={tamper_caught}"
        ),
    )


def _probe_mixed_contrastive_distance() -> MetaCheck:
    outcomes = [
        SampleOutcome(
            sample_id="f1", passed=False, score=0.0, prediction="Receipts", target="Bills",
            diagnostics={}, latency_ms=0.01, failure_tag="miss_bill",
            obs_summary={"root_domain": "alpha.com", "from_local": "billing"}, split="val",
        ),
        SampleOutcome(
            sample_id="f2", passed=False, score=0.0, prediction="Receipts", target="Shipping",
            diagnostics={}, latency_ms=0.01, failure_tag="miss_ship",
            obs_summary={"root_domain": "beta.com", "from_local": "tracking"}, split="train",
        ),
        SampleOutcome(
            sample_id="p1", passed=True, score=1.0, prediction="Bills", target="Bills",
            diagnostics={}, latency_ms=0.01, failure_tag=None,
            obs_summary={"root_domain": "gamma.com", "from_local": "orders"}, split="train",
        ),
    ]
    pairs = find_contrastive_pairs(outcomes, limit=5, split="val", tag="miss_bill")
    ok = len(pairs) == 1 and pairs[0]["failure"].sample_id == "f1" and pairs[0]["distance"] == 1.0
    return MetaCheck(
        name="mixed_contrastive_distance",
        passed=ok,
        detail=f"pairs={len(pairs)}, dist={pairs[0]['distance'] if pairs else None}",
    )


def _probe_trace_order_and_diff_transparency(tmp: Path) -> MetaCheck:
    ledger = tmp / "order_ledger"
    p1 = tmp / "p1.py"
    p2 = tmp / "p2.py"
    p1.write_text(
        "def decide(o, s=None): return 'Receipts', {'ranked': {'zeta': 3, 'alpha': 1, 'mid': 2}}\n",
        encoding="utf-8",
    )
    p2.write_text(
        "def decide(o, s=None): return ('Shipping' if 'shipped' in o['subject'].lower() else 'Receipts'), {}\n",
        encoding="utf-8",
    )
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")
    run_dev_eval(
        REPO_ROOT, kind="explore", hypothesis="order check", policy_path=p1,
        adapter_path=TASKS_DIR / "shifting_triage.py", golden_path=golden, ledger_dir=ledger,
    )
    run_dev_eval(
        REPO_ROOT, kind="pivot", hypothesis="diff check", policy_path=p2,
        adapter_path=TASKS_DIR / "shifting_triage.py", golden_path=golden, ledger_dir=ledger,
    )
    loaded = load_trace(ledger, "T0001")
    keys_order = list(loaded[0].diagnostics["ranked"].keys())

    buf = io.StringIO()
    cwd_orig = Path.cwd()
    try:
        ws = tmp / "ws_diff"
        ws.mkdir()
        (ws / "ledger").symlink_to(ledger)
        os.chdir(ws)
        with redirect_stdout(buf):
            cli_main(["diff", "T0001", "T0002", "--limit", "2"])
    finally:
        os.chdir(cwd_orig)
    diff_out = buf.getvalue()
    ok = keys_order == ["zeta", "alpha", "mid"] and "showing 2 of" in diff_out
    return MetaCheck(
        name="trace_order_and_diff_notice",
        passed=ok,
        detail=f"ranked_keys={keys_order}, has_truncation_notice={'showing 2 of' in diff_out}",
    )


def _probe_policy_snapshot_and_restore(tmp: Path) -> MetaCheck:
    ledger = tmp / "restore_ledger"
    p1 = tmp / "r_good.py"
    p1.write_text(
        """def decide(o, s=None):
    t = (o['subject'] + ' ' + o['snippet']).lower()
    if 'sign-in' in t or 'verification' in t: return 'Auth & Alerts', {}
    if 'billing' in t or 'payment due' in t: return 'Bills', {}
    return 'Receipts', {}
""",
        encoding="utf-8",
    )
    p2 = tmp / "r_bad.py"
    p2.write_text("def decide(o, s=None): return 'Shipping', {}\n", encoding="utf-8")
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    r1 = run_dev_eval(
        REPO_ROOT, kind="explore", hypothesis="good", policy_path=p1,
        adapter_path=TASKS_DIR / "shifting_triage.py", golden_path=golden, ledger_dir=ledger,
    )
    r2 = run_dev_eval(
        REPO_ROOT, kind="pivot", hypothesis="bad", policy_path=p2,
        adapter_path=TASKS_DIR / "shifting_triage.py", golden_path=golden, ledger_dir=ledger,
    )
    snaps_exist = (
        policy_snapshot_path(ledger, "T0001").exists()
        and policy_snapshot_path(ledger, "T0002").exists()
    )
    target_pol = tmp / "restored.py"
    restore_policy(REPO_ROOT, "best", policy_path=target_pol, ledger_dir=ledger)
    best_ok = sha256_file(target_pol) == r1.record.policy.sha256

    restore_policy(REPO_ROOT, "T0002", policy_path=target_pol, ledger_dir=ledger)
    id_ok = sha256_file(target_pol) == r2.record.policy.sha256

    policy_snapshot_path(ledger, "T0001").write_text("# corrupted\n", encoding="utf-8")
    tamper_caught = False
    try:
        restore_policy(REPO_ROOT, "T0001", policy_path=target_pol, ledger_dir=ledger)
    except ValueError:
        tamper_caught = True

    ok = snaps_exist and best_ok and id_ok and tamper_caught
    return MetaCheck(
        name="policy_snapshot_and_restore",
        passed=ok,
        detail=f"snaps={snaps_exist}, best_ok={best_ok}, id_ok={id_ok}, tamper_caught={tamper_caught}",
    )


def _probe_forced_freeze_provenance_and_diff_detail(tmp: Path) -> MetaCheck:
    ledger = tmp / "prov_ledger"
    adapter = tmp / "prov_adapter.py"
    adapter.write_text(
        """from hl.protocol import Sample

def load_dev_samples():
    return [Sample("s1", {"x": 1}, "ok"), Sample("s2", {"x": 2}, "ok")]

def load_golden_samples(_path):
    return [Sample("g1", {"x": 1}, "ok")]

def score_sample(sample, pred):
    ok = pred["label"] == sample.target
    return ok, 1.0 if ok else 0.0, None if ok else "miss"
""",
        encoding="utf-8",
    )
    p_bad = tmp / "prov_bad.py"
    p_bad.write_text(
        "def decide(o, s=None):\n"
        "    return {'label': 'bad', 'k1': 1, 'k2': 2, 'k3': 3, 'k4': 4, 'k5': 5, 'k6': 6, "
        "'fuel_cost': 44.2, 'steps': 99}, {}\n",
        encoding="utf-8",
    )
    p_good = tmp / "prov_good.py"
    p_good.write_text(
        "def decide(o, s=None):\n"
        "    return {'label': 'ok', 'k1': 1, 'k2': 2, 'k3': 3, 'k4': 4, 'k5': 5, 'k6': 6, "
        "'fuel_cost': 11.1, 'steps': 41}, {}\n",
        encoding="utf-8",
    )
    golden = tmp / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    run_dev_eval(
        REPO_ROOT, kind="explore", hypothesis="bad gold", policy_path=p_bad,
        adapter_path=adapter, golden_path=golden, ledger_dir=ledger,
    )
    run_dev_eval(
        REPO_ROOT, kind="pivot", hypothesis="fixed", policy_path=p_good,
        adapter_path=adapter, golden_path=golden, ledger_dir=ledger,
    )
    forced = freeze_policy(
        REPO_ROOT,
        "forced-t1",
        policy_path=p_bad,
        ledger_dir=ledger,
        freeze_root=tmp / "prov_freeze",
        allow_non_best=True,
    )
    mf = json.loads((forced / "manifest.json").read_text(encoding="utf-8"))
    prov_ok = (
        mf.get("matched_trial_id") == "T0001"
        and mf.get("matches_best_dev_trial") is False
        and mf.get("forced") is True
    )

    buf = io.StringIO()
    cwd_orig = Path.cwd()
    try:
        ws = tmp / "ws_prov"
        ws.mkdir()
        (ws / "ledger").symlink_to(ledger)
        os.chdir(ws)
        with redirect_stdout(buf):
            cli_main(["diff", "T0001", "T0002"])
    finally:
        os.chdir(cwd_orig)
    diff_out = buf.getvalue()
    diff_ok = "fuel_cost" in diff_out and "steps" in diff_out
    return MetaCheck(
        name="freeze_provenance_diff_detail",
        passed=prov_ok and diff_ok,
        detail=f"matched_trial_id={mf.get('matched_trial_id')}, forced={mf.get('forced')}, diff_has_fuel_steps={diff_ok}",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Meta-HL evaluator for hl-template itself")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="hl_meta_") as td:
        tmp = Path(td)
        checks = [
            _probe_prompt_budget(),
            _probe_episodic_and_trace_compactness(tmp),
            _probe_overfit_detection(tmp),
            _probe_ablation_isolation(tmp),
            _probe_guardrail_and_compression_immunity(tmp),
            _probe_golden_and_freeze_integrity(tmp),
            _probe_mixed_contrastive_distance(),
            _probe_trace_order_and_diff_transparency(tmp),
            _probe_policy_snapshot_and_restore(tmp),
            _probe_forced_freeze_provenance_and_diff_detail(tmp),
        ]

    passed = sum(c.passed for c in checks)
    score = round(100.0 * passed / len(checks), 1)
    print(f"Meta-HL Template Score: {score:.1f}/100 ({passed}/{len(checks)} probes passed)")
    for c in checks:
        icon = "PASS" if c.passed else "FAIL"
        print(f"  [{icon}] {c.name:32s} — {c.detail}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps({"score": score, "passed": passed, "total": len(checks), "checks": [asdict(c) for c in checks]}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
