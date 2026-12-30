"""Unit and end-to-end tests for the Heuristic Learning (HL) template framework."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hl.harness import freeze_policy, measure_policy, run_dev_eval, verify_frozen_manifest
from hl.ledger import (
    check_anti_tuning_guardrail,
    diff_trials,
    find_contrastive_pairs,
    load_trace,
    load_trials,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_measure_policy_counts() -> None:
    metrics = measure_policy(REPO_ROOT / "policy" / "current.py")
    assert metrics.bytes > 0
    assert metrics.loc > 0
    assert metrics.ast_nodes > 10
    assert len(metrics.sha256) == 64


def test_dev_eval_diff_guardrail_and_freeze(tmp_path: Path) -> None:
    ledger_dir = tmp_path / "ledger"
    freeze_dir = tmp_path / "freeze"

    # 1. Baseline explore pass using naive seed policy
    seed_policy = tmp_path / "seed_policy.py"
    seed_policy.write_text(
        """def decide(obs, state=None):
    if obs.get('is_visual_only') or obs.get('overlaps_raster'):
        return 'snapshot', {'rule': 'seed_raster'}
    if float(obs.get('mono_ratio', 0.0)) >= 0.65:
        return 'code', {'rule': 'seed_mono'}
    if float(obs.get('font_size_ratio', 1.0)) >= 1.25:
        return 'heading', {'rule': 'seed_large'}
    return 'body', {'rule': 'seed_default'}
""",
        encoding="utf-8",
    )
    r1 = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Baseline threshold policy",
        structure_tag="seed-v0",
        policy_path=seed_policy,
        ledger_dir=ledger_dir,
    )
    assert r1.record.trial_id == "T0001"
    assert r1.record.n_samples >= 250

    # Contrastive pairs exist because baseline is intentionally imperfect
    trace1 = load_trace(ledger_dir, "T0001")
    pairs = find_contrastive_pairs(trace1, limit=3)
    assert len(pairs) > 0
    assert pairs[0]["nearest_pass"] is not None

    # 2. Improved policy (current repo policy)
    better_policy = REPO_ROOT / "policy" / "current.py"
    r2 = run_dev_eval(
        REPO_ROOT,
        kind="pivot",
        hypothesis="Producer-agnostic 9-class layout policy",
        structure_tag="regime-v2",
        policy_path=better_policy,
        ledger_dir=ledger_dir,
    )
    assert r2.record.trial_id == "T0002"
    assert r2.record.dev_score > r1.record.dev_score + 0.40
    assert r2.record.golden_passed == r2.record.golden_total
    assert r2.record.is_new_best is True

    # Sample-level diff confirms major fixes
    diff = diff_trials(ledger_dir, "T0001", "T0002")
    assert len(diff.fixed) > 100

    # 3. Two consecutive tune rounds trigger the anti-tuning pause guardrail
    run_dev_eval(
        REPO_ROOT,
        kind="tune",
        hypothesis="Tune threshold 1",
        structure_tag="regime-v2",
        policy_path=better_policy,
        ledger_dir=ledger_dir,
    )
    assert not check_anti_tuning_guardrail(load_trials(ledger_dir)).should_pause

    run_dev_eval(
        REPO_ROOT,
        kind="tune",
        hypothesis="Tune threshold 2",
        structure_tag="regime-v2",
        policy_path=better_policy,
        ledger_dir=ledger_dir,
    )
    guard = check_anti_tuning_guardrail(load_trials(ledger_dir))
    assert guard.should_pause is True
    assert guard.consecutive_tunes == 2

    # 4. Golden regression rejects a broken policy
    broken_policy = tmp_path / "broken.py"
    broken_policy.write_text("def decide(obs, state=None): return 'body', {}\n", encoding="utf-8")
    r_bad = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Always body (should fail golden)",
        structure_tag="broken",
        policy_path=broken_policy,
        ledger_dir=ledger_dir,
    )
    assert r_bad.record.status == "rejected_golden"
    assert r_bad.record.is_new_best is False
    assert len(r_bad.golden_failures) > 0

    # 5. Freeze + SHA-256 verification detects tampering
    exported = freeze_policy(
        REPO_ROOT,
        "v1",
        policy_path=better_policy,
        ledger_dir=ledger_dir,
        freeze_root=freeze_dir,
    )
    manifest = verify_frozen_manifest(exported)
    assert manifest["name"] == "v1"

    # Tampering invalidates checksum
    (exported / "policy.py").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_frozen_manifest(exported)

    # Summary CSV stays in sync with trials.jsonl
    summary_lines = (ledger_dir / "summary.csv").read_text(encoding="utf-8").splitlines()
    assert len(summary_lines) == 6  # header + 5 trials
    json_lines = (ledger_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(json_lines) == 5
    assert json.loads(json_lines[0])["trial_id"] == "T0001"


def test_episodic_run_sample_adapter(tmp_path: Path) -> None:
    """Verify optional adapter.run_sample + 2-arg summarize_obs for multi-step environments."""
    adapter = tmp_path / "episodic_adapter.py"
    adapter.write_text(
        """from hl.protocol import Sample

def load_dev_samples():
    return [Sample(sample_id="ep-1", obs={"start": 3}, target=3)]

def load_golden_samples(_path):
    return [Sample(sample_id="gold-ep-1", obs={"start": 2}, target=2)]

def run_sample(policy_module, sample):
    pos = int(sample.obs["start"])
    steps = 0
    state = {}
    while pos > 0 and steps < 10:
        act, _ = policy_module.decide({"pos": pos}, state)
        pos -= int(act)
        steps += 1
    return {"final_pos": pos, "steps": steps}, {"trace": steps}, 0.05

def score_sample(sample, prediction):
    ok = prediction["final_pos"] == 0 and prediction["steps"] <= sample.target
    return ok, 1.0 if ok else 0.0, None if ok else "slow"

def summarize_obs(obs, prediction):
    return {"start": obs["start"], "steps": prediction["steps"]}
""",
        encoding="utf-8",
    )
    policy = tmp_path / "step_policy.py"
    policy.write_text("def decide(obs, state=None): return 1, {}\n", encoding="utf-8")
    golden = tmp_path / "golden.json"
    golden.write_text("[]", encoding="utf-8")

    report = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Episodic stepper test",
        policy_path=policy,
        adapter_path=adapter,
        golden_path=golden,
        ledger_dir=tmp_path / "ledger",
    )
    assert report.record.dev_score == 1.0
    assert report.record.golden_passed == 1
    assert report.outcomes[0].obs_summary == {"start": 3, "steps": 3}


def test_compact_value_overfit_warning_and_ablation(tmp_path: Path) -> None:
    from hl.harness import run_ablation
    from hl.ledger import check_overfit_warning, compact_value

    # 1. Compact value summarizes long trajectory lists
    big = {"trajectory": [[i, i * 0.1] for i in range(140)], "note": "x" * 200}
    compacted = compact_value(big)
    assert isinstance(compacted["trajectory"], str)
    assert "len=140" in compacted["trajectory"]
    assert len(compacted["note"]) == 80

    # 2. Inner train/val split detects sender memorization overfit gap
    overfit_pol = tmp_path / "mem.py"
    overfit_pol.write_text(
        """M = {'parcelco.com':'Shipping','shopfast.com':'Receipts','grocerly.com':'Receipts',
'bankone.com':'Auth & Alerts','utilgrid.com':'Bills','dailybrief.io':'Newsletters',
'techdigest.io':'Newsletters','cloudid.com':'AI & Dev','modelhub.ai':'AI & Dev'}
def decide(o, s=None): return M.get(o['root_domain'], 'Receipts'), {}
""",
        encoding="utf-8",
    )
    golden = tmp_path / "empty.json"
    golden.write_text("[]", encoding="utf-8")
    rep = run_dev_eval(
        REPO_ROOT,
        kind="explore",
        hypothesis="Memorize train domains",
        policy_path=overfit_pol,
        adapter_path=REPO_ROOT / "meta" / "tasks" / "shifting_triage.py",
        golden_path=golden,
        ledger_dir=tmp_path / "ledger",
    )
    assert rep.record.overfit_gap is not None and rep.record.overfit_gap > 0.4
    assert check_overfit_warning(rep.record) is not None

    # 3. Ablation isolates unique fixes per variant
    base = tmp_path / "b.py"
    va = tmp_path / "va.py"
    vb = tmp_path / "vb.py"
    base.write_text("def decide(o, s=None): return 'Receipts', {}\n", encoding="utf-8")
    va.write_text("def decide(o, s=None): return ('Shipping' if 'shipped' in o['subject'].lower() else 'Receipts'), {}\n", encoding="utf-8")
    vb.write_text("def decide(o, s=None): return ('Bills' if 'billing' in o['subject'].lower() else 'Receipts'), {}\n", encoding="utf-8")
    b_ent, vars_out = run_ablation(
        REPO_ROOT,
        base,
        [va, vb],
        adapter_path=REPO_ROOT / "meta" / "tasks" / "shifting_triage.py",
        golden_path=golden,
    )
    assert vars_out[0].delta_vs_base > 0
    assert vars_out[1].delta_vs_base > 0
    assert len(vars_out[0].unique_fixes) > 0
    assert len(vars_out[1].unique_fixes) > 0
    assert b_ent.delta_vs_base == 0.0


def test_pr3_meta_hl_fixes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from hl.cli import main as cli_main
    from hl.ledger import check_overfit_warning, downsample_sequence, load_trace
    from hl.protocol import PolicyMetrics, SampleOutcome, TrialRecord

    # 1. Scale-relative overfit warning ignores benign return shifts and negative baselines
    pm = PolicyMetrics(bytes=100, loc=4, ast_nodes=10, sha256="a" * 64)
    benign = TrialRecord(
        trial_id="T0001", timestamp_utc="", git_commit="", kind="tune", structure_tag="s",
        hypothesis="", parent_id=None, dev_score=201.0, pass_rate=0.9, n_samples=30,
        golden_passed=3, golden_total=3, p95_latency_ms=0.01, policy=pm, is_new_best=True,
        status="kept", dev_train_score=205.0, dev_val_score=195.0, overfit_gap=10.0,
    )
    neg_base = TrialRecord(
        trial_id="T0001", timestamp_utc="", git_commit="", kind="explore", structure_tag="s",
        hypothesis="", parent_id=None, dev_score=-109.0, pass_rate=0.03, n_samples=30,
        golden_passed=0, golden_total=3, p95_latency_ms=0.01, policy=pm, is_new_best=False,
        status="rejected_golden", dev_train_score=-91.0, dev_val_score=-145.0, overfit_gap=54.0,
    )
    real_overfit = TrialRecord(
        trial_id="T0002", timestamp_utc="", git_commit="", kind="pivot", structure_tag="s",
        hypothesis="", parent_id=None, dev_score=150.0, pass_rate=0.7, n_samples=30,
        golden_passed=3, golden_total=3, p95_latency_ms=0.01, policy=pm, is_new_best=True,
        status="kept", dev_train_score=200.0, dev_val_score=120.0, overfit_gap=80.0,
    )
    assert check_overfit_warning(benign) is None
    assert check_overfit_warning(neg_base) is None
    msg = check_overfit_warning(real_overfit)
    assert msg is not None and "40.0%" in msg and "memorization" in msg

    # 2. Mixed numeric + categorical contrastive distance & split/tag filters
    outcomes = [
        SampleOutcome("f1", False, 0.0, "A", "B", {}, 0.01, "tag_x", {"seed": 1, "dom": "a.com", "val": 10.0}, "val"),
        SampleOutcome("f2", False, 0.0, "A", "C", {}, 0.01, "tag_y", {"seed": 2, "dom": "b.com", "val": 10.0}, "train"),
        SampleOutcome("p1", True, 1.0, "B", "B", {}, 0.01, None, {"seed": 999, "dom": "c.com", "val": 10.0}, "train"),
        SampleOutcome("p2", True, 1.0, "B", "B", {}, 0.01, None, {"seed": 500, "dom": "a.com", "val": 12.0}, "train"),
    ]
    pairs = find_contrastive_pairs(outcomes, limit=5, split="val", tag="tag_x")
    assert len(pairs) == 1
    assert pairs[0]["nearest_pass"].sample_id == "p1"  # val matches, dom differs (ignored seed)
    assert pairs[0]["distance"] > 0.0

    # 3. Downsample preserves endpoints
    ds = downsample_sequence(list(range(140)), waypoints=8)
    assert len(ds) == 8 and ds[0]["step"] == 0 and ds[-1]["step"] == 139

    # 4. Trace insertion order, AST-first tie-breaking, diff notice, freeze mismatch guard, and hl trace CLI
    ledger_dir = tmp_path / "ledger"
    freeze_dir = tmp_path / "freeze"
    pol_verbose = tmp_path / "pv.py"
    pol_verbose.write_text(
        "def decide(o, s=None):\n"
        "    t = (o['subject'] + ' ' + o['snippet']).lower()\n"
        "    if 'sign-in' in t: return 'Auth & Alerts', {'ranked': {'zeta': 3, 'alpha': 1, 'mid': 2}, 'traj': list(range(140))}\n"
        "    if 'billing' in t: return 'Bills', {'ranked': {'zeta': 3, 'alpha': 1, 'mid': 2}, 'traj': list(range(140))}\n"
        "    x = 'Receipts'\n"
        "    return x, {'ranked': {'zeta': 3, 'alpha': 1, 'mid': 2}, 'traj': list(range(140))}\n",
        encoding="utf-8",
    )
    pol_ast_smaller = tmp_path / "pa.py"
    # More bytes (long comment) but fewer AST nodes than pol_verbose
    pol_ast_smaller.write_text(
        "# " + ("comment " * 45) + "\n"
        "def decide(o, s=None):\n"
        "    t = o['subject'].lower()\n"
        "    return ('Auth & Alerts' if 'sign-in' in t else 'Bills' if 'billing' in t else 'Receipts'), {}\n",
        encoding="utf-8",
    )
    pol_better = tmp_path / "pb.py"
    pol_better.write_text(
        "def decide(o, s=None):\n"
        "    t = o['subject'].lower()\n"
        "    return ('Auth & Alerts' if 'sign-in' in t else 'Bills' if 'billing' in t else 'Shipping' if 'shipped' in t else 'Receipts'), {}\n",
        encoding="utf-8",
    )
    golden = tmp_path / "empty.json"
    golden.write_text("[]", encoding="utf-8")

    r1 = run_dev_eval(
        REPO_ROOT, kind="explore", hypothesis="v1", policy_path=pol_verbose,
        adapter_path=REPO_ROOT / "meta" / "tasks" / "shifting_triage.py", golden_path=golden, ledger_dir=ledger_dir,
    )
    r2 = run_dev_eval(
        REPO_ROOT, kind="compress", hypothesis="fewer AST despite more bytes", policy_path=pol_ast_smaller,
        adapter_path=REPO_ROOT / "meta" / "tasks" / "shifting_triage.py", golden_path=golden, ledger_dir=ledger_dir,
    )
    assert r2.record.policy.bytes > r1.record.policy.bytes
    assert r2.record.policy.ast_nodes < r1.record.policy.ast_nodes
    assert r2.record.is_new_best is True

    # Diagnostic key order preserved in JSONL
    loaded = load_trace(ledger_dir, "T0001")
    assert list(loaded[0].diagnostics["ranked"].keys()) == ["zeta", "alpha", "mid"]

    # Freeze blocks mismatched policy unless allow_non_best=True
    with pytest.raises(ValueError, match="does not match best valid trial"):
        freeze_policy(REPO_ROOT, "bad", policy_path=pol_better, ledger_dir=ledger_dir, freeze_root=freeze_dir)
    forced = freeze_policy(
        REPO_ROOT, "forced", policy_path=pol_better, ledger_dir=ledger_dir, freeze_root=freeze_dir, allow_non_best=True
    )
    assert json.loads((forced / "manifest.json").read_text())["matches_best_dev_trial"] is False

    # CLI checks: hl diff truncation notice, hl trace, hl freeze --force summary
    run_dev_eval(
        REPO_ROOT, kind="pivot", hypothesis="ship", policy_path=pol_better,
        adapter_path=REPO_ROOT / "meta" / "tasks" / "shifting_triage.py", golden_path=golden, ledger_dir=ledger_dir,
    )
    monkeypatch.chdir(tmp_path)
    assert cli_main(["diff", "T0001", "T0003", "--limit", "2"]) == 0
    diff_out = capsys.readouterr().out
    assert "showing 2 of" in diff_out and "ast " in diff_out and "loc " in diff_out

    assert cli_main(["trace", "T0001", "train-000", "--waypoints", "6"]) == 0
    trace_out = capsys.readouterr().out
    assert '"step": 139' in trace_out


def test_pr4_meta_hl_v4_fixes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hl.cli import _downsample_diag
    from hl.cli import main as cli_main
    from hl.harness import restore_policy, sha256_file
    from hl.ledger import check_overfit_warning, downsample_sequence, policy_snapshot_path
    from hl.protocol import PolicyMetrics, TrialRecord

    # 1. Constant-tail trimming edge cases + coordinate vector safety
    padded = list(range(10)) + [99, 99, 99, 99]
    trimmed = downsample_sequence(padded, waypoints=6)
    assert trimmed[-1]["step"] == 10
    assert trimmed[-1]["repeated_until_step"] == 13
    untrimmed = downsample_sequence(padded, waypoints=6, trim_constant_tail=False)
    assert untrimmed[-1]["step"] == 13
    assert "repeated_until_step" not in untrimmed[-1]
    short_tail = [1, 2, 3, 4, 4]  # only 1 repeated trailing step -> do not trim
    assert "repeated_until_step" not in downsample_sequence(short_tail, waypoints=5)[-1]
    all_same = downsample_sequence([7, 7, 7, 7], waypoints=4)
    assert len(all_same) == 1 and all_same[0]["repeated_until_step"] == 3
    assert _downsample_diag([0.0, 0.0, 0.0], waypoints=4) == [0.0, 0.0, 0.0]

    # 2. Crash sign-crossing suppression + stress-split regime messaging
    pm = PolicyMetrics(bytes=100, loc=4, ast_nodes=10, sha256="b" * 64)
    crash_sign_cross = TrialRecord(
        trial_id="T0001", timestamp_utc="", git_commit="", kind="pivot", structure_tag="s",
        hypothesis="", parent_id=None, dev_score=18.93, pass_rate=0.40, n_samples=30,
        golden_passed=1, golden_total=3, p95_latency_ms=0.01, policy=pm, is_new_best=False,
        status="rejected_golden", dev_train_score=45.49, dev_val_score=-34.19, overfit_gap=79.68,
    )
    assert check_overfit_warning(crash_sign_cross) is None

    stress_adapter = tmp_path / "stress_adapter.py"
    stress_adapter.write_text(
        """from hl.protocol import Sample
SPLIT_REGIME = "stress"

def load_dev_samples():
    return [
        Sample("tr-0", {"x": 1}, "ok", {"split": "train"}),
        Sample("va-0", {"x": 2}, "ok", {"split": "val"}),
    ]

def load_golden_samples(_path):
    return [Sample("g-0", {"x": 1}, "ok")]

def score_sample(sample, pred):
    ok = pred["label"] == sample.target
    score = 1.0 if ok else 0.0
    return ok, score, None if ok else "miss"
""",
        encoding="utf-8",
    )
    pol_good = tmp_path / "good.py"
    pol_good.write_text(
        "def decide(o, s=None):\n"
        "    return {'label': 'ok', 'a': 1, 'b': 2, 'c': 3, 'd': 4, 'e': 5, 'f': 6, "
        "'fuel_cost': 12.5, 'steps': 42}, {}\n",
        encoding="utf-8",
    )
    pol_stress_fail = tmp_path / "stress_fail.py"
    pol_stress_fail.write_text(
        "def decide(o, s=None):\n"
        "    lbl = 'ok' if o['x'] == 1 else 'bad'\n"
        "    return {'label': lbl, 'a': 1, 'b': 2, 'c': 3, 'd': 4, 'e': 5, 'f': 6, "
        "'fuel_cost': 25.0, 'steps': 88}, {}\n",
        encoding="utf-8",
    )
    pol_bad_gold = tmp_path / "bad_gold.py"
    pol_bad_gold.write_text(
        "def decide(o, s=None):\n"
        "    return {'label': 'bad', 'a': 1, 'b': 2, 'c': 3, 'd': 4, 'e': 5, 'f': 6, "
        "'fuel_cost': 99.0, 'steps': 140}, {}\n",
        encoding="utf-8",
    )
    pol_dir = tmp_path / "policy"
    pol_dir.mkdir()
    cur_pol = pol_dir / "current.py"
    cur_pol.write_bytes(pol_good.read_bytes())
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    (task_dir / "adapter.py").write_bytes(stress_adapter.read_bytes())
    (task_dir / "golden.json").write_text("[]", encoding="utf-8")

    # 3. CLI eval (--structure-tag alias), snapshot creation, stress warning, diff detail, failures hint
    monkeypatch.chdir(tmp_path)
    assert cli_main(["eval", "--kind", "explore", "--structure-tag", "s1", "--hypothesis", "good"]) == 0
    capsys.readouterr()

    cur_pol.write_bytes(pol_stress_fail.read_bytes())
    assert cli_main(["eval", "--kind", "pivot", "--structure", "s2", "--hypothesis", "stress"]) == 0
    stress_out = capsys.readouterr().out
    assert "STRESS-SPLIT GAP" in stress_out and "OVERFIT WARNING" not in stress_out

    cur_pol.write_bytes(pol_bad_gold.read_bytes())
    assert cli_main(["eval", "--kind", "tune", "--structure", "s2", "--hypothesis", "bad", "--allow-golden-fail"]) == 0
    capsys.readouterr()

    assert policy_snapshot_path(tmp_path / "ledger", "T0001").exists()
    assert policy_snapshot_path(tmp_path / "ledger", "T0002").exists()
    assert policy_snapshot_path(tmp_path / "ledger", "T0003").exists()

    # diff shows keys 8 & 9 (fuel_cost, steps)
    assert cli_main(["diff", "T0003", "T0001"]) == 0
    diff_out = capsys.readouterr().out
    assert "fuel_cost" in diff_out and "steps" in diff_out

    # failures supports --trial and prints --limit hint on truncation
    assert cli_main(["failures", "--trial", "T0003", "--limit", "1"]) == 0
    fail_out = capsys.readouterr().out
    assert "use --limit N" in fail_out

    # 4. Force freeze provenance (matched_trial_id + forced)
    assert cli_main(["freeze", "forced-t3", "--force"]) == 0
    freeze_out = capsys.readouterr().out
    assert "matched=T0003" in freeze_out
    mf = json.loads((tmp_path / "freeze" / "forced-t3" / "manifest.json").read_text(encoding="utf-8"))
    assert mf["matched_trial_id"] == "T0003"
    assert mf["matches_best_dev_trial"] is False
    assert mf["forced"] is True

    # 5. hl restore best / best-raw / T0003 + hl ablate trial IDs + tamper check
    assert cli_main(["restore", "best"]) == 0
    assert sha256_file(cur_pol) == sha256_file(pol_good)
    capsys.readouterr()

    assert cli_main(["restore", "best-raw"]) == 0
    assert sha256_file(cur_pol) == sha256_file(pol_good)
    capsys.readouterr()

    assert cli_main(["restore", "T0003"]) == 0
    assert sha256_file(cur_pol) == sha256_file(pol_bad_gold)
    capsys.readouterr()

    assert cli_main(["ablate", "--base", "T0003", "T0001", "T0002"]) == 0
    abl_out = capsys.readouterr().out
    assert "T0003" in abl_out and "T0001" in abl_out and "T0002" in abl_out

    policy_snapshot_path(tmp_path / "ledger", "T0001").write_text("# tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Snapshot SHA-256 mismatch"):
        restore_policy(tmp_path, "T0001")
