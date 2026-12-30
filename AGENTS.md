# AGENTS.md — Heuristic Learning (HL) Operating Manual

This repository uses **Heuristic Learning (HL)**: an offline coding agent iteratively synthesizes, tests, and compresses pure-code policies in `@policy/current.py` without neural networks, gradient descent, or runtime LLM calls.

## Entry Points
- `@TASK.md` — frozen task contract (metric, runtime interface, hard constraints, caps).
- `@PLAN.md` — active hypotheses, shared structural assumptions, and compression log (never delete history).
- `@policy/current.py` — the runtime policy artifact (`decide(obs, state=None) -> (pred, diag)`).
- `@task/adapter.py` & `@task/golden.json` — deterministic dev split (optionally tagged `metadata={"split": "train"|"val"}` for overfit detection) + golden regressions.
- `@.agents/skills/explore-policy/SKILL.md` — mandatory failure-driven iteration & trigger→probe protocol.
- `@ledger/trials.jsonl`, `@ledger/failed_directions.md`, `@ledger/meta_rules.md` — persistent HL memory.
- `@meta/evaluate_template.py` — Meta-HL self-evaluation suite for evolving `hl-template` itself.

## Commands (Always Use `uv`)
```bash
uv sync                                                           # Install dev dependencies
uv run pytest                                                     # Framework unit & integration tests
uv run ruff check .                                               # Lint check
uv run python meta/evaluate_template.py                           # Meta-HL harness self-audit (10 probes)
uv run hl eval --kind explore --hypothesis "Baseline"             # Exit 1 on REJECTED_GOLDEN (--allow-golden-fail overrides)
uv run hl status                                                  # Best trial, pass rates, overfit gaps, 2-round guardrail
uv run hl failures --split val --tag <tag>                        # Compact contrastive failure vs. deduplicated near-pass pairs
uv run hl trace T0001 <sample_id> --waypoints 12                  # Inspect one sample's downsampled mid-episode trace
uv run hl diff T0001 T0002                                        # Sample-level flips + golden/LOC/AST/byte deltas
uv run hl ablate --base a.py b.py c.py                            # Controlled 2x2 / multi-variant ablation
uv run hl restore best                                            # Byte-exact SHA-256 restore from ledger/policies/ (T0004|best|best-raw)
uv run hl freeze v1                                               # SHA-256 export; verifies match with best_dev_trial (--force overrides)
```

## Non-Negotiable HL Invariants
1. **Sealed referee:** NEVER read, inspect, edit, or execute anything inside `referee/` during search.
2. **Pure runtime code:** `policy/current.py` must be deterministic, self-contained, and make zero LLM or neural-net calls.
3. **One hypothesis per trial:** Record what you expect to change *before* running `uv run hl eval`. Log falsified ideas in `@ledger/failed_directions.md`.
4. **2-round anti-tuning cap:** After 2 consecutive `--kind tune` rounds inside the same structure, pause, state the shared assumption in `@PLAN.md`, and run a falsifying probe or `--kind pivot`.
5. **Heed `OVERFIT WARNING`:** When `dev_train - dev_val` exceeds `12%` relative (`max(1, |train|, |val|)`), check for train-split memorization or brittle thresholds before freezing.
6. **Compress on every new best:** Run `--kind compress` to prune/merge redundant rules and confirm zero regression on dev and `@task/golden.json` (under tight trial budgets, defer compression until the main structural pivots stabilize).
7. **GPU / Browser offload:** Use `colab-dispatch` for GPU/TPU adapters and headless `/browser` checks for WebGL/UI policies.
8. **Git hygiene:** Work on focused feature or tournament branches (`hl/<round>-<branch>`), never force-push to `main`.
