# `meta/` — Applying Heuristic Learning to `hl-template` Itself (Meta-HL)

`meta/` turns **`sragnarsson/hl-template` itself** (`hl/*.py`, `AGENTS.md`, `.agents/skills/explore-policy/SKILL.md`) into the policy under optimization—using zero third-party orchestrators.

## Two Ways to Run Meta-HL

### 1. Fast Deterministic Harness Audit (<1s)
Scores `hl-template` across **10 meta-probes** built directly from real failure modes encountered in our `LunarLander-v3` and `Gmail 13-Label Triage` runs (context-budget compactness, unseen-sender overfit detection, 2-round pause precision, golden gating, 2×2 ablation isolation, episodic parity, policy snapshots/restore, forced-freeze provenance, and tamper-proof freeze):

```bash
uv run python meta/evaluate_template.py
```

### 2. Live Agent A/B Meta-Tournament (Comparing Two Versions of `hl-template`)
To test whether an edit to `AGENTS.md`, `.agents/skills/explore-policy/SKILL.md`, or `hl/` actually makes a coding agent solve tasks better:

1. Create two isolated clones from two commits/branches (`template_a` vs. `template_b`).
2. Copy a dev meta-task (`meta/tasks/lunar_physics.py` or `meta/tasks/shifting_triage.py`) into `task/adapter.py` in both clones.
3. Run a fresh coding-agent session in each clone with an identical trial budget (e.g., **6 trials**).
4. Freeze both winners (`uv run hl freeze meta-run`) and compare:
   - **Sealed held-out score** (primary)
   - **Generalization gap** (`dev_score - heldout_score`)
   - **Trials to threshold** and **compressed policy bytes**
5. Keep the template revision only if it beats the baseline across multiple tasks **and** compresses cleanly without bloating `AGENTS.md` or `SKILL.md`.
