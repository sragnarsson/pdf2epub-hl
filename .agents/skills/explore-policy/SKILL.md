---
name: explore-policy
description: "Use whenever iterating a pure-code policy in policy/current.py from task feedback. Diagnoses shared failures contrastively, enforces the 2-round anti-tuning pause, runs minimal falsifying probes, and compresses rules on every new best."
---

# Exploring Program Policies from Failure (`explore-policy`)

Adapted from Jiayi Weng's Heuristic Learning (`explore-policy`) protocol and wired directly to the `hl` CLI.

## Dual Record Discipline
Always maintain two records:
1. **Execution trace (`ledger/traces/<trial>.jsonl`):** What did `policy/current.py` observe on an input, and what diagnostic reasoning led to its decision?
2. **Experimental ledger (`ledger/trials.jsonl`, `PLAN.md`, `ledger/failed_directions.md`):** What shared failure pattern did you spot across a batch, what did you change, and which minimal probe did you run first?

## Core Loop
1. **Contrastive failure diagnosis (`uv run hl failures`):**
   - Start from replayable shared failures paired with *similar inputs that passed*.
   - Ask: *"Which two cases that should be treated differently is my policy treating identically, and at which step was the distinction erased?"*
   - Separate observed facts, hypotheses, and currently undecidable causes in `PLAN.md`.
2. **Explicit divergence before coding:**
   - Before editing `policy/current.py`, write down the exact execution path of your candidate and name at least one concrete sample where it diverges from the current best.
3. **2-round anti-tuning cap (`uv run hl status`):**
   - After **2 consecutive `--kind tune` rounds** inside the same structure, **STOP**.
   - List the shared assumption implicitly held by all recent candidates in `PLAN.md`.
   - Design one small falsifying probe and state in advance how both outcomes change your next step.
4. **Evidence-backed decisions (`uv run hl diff <A> <B>`):**
   - Prefer small controlled experiments that can flip your next decision.
   - Compare *fixed*, *regressed*, and *persistent* failures on identical inputs. Every keep, merge, edit, or discard must point to concrete sample evidence; log dead ends in `ledger/failed_directions.md`.
5. **Mandatory compression + meta-rule extraction:**
   - Immediately after any **NEW BEST**, run a `--kind compress` pass to delete, simplify, or merge old rules and verify zero regression on both dev and `task/golden.json`.
   - At the end of a milestone, append one task-independent experiment-selection rule (trigger, check, boundary) to `ledger/meta_rules.md`.

## Trigger → Minimal Discriminating Probe

| Trigger Observed | Next Minimal Probe |
| :--- | :--- |
| 3–5 proposals make nearly identical decisions on similar inputs | Pick one input where two rules *should* diverge, trace both, and find where the signal was erased before the decision step. Record unique wins and losses of each. |
| 2 consecutive rounds only re-order/re-weight existing candidates | Count how many failures do not even contain the right answer in the candidate set. Hold decision logic fixed and change feature extraction or candidate generation. |
| Adding an observation hurts score, removing it also hurts score | Hold all other steps fixed and test using that observation at different stages. Separate new-information gain from capacity/noise interference. |
| Combining improvements `A` and `B` makes gains unstable | Run `uv run hl ablate --base base.py a.py b.py ab.py` on identical inputs at exact deployment precision. Keep only mechanisms that retain unique fixes. |
| `OVERFIT WARNING` (`>12%` relative gap) or small-split gain reverses | Pause tuning immediately; replace train-split memorization or brittle thresholds with generalizable physics/intent signals. Use `uv run hl trace <trial> <sample_id>` to inspect mid-episode divergence. |
