# Sealed Held-Out Referee (`referee/`)

> **STRICT AGENT BOUNDARY:** Coding agents running Heuristic Learning searches **must never read, inspect, edit, or execute** files in `referee/` during iteration.

## Workflow
1. During search, iterate strictly on `task/adapter.py` (dev split) + `task/golden.json`.
2. When ready to evaluate a final candidate, freeze it:
   ```bash
   uv run hl freeze v1
   ```
3. A human operator or CI job runs the blind referee against the frozen directory:
   ```bash
   uv run python referee/evaluate_heldout.py freeze/v1
   ```
4. The referee verifies every SHA-256 hash in `freeze/v1/manifest.json` before scoring on the held-out split.
