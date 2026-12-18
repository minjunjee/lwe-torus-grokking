# RESEARCH_LOG.md — Experiment & Decision Logbook

> Every AI session must append an entry here after completing a sanity test, experiment run, diagnostic fallback, or major code change. Keep entries concise, numeric, and reproducible.

---

## Entry 0 — Project Initialization (Docs, Theory, Configs, Agent Contract)
- **Date:** 2026-12-18 / 2026-12-19
- **Status:** `Phase 0 Complete` (No experiments executed yet)
- **Artifacts Created:**
  - `AGENTS.md`, `CLAUDE.md`, `README.md`, `pyproject.toml`, `.gitignore`
  - `docs/01_research_background.md` through `docs/07_implementation_spec.md`
  - `configs/pillar1_torus_sweep.yaml`, `configs/pillar2_grokking_xai.yaml`
- **Next Action for Incoming GPU Session:**
  1. Verify GPU + CUDA 12.8+ PyTorch (`sm_120` on Blackwell Pro 6000).
  2. Implement `src/lwe_data.py`, `src/cool_solvers.py`, `src/run_pillar1.py`, `tests/test_sanity.py` (Tests 1–3).
  3. Pass unit tests → execute `Exp 1`, `Exp 2`, `Exp 3`.

---

<!-- Template for subsequent entries:

## Entry N — [Experiment / Milestone Name]
- **Date:** YYYY-MM-DD HH:MM
- **Git Commit:** `<short-sha>`
- **Hardware:** e.g., NVIDIA RTX PRO 6000 Blackwell (96GB), Torch X.Y+cu128
- **Command:** `python -m src.run_pillar1 ...`
- **Wall Time / Peak VRAM:** XX min / XX.X GB
- **Key Metrics:**
  | Setting | Baseline (B3) | Proposed (P2) | Proposed (P4) | Notes |
  | :--- | :---: | :---: | :---: | :--- |
  | ... | ... | ... | ... | ... |
- **Interpretation (ref `docs/06_result_interpretation.md`):** Case __ — ...
- **Next Action:** ...

-->
