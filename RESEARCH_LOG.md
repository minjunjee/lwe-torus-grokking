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

## Entry 1 — Remote Blackwell GPU 7 Setup, Pillar 1 Verification (Tests 1–3), & 10M Frontier Pilot
- **Date:** 2026-12-19
- **Git Commit:** `284810f`
- **Hardware:** `cs103-gpu` (`CUDA_VISIBLE_DEVICES=7`, NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB ECC GDDR7, `sm_120`), Python 3.12.14, `torch==2.11.0+cu128`
- **Commands:**
  - `CUDA_VISIBLE_DEVICES=7 PYTHONPATH=. .venv/bin/pytest -v -s tests/test_sanity.py`
  - 10M frontier benchmark (`k=222, log2 q=20, m=10,000,000, h_cool in {60, 68}`)
- **Key Metrics:**
  - **Tests 1–3:** 3/3 PASSED in `2.19s` on GPU 7 (`test_4_transformer_hooks` also PASSED on CPU in `3.31s`, converged random-target `mean_r = 0.5812` vs theory `0.549`).
  - **Theorem 3.1 & 3.2 Empirical Verification:**
    - `[h=15, gamma=2.64]`: OLS `0.14624` vs theory `0.14301` (`2.27%`); SNR ratio `1.4615` vs finite-$\gamma$ theory `1.5019` (`2.69%`).
    - `[h=32, gamma=4.12]`: OLS `0.03361` vs theory `0.03259` (`3.15%`); SNR ratio `1.5644` vs finite-$\gamma$ theory `1.6123` (`2.97%`, asymptotic $\pi^2/6 = 1.6449$).
  - **10M Frontier Pilot (`m = 10,000,000`, Peak VRAM `16.98 GB`):**
    - `h_cool = 60`: `B3` err=4 (`6.57s`), `P1` err=2 (`2.06s`), **`P2` / `P3` / `P4` ALL err=0 (`2.87–4.26s`, `R_bar = 0.26376`)**.
    - `h_cool = 68`: `B3` err=90 (`7.21s`, collapse), `P1` err=28 (`2.29s`), **`P2` / `P3` / `P4` ALL err=0 (`2.94–4.64s`, `R_bar = 0.26354`)**.

---

## Entry 2 — `Exp 1 (Unknown-h)`: Parameter-Free Circular-Coherence Stopping Criterion
- **Date:** 2026-12-19
- **Git Commit:** `859b56e`
- **Hardware:** GPU 7 (`RTX PRO 6000 Blackwell`)
- **Command:** `CUDA_VISIBLE_DEVICES=7 PYTHONPATH=. .venv/bin/python -m src.run_pillar1 --config configs/pillar1_torus_sweep.yaml --exp exp1_unknown_h --device cuda:0`
- **Wall Time:** `59s` (240 rows, 20 secrets/cell, saved to `results/summaries/exp1_unknown_h.csv`)
- **Key Metrics (20 secrets/cell, exact $h_{\text{cool}}$ NOT provided to solver):**
  | $m$ | $h_{\text{true}}$ | `P2 (zero_threshold: ΔR̄ ≤ 0)` Exact% / $h_{\text{est}}$ / Time | `P2 (bonferroni_stat)` Exact% / $h_{\text{est}}$ |
  | :---: | :---: | :---: | :---: |
  | `1,000,000` | `26` | **100% (20/20)** / `26.0` / `0.11s` | 100% / `26.0` |
  | `1,000,000` | `38` | **100% (20/20)** / `38.0` / `0.14s` | 0% / `0.0` |
  | `1,000,000` | `52` | **100% (20/20)** / `52.0` / `0.18s` | 0% / `0.0` |
  | `4,000,000` | `26` | **100% (20/20)** / `26.0` / `0.39s` | 100% / `26.0` |
  | `4,000,000` | `38` | **100% (20/20)** / `38.0` / `0.52s` | 55% / `21.0` |
  | `4,000,000` | `52` | **100% (20/20)** / `52.0` / `0.67s` | 0% / `0.0` |
- **Key Scientific Finding (Self-Calibrating Stopping Asymmetry):**
  - Why does `zero_threshold` (`ΔR̄ ≤ 0`) achieve `120/120` exact support & cardinality estimation without false positives, whereas `bonferroni_stat` aborts prematurely at `h_true >= 38`?
  - At step 0 (`h = 52`), true gain $\Delta \bar{R} \approx \delta e^{-\gamma} \approx +2\times 10^{-4}$ is 10× smaller than the global Bonferroni threshold $\sqrt{\ln(222)/m} \approx 2.3\times 10^{-3}$, so Bonferroni aborts before peeling starts. Once peeling completes all $h$ bits, $\bar{R} \approx e^{-\gamma_\epsilon} \approx 0.264$, so adding any spurious bit causes a massive negative drop $\Delta \bar{R} \approx -(1-e^{-\delta})\bar{R} \approx -0.022 \ll -\sqrt{\ln k / m}$, creating an asymmetric self-calibrating wall at exact $h_{\text{true}}$.

---

## Entry 3 — `Exp 3B`: Real `fpylll` BKZ-20 Lattice-Reduction Cross-Validation
- **Date:** 2026-12-19
- **Git Commit:** `80b5c69`
- **Hardware:** `cs103-gpu` 48 CPU cores (`CUDA_VISIBLE_DEVICES=""`), `fpylll==0.6.4` (`GSO.Mat(..., float_type="ld", flags=GSO.ROW_EXPO)`, `BKZReduction`, `block_size=20, max_loops=2`)
- **Command:** `CUDA_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python -m src.run_exp3b_bkz --workers 48 --num-secrets 20 --device cpu`
- **Wall Time:** `~10.5 min` (1,560 rows, 200,800 authentic BKZ-20 reduced LWE samples across `n=80` & `n=96`, saved to `results/summaries/exp3_real_bkz.csv`)
- **Key Metrics (Exact Recovery % across 20 seeds/cell on REAL correlated BKZ-20 bases):**
  | Real BKZ-20 Benchmark | $h_{\text{cool}}$ | `B1` Euc-Lin | `B3` Euc-Dual-SW | `P1` Tor-Dual-SW | `P2` Tor-Peel | `P3` Joint-Torus | **`P4` Torus-Hybrid** | Empirical SNR Ratio |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `n=80, q=16381` (`k=74, m=100K`) | `14` | 95% | 100% | 100% | 100% | 100% | **100%** | `1.552` |
  | `n=80, q=16381` (`k=74, m=100K`) | `18` | 20% | 55% | 65% | **100%** | **100%** | **100%** | `1.615` |
  | `n=80, q=16381` (`k=74, m=100K`) | `22` | 0% | 5% | 5% | **100%** | **100%** | **100%** | `1.526` |
  | `n=80, q=16381` (`k=74, m=100K`) | `26` | 0% | 0% | 0% | 85% | **100%** | **100%** | `1.741` |
  | `n=80, q=16381` (`k=74, m=100K`) | `30` | 0% | 0% | 0% | 80% | **100%** | **100%** | — |
  | `n=80, q=16381` (`k=74, m=100K`) | `34` | 0% | 0% | 0% | 25% | **100%** | **100%** | — |
  | `n=96, q=65521` (`k=84, m=100.8K`) | `16` | 70% | 90% | 95% | **100%** | **100%** | **100%** | `1.592` |
  | `n=96, q=65521` (`k=84, m=100.8K`) | `20` | 20% | 35% | 55% | **100%** | **100%** | **100%** | `1.697` |
  | `n=96, q=65521` (`k=84, m=100.8K`) | `24` | 5% | 5% | 5% | **100%** | **100%** | **100%** | `1.680` |
  | `n=96, q=65521` (`k=84, m=100.8K`) | `28` | 0% | 0% | 0% | 95% | **100%** | **100%** | `1.836` |
  | `n=96, q=65521` (`k=84, m=100.8K`) | `32` | 0% | 0% | 0% | 65% | **100%** | **100%** | `1.458` |
- **Interpretation (ref `docs/06_result_interpretation.md`):** **Strong Case 1A + Non-Greedy Advantage Verified on Real BKZ-20!** Theorem 3.2 SNR gains (`1.55–1.70`) and the full Torus recovery advantage transfer without degradation to correlated, non-Gaussian, heavy-tailed real `fpylll` BKZ-20 lattice bases. Moreover, at extreme wrap-around densities (`h=34/74` and `h=32/84`), greedy `P2` degrades (`25%`/`65%`) while joint torus optimization (`P3`/`P4`) maintains **`100%` (20/20) exact recovery**!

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
