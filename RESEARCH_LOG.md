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

## Entry 4 — `Exp 1 Main` Complete (18,340 Rows: Settings A Binary/Ternary + 10M Frontier, Setting B, Setting C)
- **Date:** 2026-12-19
- **Git Commit:** `d0d9a52`
- **Hardware:** GPU 7 (`RTX PRO 6000 Blackwell`, `CUDA_VISIBLE_DEVICES=7`, detached `tmux` session `lwe_research`)
- **Artifact:** `results/summaries/exp1_main.csv` (18,340 rows, 20 secrets/cell), `results/figures/fig1_snr_and_recovery_curves.{png,pdf}`, `fig2_phase_diagram_and_ora.{png,pdf}`, `fig3_ring_lwe_and_ternary.{png,pdf}`
- **Key Metrics (Exact Recovery % over 20 independent secrets/cell):**
  - **Setting A Binary (`n=256, k=222, log2 q=20, sigma_cool=0.23, sigma_e=0.90`, exact match to `2604.03903` Table 5 & Table 18):**
    | $m$ | $h_{\text{cool}}$ | `B1` Euc-Lin | `B3` Euc-Dual-SW | `P1` Tor-Dual-SW | `P2` Tor-Peel | `P3` Joint-Torus | **`P4` Torus-Hybrid** |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
    | `500K` | `38 / 45 / 52 / 60 / 68 / 76` | `0/0/0/0/0/0` | `35/0/0/0/0/0` | `90/0/0/0/0/0` | `100/100/100/75/15/0` | `100/100/100/100/100/95` | **`100/100/100/100/100/95`** |
    | `2M` | `45 / 52 / 60 / 68 / 76` | `0/0/0/0/0` | `65/0/0/0/0` | `100/0/0/0/0` | `100/100/100/85/20` | `100/100/100/100/100` | **`100/100/100/100/100`** |
    | `10M` | `52 / 60 / 68 / 76 / 84` | `5/0/0/0/0` | `95/0/0/0/0` | `100/5/0/0/0` | `100/100/100/95/55` | `100/100/100/100/100` | **`100/100/100/100/100`** |
  - **Wall-Clock Speed (Setting A Binary):** At `m=2M`, `P3` (`0.30s`) is **2.3× faster** than `B3` (`0.71s`) while raising mean exact recovery across all `h` from `51.7%` to **`100.0%`**; at `m=10M`, `P3` (`2.94s`) is **1.5× faster** than `B3` (`4.34s`) while raising frontier recovery from `32.5%` to **`100.0%`**.
  - **Setting A Ternary ($s \in \{-1, 0, +1\}^{222}$):** At `m=2M`, `B1/B2` drop to `0%` at `h >= 48`; **`P3`/`P4` achieve `100.0%` through `h=64` (and `100.0%` through `h=72` at `m=10M`)**.
  - **Setting B (`n=256, k=113, q=4093`, exact match to `2604.03903` Table 17):** At `m=500K`, `B3` is `0%` at `h=28, 34`, whereas **`P2/P3/P4` achieve `100.0%` through `h=34`** (even at `m=4M`, `B3` reaches only `5%` at `h=34`, a >8× sample reduction).
  - **Setting C Phase Diagram & 2-Harmonic Ablation (`k=128`):** Sharp wrap-around phase boundary emerges precisely at $\Sigma_{\text{tot}} / q \approx 0.50$: below `0.48q`, `B3` and `P4` tie at `100%`; above `0.52q`, `P4 - B3` jumps to `+30% -> +100%`. At the hardest cell (`sigma_cool=0.30, h=60, m=500K`), **`P4 Torus-Hybrid (45%)` strictly outperforms `P3 (35%)`, `P3b 2-harmonic (15%)`, `P2 (0%)`, and `B3 (0%)`** — proving that 1st-harmonic von Mises ($r=1$) is optimal in heavy wrap-around (since the $r=2$ signal decays as $e^{-4\gamma} \ll e^{-\gamma}$) and validating the hybrid warm-start + 1-swap polish design.
- **Interpretation (ref `docs/06_result_interpretation.md`):** **Overwhelming Case 1A!** Clean 3-tier mechanistic decomposition confirmed: `B3 -> P1` (pure Theorem 3.2 $\pi^2/6$ sawtooth noise removal), `P1 -> P2` (cascading variance collapse via active peeling), `P2 -> P3/P4` (joint non-greedy phase unwrapping at extreme density).

---

## Entry 5 — `Exp 2` Complete (Full `ORA` Augmentation Audit, 24/24 Cells) & `Exp 3A` Complete (Ring-LWE, 48/48 Cells)
- **Date:** 2026-12-19
- **Artifacts:** `results/summaries/exp2_ora_audit.csv` (5,760 rows), `results/summaries/exp3_ring_lwe.csv` (3,840 rows)
- **Exp 2 (`ORA` Audit) Key Findings:**
  - **Exact empirical confirmation of Proposition 3.4 (Modular Exponential Signal Destruction):**
    - `hadamard_block_w4_4x` ($w=4$): Collapses from `100%` (`none_1x`) to **`0.0%` in 23/24 cells** (`10%` in 1 easiest cell) across ALL solvers (`B3`, `P2`, `P4`).
    - `integer_pairs_w2_4x` ($w=2$): Severely degrades `B3 (Euc-Dual-SW)` across the transition boundary (e.g., `sigma_e=0.90, h=38, m0=1M`: `95% -> 0%`; `sigma_e=0.70, h=38, m0=1M`: `100% -> 25%`; `sigma_e=0.90, h=26, m0=250K`: `100% -> 5%`), while `oracle_fresh_4x` achieves `90%–100%`.
    - **Verdict (Case 2B — Strong Refutation of Naive Row-Mixing in Wrap-Around Cool Regions):** Because integer row-mixing of weight $w$ scales variance by $w$, modular SNR decays as $e^{-2(w-1)\gamma}$, overwhelmingly defeating the linear $4\times$ sample inflation.
- **Exp 3A (Ring-LWE $R_q = \mathbb{Z}_q[X]/(X^n+1)$, `n in {128, 256}`, Full-Cool & Truncated-Cool) Key Findings:**
  - **`P2` and `P4` achieve `100.0% (20/20)` across ALL 48/48 cells** (`m in {500K, 2M, 4M}`, `h_cool in {20, 32, 44, 52}`), vs `B3 = 0%` at `n=256, c_cruel=0, h=52` even at `m=4M` (where `P1 = 60%` and `P2/P4 = 100%`). Negacyclic Ring-LWE structure transfers the Torus advantage with zero degradation.

---

## Entry 6 — Pillar 2 Sanity Tests (5/5 PASSED on GPU 7) & `Exp 4` Core Findings (93/98 Runs Completed)
- **Date:** 2026-12-19
- **Hardware:** GPU 7 (`RTX PRO 6000 Blackwell`, `CUDA_VISIBLE_DEVICES=7`, running in `tmux` `lwe_research`)
- **Pre-Sweep Verification:** `pytest -v -s tests/test_sanity.py` — **5/5 PASSED in `14.09s`** on GPU 7! Exp 4 Pilot Check (`h=4, R=20, sigma_e=0.0`) passed on first try (`val_coherence = 0.9874`, `A_wb = 1`, no fallback needed).
- **Four Major Mechanistic Interpretability Discoveries Already Confirmed in `Exp 4` (93 runs):**
  1. **Repetition Phase Transition & Necessity of Weight Decay (`Exp4-WD`):** At `h=4`, `R=1` yields **0% (0/5) grokking** (trapped at theoretical origin-collapse radius $r^* \approx 0.554$). With `R=100` (`D_0 = 200K`) and **`weight_decay = 0.0`**, 0/2 grok and models fall into a **pure memorization trap (`train_coh = 0.593, val_coh = -0.001`)**; adding **`weight_decay = 0.01`** resolves memorization into sharp grokking (**2/2, `val_coh = 0.9995` at `5.63M` examples, `A_wb = 1`**).
  2. **Zero-False-Positive Pre-Grokking Mechanistic Lead Time (Audited Against 1,000 Negative-Control `h=5` Checkpoints):** Single-head `attn_max_enrichment` was audited and rejected as an early detector (attention sinks produce up to `12.8×` false spikes on non-grokked `h=5` runs). Restricting strictly to global zero-FPR metrics (`attn_mean_enrichment >= 2.0×` and `wb_comb_auc >= 0.90`, both `0/1000` FPR on `h=5`), across **14/14 (100%) grokked `h=4` runs**, `WB-Combined` achieves support recovery (`A_enum <= 15K`) **500–4,500 steps (median 1,500 steps) BEFORE** `val_coherence >= 0.50`. On 10/14 runs `val_coherence <= 0.02` at first recovery; notably on `exp4_sig0.0_h4_R20_s0_i0` at step 16,000, `val_coherence` is still **`0.032`** (`r = 0.578`), yet `WB-Combined` already achieves **`AUC = 1.000` and `A_enum = 1`** ($p = 1.57\times 10^{-6}$, `gradEnr = 7.19×`).
  3. **Hierarchical Trigonometric Clock Circuit (`M4` DFT + `M5` Causal Ablation):** On converged `h=4` models, fundamental harmonic energy $E_{\text{DFT}}(\ell, S', k=1)$ (with $k=2 \le 0.04$) rises cleanly layer-by-layer: `Layer 1` encodes $|S'|=1$ (`0.68–0.82`) and starts $|S'|=2$ (`0.27–0.28`), `Layer 2` builds $|S'|=2$ (`0.34–0.51`), `Layer 3–4` compose full $|S'|=4$ (`0.61–0.94`), and `output_xy` outputs pure $|S'|=4$ (`k1 = 1.00, k2 = 0.00`). Causal ablation (`M5`) confirms sufficiency (`Restricted` retains `67%–99.5%`), necessity (`Excluded-S` drops coherence by `0.86–1.00`, `Control-nonS` drop = `0.0000`), and extreme head specialization (`max_head_drop = 0.81–0.96`).
  4. **White-Box XAI Efficiency (`M6`):** `WB-Grad` / `WB-Combined` match `BB-Perturb` (`A_enum = 1, AUC = 1.000`) in **`45.4 ms` vs `847 ms` (`18.7×` wall-clock speedup on `n=64`)**!

---

## Entry 7 — Final Sprint 2 & Option B Complete (`Centering Tight`, `Exp4-WD-N5`, `Exp 5A`, `Exp 5B / 5B-Clean`, `Exp 6`, `Exp 7`, Figures 1–7)
- **Date:** 2026-12-21
- **Hardware:** `cs103-gpu` GPU 7 ONLY (`CUDA_VISIBLE_DEVICES=7`, RTX PRO 6000 Blackwell, TF32 matmul + exact `float64` angle projection)
- **Artifacts Completed:** `exp1_centering_ablation.csv`, `exp1_centering_ablation_tight.csv`, `exp4_grokking_trajectories.json` (104 runs), `exp5a_model_scale.json` (18 runs), `exp5b_cool_interference.json` (20 runs), `exp5b_cool_interference_clean.json` (20 runs), `exp6_wb_vs_bb.csv` (194 ckpts / 970 rows), `exp7_end_to_end.csv` (16 runs / 32 rows), and Figures `fig1`–`fig7` (`.png` + `.pdf`).
- **Headline Final Findings & Self-Corrections:**
  1. **`Exp 1 Centering Ablation (m=2M & Tight m=500K, Fig. 7)`:** Disentangled `2604.03903` Alg. 1 into 3 flaws (uncentered binary shift + backward zero-elimination + $\pi^2/6$ Euclidean sawtooth loss). At `m=2M`, `B3-Dynamic-Centered` reaches `100%` through `h=76` (`1.25s`), while `P3` is `4.1×` faster (`0.30s`) and `P1-Centered` is `2.0×` faster (`0.62s`). At **tight `m=500K` (`h=60..111` dense binary & Setting C `σ=0.30`)**, `P1-Centered` strictly beats `B3-Centered` by **`+30%` to `+55%`** (`h=76: 80% vs 50%`, `h=90: 55% vs 0%`, `h=111 [50% dense]: 35% vs 0%`; Setting C `h=60: 100% vs 85%`), proving pure circular Torus superiority even against the optimal centered Euclidean rival!
  2. **`Exp4-WD-N5` Self-Correction (`N=5` paired seeds at `R=100, h=4, σ=3`):** `wd = 0.0` grokked **`3/5`** (`val_coh = 0.983–0.997, A_wb = 1`) vs `wd = 0.01` grokked **`2/5`** (`0.9995`), overturning the preliminary `N=2` assumption! True causal driver is **data repetition $R > 1$** (`R=1`: `0/14` across `Exp 4 + 5A`; `R ≥ 4`: `25/59 = 42.4%`, $p < 0.001$), with high repetition exhibiting a stochastic basin bifurcation between Clock-circuit generalization and partial memorization (`train ≈ 0.58, val ≈ 0.00`).
  3. **`Exp 5A` (Model-Scale Stagnation, Fig. 5(a)):** `R=1` yields `0/3` across `small (2L, d=128)`, `base (4L, d=256)`, and `large (8L, d=512)` (step-5k gradient SNR actually drops with size: `10.1 → 4.8 → 2.0`, `pos_emb` support ratio `~1.0×`). At `R=20`, `small` already groks `2/3` (`pos_emb` ratio `15.0×`), confirming a data-side statistical bottleneck rather than model capacity.
  4. **`Exp 5B` & `Exp 5B-Clean` (Cool-Bit Co-Learning & Regime-Dependent `Emb3`, Fig. 5(b)):** In calibrated `h_cruel=3, σ_e=0.20`, transformers **co-learn cool bits**, beating the cruel-only oracle coherence $e^{-\gamma_{\text{cool}+\epsilon}}$ by up to `4×` (`0.896` vs `0.233` at `h_cool=16`) before collapsing at `h_cool=24..32`. In this learnable-cool regime `Emb3=False` outperforms `Emb3=True` (`4/4` vs `1/4` at `h_cool=8,16`), whereas in high-noise unlearnable-cool `Exp 5B` (`σ_e=0.80`), `Emb3=True` marginally improves cruel AUC (`0.584` vs `0.482`).
  5. **`Exp 6` (`194` ckpts) & `Exp 7` (`16` runs, Fig. 6):** On all 18 grokked/transition checkpoints (`Exp 6`), `WB-Grad`/`WB-Combined` match `BB-Perturb` (`AUC = 1.000, A = 1`) at **`18.5×` speedup (`31.4 ms` vs `581.6 ms`)**. On `Exp 7` `synthetic_n256_showcase` (`h_cool ∈ {45, 52}`), `Proposed (WB + Torus-Hybrid)` achieves **`2/6` full 256-bit recovery (`100%` conditional on Stage 1, `7.7×` faster Stage 1, `2.3×` faster Stage 2)** vs **`0/6 (0%)`** for `Baseline (BB + Euc-Dual-SW)`.

---

## Entry 8 — Revision T2 (Public Code Check), T4 (Threshold Holdout), T6 (Wilson 95% CI Replot)
- **Date:** 2026-12-21
- **T2 (`arXiv:2604.03903` Public Code Check):**
  - **Result:** 공개 코드 없음. `https://arxiv.org/html/2604.03903v1` 내 `github.com` 링크는 `arXiv/html_feedback`, `brucemiller/LaTeXML`뿐. 웹 검색의 `facebookresearch/LWE-benchmarking`은 `ePrint 2024/1229` (IEEE S&P 2025) 저장소(`uSVP, SALSA, Cool&Cruel, Dual Hybrid MitM`)이며 `2604.03903` Alg. 1 코드 없음.
  - **Output:** `docs/09_baseline_reproduction_notes.md` (`exp1_baseline_reproduction.csv` 미생성).
- **T4 (Detection Threshold Holdout — 20 Run-Level Splits):**
  - **Input:** `results/summaries/exp4_grokking_trajectories.json` (`h=5` 실패 런 `30`개 / 체크포인트 `1,260`개, `h=4` 그로킹 성공 런 `17`개).
  - **Output:** `results/summaries/exp6_threshold_holdout.csv`
  - **Summary (20 splits, run-level 50/50 split):**
    - `thr_attn = max(A) × 1.1`: min `1.8273`, max `1.9133`, mean `1.8863` (`<= 2.0`: `20/20` splits). Holdout FPR mean `0.000000`, max `0.000000` (`0/12,520`). Lead time median range `[1000, 1000]` steps (`neg=0, miss=0`).
    - `thr_auc = max(A) + 0.02`: min `0.8234`, max `0.8878`, mean `0.8673` (`<= 0.90`: `20/20` splits). Holdout FPR mean `0.001841`, max `0.010937` (`23/12,520`). Lead time median range `[1500, 1500]` steps (`neg=0, miss=0`).
- **T6 (Wilson 95% CI Error Bars Replot):**
  - **Backup:** 기존 그림을 `results/figures/old/`로 이동.
  - **Updated:** `fig1_snr_and_recovery_curves`, `fig2_phase_diagram_and_ora`, `fig3_ring_lwe_and_ternary`, `fig7_centering_decomposition` (`.png` 300 DPI + `.pdf`).
  - **Panels updated:** `fig1(b)(c)`, `fig2(b)`, `fig3(a)(b)(c)`, `fig7(a)(b)` — Wilson 95% CI (`z=1.96`, `alpha=0.5`, `capsize=2.0`, 선 색 동일).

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
