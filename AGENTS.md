# AGENTS.md — Academic Research Session Contract

> Read this file **first** upon cloning `lwe-torus-grokking`. It defines the academic scope, current project status, mandatory engineering invariants, execution order, and scientific decision rules so any cold-start AI session can immediately implement and execute the 96-hour research plan cleanly.

---

## 0. Academic & Defensive Research Scope

- **Research Domain:** Directional statistics (circular/torus regression on $\mathbb{T} = \mathbb{R}/q\mathbb{Z}$), defensive post-quantum cryptography (PQC) hardness-margin benchmarking (following Meta FAIR / Duke `arXiv:2604.03903`), and mechanistic interpretability of grokking in modular-arithmetic transformers (following Nanda et al. ICLR 2023 and Zhong et al. NeurIPS 2023).
- **Synthetic Benchmark Boundary:** All experiments run **exclusively on synthetic, reduced-scale mathematical toy benchmarks ($n \in \{32, 64, 128, 256\}$, sparse binary/ternary vectors)** generated locally via `torch.randn` / `torch.randint`. No deployed cryptographic system, production implementation, network data, or NIST-compliant security level is targeted.
- **Defensive Purpose:** Quantify exact mathematical hardness boundaries of sparse-secret LWE parameter regimes to inform conservative parameter choices for FHE and PQC standards, and explain neural grokking circuits under data repetition.

---

## 1. Current Project Status (Update This Block After Each Milestone)

- **Current Phase:** `Phase 1 (Pillar 1) 100% COMPLETE + Phase 2 (Pillar 2) Exp 4 Core Complete / Sprint 2 Running on GPU 7`
- **Implemented & Verified:**
  - Pillar 1: `src/lwe_data.py`, `src/cool_solvers.py`, `src/run_pillar1.py`, `src/run_exp3b_bkz.py`, `src/run_exp1_centering_ablation.py`
  - Pillar 2: `src/transformer_lwe.py`, `src/grokking_probes.py`, `src/run_pillar2.py`
  - Visualization & Tests: `src/plot_figures.py`, `tests/test_sanity.py` (**5/5 PASSED on GPU 7 in 14.09s**), `scripts/run_overnight_tmux.sh`
  - Documentation & Audit: `docs/01`–`08` (including `docs/08_experimental_findings_and_audit.md`), `RESEARCH_LOG.md`
- **Completed & Committed Artifacts:**
  - `results/summaries/exp1_main.csv` (18,340 rows — Settings A Binary/Ternary + 10M Frontier, Setting B, Setting C + 2-Harmonic Ablation)
  - `results/summaries/exp1_unknown_h.csv` (240 rows — parameter-free unknown-$h$ recovery)
  - `results/summaries/exp2_ora_audit.csv` (5,760 rows — full 24-cell ORA augmentation audit)
  - `results/summaries/exp3_ring_lwe.csv` (3,840 rows — 48-cell Ring-LWE benchmark)
  - `results/summaries/exp3_real_bkz.csv` (1,560 rows — real `fpylll` BKZ-20 cross-validation, 200,800 samples)
  - `results/figures/fig1`–`fig4` (`.png` 300 DPI + `.pdf` vector)
- **Active Remote Pipeline (`cs103-gpu`, detached `tmux` `lwe_research`, `CUDA_VISIBLE_DEVICES=7` ONLY):**
  - Sprint 2: `exp1_centering_ablation` → remaining `Exp 4` → `exp4_wd_n5` (`N=5` paired WD ablation) → `Exp 5A` → `Exp 5B` → `Exp 6` → `Exp 7` → `fig1`–`fig6`
- **Hardware Used:** `cs103-gpu` **GPU 7 ONLY** (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `sm_120`, 96 GB ECC GDDR7, `torch==2.11.0+cu128`, `fpylll==0.6.4`).

---

## 2. Mandatory Startup Reading Order (First 5 Minutes)

1. `AGENTS.md` (this file)
2. `docs/07_implementation_spec.md` — **Exact non-negotiable code contracts, `2604.03903` Alg. 1 verbatim, custom Transformer hook spec, `attempts A` ranking formula, `M1`–`M6` formulas, `tests/test_sanity.py` exact pass criteria, output schemas**
3. `docs/05_experimental_protocol.md` — Exp 1–7 grids, CLI flags, 96-hour timeline
4. `docs/06_result_interpretation.md` — How to diagnose & interpret every possible empirical outcome
5. `configs/pillar1_torus_sweep.yaml` & `configs/pillar2_grokking_xai.yaml`
6. *(For math background / paper writing)* `docs/01`–`04`

---

## 3. Ten Non-Negotiable Engineering Rules

1. **Exact Baseline Fidelity:** Implement `2604.03903` Algorithm 1 (`euclidean_stepwise` and `euclidean_dual_stepwise`) **verbatim** per `docs/07_implementation_spec.md` §1. Never weaken the baseline.
2. **Float64 Phase Centering Guardrail (Pillar 1):** Never compute `2 * pi * b / q` directly on large raw integers in `float32`. Always center `b` into `[-q // 2, q // 2)` in `int64`, multiply by `2.0 * math.pi / q` in **`float64`**, then cast to `float32` for GPU matrix kernels.
3. **Zero OOM Screening Rule (Pillar 1):** Never materialize full `(m, k)` `cos(theta - phi)` tensors for `m >= 2M`. Always screen candidates via `O(mk)` matrix-vector product `A.T @ sin(theta)`, and compute exact `cos()` coherence gain $\Delta\bar{R}$ only on the top `K_cand = 16` columns in chunks.
4. **Blackwell FP64 1:64 Constraint:** Keep all neural training and large GPU optimizations in **pure `float32`** (125 TFLOPS on Blackwell Pro 6000; avoids BF16 angle precision loss AND avoids slow 1:64 FP64). Use `float64` only for lightweight angle precomputation and small `k x k` ($k \le 222$) linear solves (`torch.linalg.lstsq` / `solve`).
5. **Custom Transformer Block Mandatory (Pillar 2):** **DO NOT use `torch.nn.TransformerEncoder` / `TransformerEncoderLayer`.** PyTorch's built-in SDPA/FlashAttention path hides per-head attention weights `P^{(l, h)}` needed for `M2` and head ablation `M5`. Implement the custom `LWETransformerEncoder` exactly as specified in `docs/07_implementation_spec.md` §3.
6. **Mandatory Unit-Test Gate Before Any Sweep:** Before running Exp 1–7, implement and pass **100% of `pytest tests/test_sanity.py`** (all 5 tests in `docs/07_implementation_spec.md` §6, including empirical verification of Theorem 3.2's $\pi^2/6 \approx 1.645\times$ SNR ratio and $h=3$ noiseless convergence!).
7. **Zero Cherry-Picking / Full Seed Reporting:** Run every seed in the YAML configs (`20` sparse vectors/cell for Pillar 1; `3 vectors x 2 init seeds` for Pillar 2). Report exact estimation counts (`X/20`), means, and standard deviations across all runs.
8. **Log Every Completed Run in `RESEARCH_LOG.md`:** Immediately after each experiment finishes, append the exact command, git hash, hardware used, runtime, key summary table, and diagnostic verdict (referencing Case codes from `docs/06_result_interpretation.md`).
9. **Graceful Optional Dependencies:** `fpylll` (used ONLY in `Exp 3B`) can be tricky to build on some Linux images. If `fpylll` is unavailable or fails to install within 10 minutes, skip `Exp 3B` cleanly, note it in `RESEARCH_LOG.md`, and do **NOT** stall Pillar 1 or Pillar 2.
10. **Git Hygiene:** Commit clean code (`src/`, `tests/`), small summary CSVs/JSONs (`results/summaries/`), publication figures (`results/figures/`), and `RESEARCH_LOG.md`. **Never commit** `.pt` checkpoints, `.npy`/`.npz` raw tensors, or multi-MB raw logs (already ignored in `.gitignore`).

---

## 4. Exact Execution Order (96-Hour Research Workflow)

Execute strictly in this order to guarantee Pillar 1 results on Day 1 and Pillar 2 results on Day 2:

1. **Environment Setup (15 min):**
   - Check GPU (`nvidia-smi`) and install PyTorch matching GPU architecture (on Blackwell `sm_120`, use CUDA 12.8+ `cu128` wheels — see `README.md` §4).
   - Verify `python -c "import torch; x=torch.randn(1024,1024,device='cuda'); print((x@x).norm())"` succeeds with zero `no kernel image` errors.
2. **Implement Pillar 1 + Sanity Gate (Hours 0–4):**
   - Implement `src/lwe_data.py`, `src/cool_solvers.py`, `src/run_pillar1.py`, and Tests 1–3 of `tests/test_sanity.py`.
   - Run `pytest tests/test_sanity.py -k "not transformer"` → must pass 100%.
3. **Run Pillar 1 Experiments (Hours 4–14):**
   - `Exp 1` (`exp1_main` + `exp1_unknown_h`) → verify against `docs/06_result_interpretation.md` §6.1 immediately!
   - `Exp 2` (`exp2_ora_audit`) + `Exp 3A` (`exp3_ring_lwe`) (+ `Exp 3B` if `fpylll` is available).
   - Commit Pillar 1 code + summary CSVs + `RESEARCH_LOG.md` update.
4. **Implement Pillar 2 + Sanity Gate (Hours 14–20):**
   - Implement `src/transformer_lwe.py`, `src/grokking_probes.py`, `src/run_pillar2.py`, and Tests 4–5 of `tests/test_sanity.py`.
   - Run full `pytest tests/test_sanity.py` → must pass 100%.
5. **Run Pillar 2 Experiments (Hours 20–44):**
   - Run `Exp 4` first on `h=3, 4` across `R in [1, 4, 10, 20, 50, 100]`.
   - **Diagnostic Fallback Rule:** If `h=4, R=20` stays stuck at mean radius $\bar{r} \approx 0.549$ after 10M seen examples, **PAUSE full Exp 4** and run the 30-minute diagnostic mini-grid in `docs/07_implementation_spec.md` §7 (`batch_size in {256, 1024}`, `lr in {1e-4, 3e-4, 5e-4}`, `wd in {0.0, 1e-2}`, `norm_first in {True, False}`) to lock the cleanest grokking recipe before sweeping all seeds!
   - Run `Exp 5A`, `Exp 5B`, `Exp 6`, and `Exp 7`.
   - Commit Pillar 2 code + summary CSVs/JSONs + `RESEARCH_LOG.md` update.
6. **Figures & Paper Draft (Hours 44–96):**
   - Implement `src/plot_figures.py` to generate all 6 publication figures defined in `docs/07_implementation_spec.md` §8.
   - Select the honest storyline from `docs/06_result_interpretation.md` §6.3 and draft the paper/report directly from frozen `results/summaries/`.
