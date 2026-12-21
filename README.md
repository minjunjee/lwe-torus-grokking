# LWE Torus Regression & Repetition Grokking XAI

> **Torus-Geometry Sparse Linear Estimation and Mechanistic Grokking Analysis of Data Repetition in Sparse-Secret LWE Benchmarks**
>
> Reference literature: Alfarano, Saxena, Wenger, Charton, & Lauter (Meta FAIR / Duke, April 2026), `arXiv:2604.03903` (benchmarking hardness margins of sparse-secret LWE variants using transformers and stepwise regression).

> **Academic & Defensive Research Scope:**
> This repository is strictly a **pure academic & defensive post-quantum cryptography (PQC) hardness-evaluation and ML interpretability study**. All experiments operate exclusively on **synthetic, reduced-scale mathematical benchmarks ($n \in \{32, 64, 128, 256\}$, sparse toy vectors)** — far below production NIST ML-KEM / ML-DSA / FHE deployment parameters. No real systems, software implementations, network traffic, or production keys are targeted. The sole goal is to rigorously characterize mathematical hardness boundaries of sparse-secret LWE variants (informing conservative parameter selection in FHE and PQC) and to advance mechanistic interpretability of modular-arithmetic transformers (extending Nanda et al. ICLR 2023 and Zhong et al. NeurIPS 2023).

---

## 1. Headline Experimental Findings (Verified on NVIDIA RTX PRO 6000 Blackwell)

Full tables, proofs, statistical audits, and Reviewer-#2 self-critiques are documented in **[docs/08_experimental_findings_and_audit.md](docs/08_experimental_findings_and_audit.md)** and **[RESEARCH_LOG.md](RESEARCH_LOG.md)**.

### Pillar 1 — Torus-Geometry ($\mathbb{T} = \mathbb{R}/q\mathbb{Z}$) Cool-Region Sparse Estimation (**100% Complete**)

1. **Exact Verification of Theorems 3.1 & 3.2 (Finite-$\gamma$ + Asymptotic $\pi^2/6 \approx 1.6449\times$ SNR Advantage):** Empirical GPU step-0 SNR ratios ($\mathrm{SNR}_{\text{VM}} / \mathrm{SNR}_{\text{Euc}}$) track our closed-form finite-$\gamma$ sawtooth-Fourier formula to within `< 3%` across the entire wrap-around spectrum ([Figure 1](results/figures/fig1_snr_and_recovery_curves.png)).
2. **Massive Recovery-Frontier & Sample-Efficiency Gains (Setting A/B/C, Binary & Ternary):**
   - On `n=256, k=222, log2 q=20` (`2604.03903` Table 5 & Table 18 benchmark, 20 secrets/cell): Euclidean Dual Stepwise (`B3`, prior SOTA) drops to `0%` at $h_{\text{cool}} \ge 52$ ($m=2\text{M}$) and $h_{\text{cool}} \ge 60$ ($m=10\text{M}$). Our proposed **`P3 (Joint-Torus)` & `P4 (Torus-Hybrid)`** achieve **`100% (20/20)` through $h_{\text{cool}} = 76$ at $m=2\text{M}$**, **`95%` at $h_{\text{cool}}=76$ with only $m=500\text{K}$**, and **`100%` through $h_{\text{cool}}=84$ at $m=10\text{M}$** while running `1.5×–2.3×` faster than `B3`.
   - **Zero-Mean Ternary ($s \in \{-1, 0, +1\}^{222}$, where binary mean-centering is mathematically impossible):** Euclidean baselines drop to `0%` at $h_{\text{cool}} \ge 48$ ($m=2\text{M}$), whereas **`P3/P4` achieve `100%` through $h_{\text{cool}} = 64$ ($m=2\text{M}$) and $h_{\text{cool}} = 72$ ($m=10\text{M}$)**, and strictly beat greedy `P2` (`95%` vs `15%` at $h=64, m=1\text{M}$).
   - **Binary Centering Disentanglement (`exp1_centering_ablation{,_tight}.csv`, [Figure 7](results/figures/fig7_centering_decomposition.png)):** Decomposes `2604.03903` Alg. 1 into 3 flaws (uncentered binary shift + backward zero-elimination + $\pi^2/6$ Euclidean sawtooth noise). Even against an optimal dynamically mean-centered Euclidean solver (`B3-Centered`), circular Von Mises scoring (`P1-Centered`) wins by **`+30%` to `+55%`** at tight `m=500K` (`h=76: 80% vs 50%`, `h=90: 55% vs 0%`, `h=111 [50% dense]: 35% vs 0%`) at `2×` lower latency (`P3` runs `4.1×` faster at `m=2M`).
3. **Parameter-Free Unknown-$h$ Estimation (`exp1_unknown_h.csv`):** Without being given $h_{\text{cool}}$, `P2` with the natural stopping rule $\Delta\bar{R} \le 0$ achieves **`120/120 (100%)`** exact support and cardinality estimation ($h_{\text{est}} = h_{\text{true}}$ for $h \in \{26, 38, 52\}$), driven by a provable **self-calibrating stopping asymmetry**.
4. **Refutation of Integer Row-Mixing (`ORA`) in Wrap-Around Cool Regimes (`exp2_ora_audit.csv`, Proposition 3.4):** Across 24 cells (5,760 runs), 4-row Walsh–Hadamard mixing (`w=4`) collapses recovery from `100% → 0%` in 23/24 cells across all solvers, and pairwise mixing (`w=2`) degrades `B3` from `95% → 0%` at $h=38, \sigma_\epsilon = 0.90$, empirically confirming exponential $e^{-2(w-1)\gamma}$ modular SNR destruction ([Figure 2](results/figures/fig2_phase_diagram_and_ora.png)).
5. **Generalization to Algebraic Ring-LWE & Real `fpylll` BKZ-20 Bases (`exp3_ring_lwe.csv`, `exp3_real_bkz.csv`):**
   - **Ring-LWE** ($R_q = \mathbb{Z}_q[X]/(X^n+1)$, $n \in \{128, 256\}$): `P2` and `P4` achieve **`100% (20/20)` across all 48/48 cells**.
   - **Real `fpylll` BKZ-20 Lattice Reduction** (`200,800` authentic reduced vectors across $n=80, 96$): `B3` collapses to `5% → 0%` at $h \ge 22$ and greedy `P2` degrades to `25%–65%` at $h=32\text{–}34$, while **`P3` and `P4` sustain `100% (20/20)` across every single cell** ([Figure 3](results/figures/fig3_ring_lwe_and_ternary.png)).

### Pillar 2 — Mechanistic Interpretability of Repetition Grokking & White-Box Attribution (**100% Complete**)

1. **Repetition Phase Transition & Stochastic Basin Bifurcation (`Exp 4` + `Exp4-WD-N5`, 104 runs):** At $n=64, h=4$, online training (`R=1`) yields `0/14 (0%)` grokking across all model scales (`Exp 4 + 5A`), whereas `R ≥ 4` groks cleanly (`25/59 = 42.4%`, $p < 0.001$). Expanding `R=100` Weight-Decay ablation to $N=5$ paired seeds shows `wd = 0.0` groks **`3/5`** (`val_coh = 0.983–0.997`) vs `wd = 0.01` groks **`2/5`** (`0.9995`), proving weight decay is **not** strictly necessary and exposing a chaotic bifurcation between Clock-circuit generalization and partial memorization (`train ≈ 0.58, val ≈ 0.00`).
2. **Hierarchical Trigonometric "Clock Circuit" (`M4` DFT + `M5` Ablation, [Figure 4](results/figures/fig4_grokking_3phase_microscope.png)):** Converged `h=4` models exhibit a clean diagonal layer-by-layer composition of fundamental harmonic $k=1$ energy (`Layer 1: |S'|=1 [0.75]` → `Layer 2: |S'|=2 [0.26]` → `Layer 3–4: |S'|=3,4 [0.43→0.94]` → `output_xy: |S'|=4 [1.00], k2=0.00`). Mean M5 ablations confirm sufficiency (`Restricted = 0.88` vs `Full = 0.96`), necessity (`Excluded-S = 0.00`, `Control-nonS = 0.96`), and head specialization (`Top-Head Ablated = 0.15`).
3. **Resolving `2604.03903` Mysteries #2 & #3 (`Exp 5A` & `Exp 5B-Clean`, [Figure 5](results/figures/fig5_mysteries_and_ablation.png)):**
   - *Model-Scale Stagnation (`Exp 5A`):* Scaling `small (2L, d=128)` → `large (8L, d=512)` (~32× params) yields `0/3` at `R=1` (step-5k gradient SNR drops `10.1 → 2.0`, `pos_emb` support ratio `~1.0×`), while `small` already groks `2/3` at `R=20` (`pos_emb` ratio `15.0×`).
   - *Cool-Bit Co-Learning & Regime-Dependent `Emb3` (`Exp 5B-Clean`):* Dialing `h_cool = 0 → 32` (`h_cruel=3, σ_e=0.20`) shows transformers co-learning cool bits to beat the cruel-only oracle coherence by up to `4×` (`0.896` vs `0.233` at `h_cool=16`) before hitting the interference cliff at `h_cool = 24..32`, with `Emb3=False` aiding learnable cool co-learning (`4/4` vs `1/4`) and `Emb3=True` slightly helping unlearnable high-noise cool separation (`0.584` vs `0.482`).
4. **Zero-FP Pre-Grokking Detection, `18.5×` White-Box Speedup (`Exp 6`), & End-to-End Pipeline (`Exp 7`, [Figure 6](results/figures/fig6_wb_vs_bb_and_e2e.png)):** Global `WB-Combined` (`0/1000` FPR on `h=5`) recovers the exact support **500–4,500 steps before `val_coherence ≥ 0.50`** (`A_enum = 1` at `val_coh = 0.032`). Across 194 saved checkpoints (`Exp 6`), `WB-Grad`/`WB-Combined` match `BB-Perturb` (`AUC = 1.000, A = 1`) at **`18.5×` speedup (`31.4 ms` vs `581.6 ms`)**. On `Exp 7` `synthetic_n256_showcase` (`h_cool ∈ {45, 52}`), `Proposed (WB + Torus-Hybrid)` achieves **`2/6` full 256-bit recovery (`100%` conditional on Stage 1, `7.7×` faster Stage 1, `2.3×` faster Stage 2)** vs **`0/6 (0%)`** for `Baseline (BB + Euc-Dual-SW)`.

---

## 2. Repository Structure

```text
lwe-torus-grokking/
├── AGENTS.md                              # Session contract, academic scope, status & 10 invariants
├── CLAUDE.md                              # Pointer to AGENTS.md
├── RESEARCH_LOG.md                        # Chronological experiment & decision logbook
├── README.md                              # Executive overview & reproduction commands
├── pyproject.toml                         # uv / pip dependencies
├── configs/
│   ├── pillar1_torus_sweep.yaml           # Exp 1–3 grids & solver hyperparameters
│   └── pillar2_grokking_xai.yaml          # Exp 4–7 Transformer & M1–M6 probe config
├── docs/
│   ├── 01_research_background.md          # Research context & RQ1–RQ4
│   ├── 02_prior_work_survey.md            # Prior work taxonomy & gap table
│   ├── 03_theoretical_background.md       # Exact proofs (Theorems 3.1, 3.2, 3.3, Prop. 3.4)
│   ├── 04_ideas_and_methodology.md        # Core algorithms & pseudocode
│   ├── 05_experimental_protocol.md        # Exp 1–7 experimental protocols
│   ├── 06_result_interpretation.md        # Outcome interpretation matrix
│   ├── 07_implementation_spec.md          # Zero-ambiguity code & unit-test spec
│   └── 08_experimental_findings_and_audit.md  # Full empirical report + Reviewer #2 self-audit
├── src/
│   ├── lwe_data.py                        # Synthetic LWE, Ring-LWE, ORA augmentation
│   ├── cool_solvers.py                    # B1–B3 baselines & P1–P4 Torus estimators
│   ├── run_pillar1.py                     # Exp 1, Exp 1-UnknownH, Exp 2 ORA, Exp 3A Ring-LWE
│   ├── run_exp1_centering_ablation.py     # Reviewer #2 Binary Centering vs Torus ablation
│   ├── run_exp3b_bkz.py                   # Real fpylll BKZ-20 CPU cross-validation
│   ├── transformer_lwe.py                 # Custom LWETransformerEncoder (full XAI hooks)
│   ├── grokking_probes.py                 # M1–M6 probes, exact min-heap A_enum, M4 DFT, M5 ablation
│   ├── run_pillar2.py                     # Exp 4, Exp4-WD-N5, Exp 5A/5B, Exp 6, Exp 7
│   └── plot_figures.py                    # Publication-grade Figures 1–6 (.png + .pdf)
├── scripts/
│   └── run_overnight_tmux.sh              # Detached GPU-7 sprint orchestrator
├── tests/
│   └── test_sanity.py                     # 5 mandatory pre-sweep tests (5/5 PASSED on Blackwell)
└── results/
    ├── summaries/                         # Frozen CSV/JSON results
    └── figures/                           # Camera-ready Figures (.png 300 DPI + .pdf)
```

---

## 3. Environment Setup & Reproduction

```bash
git clone git@github.com:minjunjee/lwe-torus-grokking.git
cd lwe-torus-grokking

# 1. Create environment (Python 3.12 + CUDA 12.8 PyTorch for Blackwell sm_120)
uv venv --python 3.12
source .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install numpy scipy matplotlib seaborn pyyaml tqdm pandas pytest ruff
uv pip install --only-binary :all: fpylll cysignals   # Optional: for Exp 3B real BKZ-20

# 2. Mandatory 5/5 sanity gate (verifies Theorems 3.1/3.2, all solvers, Transformer hooks, fast grokking)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. pytest -v -s tests/test_sanity.py

# 3. Reproduce Pillar 1 (GPU) & Exp 3B Real BKZ-20 (CPU)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar1 --exp exp1_main
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar1 --exp exp1_unknown_h
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar1 --exp exp2_ora_audit
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar1 --exp exp3_ring_lwe
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_exp1_centering_ablation
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python -m src.run_exp3b_bkz --workers 48

# 4. Reproduce Pillar 2 & Figures
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar2 --exp exp4_unreduced_grokking
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar2 --exp exp4_wd_n5
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar2 --exp exp5a_model_scale
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar2 --exp exp5b_cool_interference
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar2 --exp exp6_wb_vs_bb
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python -m src.run_pillar2 --exp exp7_end_to_end
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python -m src.plot_figures --pillar all
```
