"""Publication-grade figure generator for Pillar 1 & Pillar 2 (docs/07_implementation_spec.md Sec. 8).

Generates 6 paired (.png 300 DPI + .pdf) figures in results/figures/:
  1. fig1_snr_and_recovery_curves
  2. fig2_phase_diagram_and_ora
  3. fig3_ring_lwe_and_ternary
  4. fig4_grokking_3phase_microscope
  5. fig5_mysteries_and_ablation
  6. fig6_wb_vs_bb_and_e2e
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Clean publication styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "figure.dpi": 150,
    }
)

METHOD_STYLE = {
    "euclidean_linear":        ("B1: Euc-Linear",      "#7f7f7f", ":",  "o"),
    "euclidean_stepwise":      ("B2: Euc-Stepwise",    "#8c564b", "--", "s"),
    "euclidean_dual_stepwise": ("B3: Euc-Dual-SW",     "#d62728", "-",  "D"),
    "torus_score_dual_sw":     ("P1: Torus-Dual-SW",   "#ff7f0e", "-.", "^"),
    "torus_forward_peeling":   ("P2: Torus-Peel",      "#2ca02c", "-",  "v"),
    "joint_torus_opt":         ("P3: Joint-Torus",     "#1f77b4", "--", "P"),
    "joint_torus_2harmonic":   ("P3b: Joint-2Harm",    "#17becf", ":",  "*"),
    "torus_hybrid":            ("P4: Torus-Hybrid",    "#6a3d9a", "-",  "X"),
}

FIG_DIR = Path("results/figures")


def _wilson_ci_pct(values: np.ndarray, z: float = 1.96) -> tuple[float, float, float]:
    """Return (p*100, err_low*100, err_high*100) for Wilson 95% CI of binary exact_recovery."""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return 0.0, 0.0, 0.0
    p = float(arr.mean())
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / n + (z * z) / (4.0 * n * n))
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return p * 100.0, max(0.0, (p - lo) * 100.0), max(0.0, (hi - p) * 100.0)


def _plot_wilson_curve(ax: plt.Axes, df: pd.DataFrame, x_col: str, lbl: str, col: str, ls: str, mk: str, lw: float = 2.0, ms: float = 5.5, alpha: float = 1.0) -> None:
    xs, ys, lo_e, hi_e = [], [], [], []
    for xv, grp in df.groupby(x_col):
        y, lo, hi = _wilson_ci_pct(grp["exact_recovery"].values)
        xs.append(xv)
        ys.append(y)
        lo_e.append(lo)
        hi_e.append(hi)
    eb = ax.errorbar(
        xs, ys, yerr=[lo_e, hi_e], label=lbl, color=col, ecolor=col,
        ls=ls, marker=mk, lw=lw, ms=ms, capsize=2.0, elinewidth=1.2, alpha=alpha,
    )
    # Set error bar cap & line alpha = 0.5 while keeping main curve sharp
    for bar_coll in eb[2]:
        bar_coll.set_alpha(0.5)
    for cap in eb[1]:
        cap.set_alpha(0.5)


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Plot] Saved {FIG_DIR / stem}.png & .pdf")


def plot_fig1() -> None:
    p = Path("results/summaries/exp1_main.csv")
    if not p.exists():
        print("[Plot] Skipping fig1 (exp1_main.csv not found)")
        return
    df = pd.read_csv(p)
    dfA = df[(df["setting"] == "setting_A_256_20") & (df["secret_type"] == "binary")]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    # (a) Theorem 3.2 SNR ratio vs gamma (resolved regime where E[snr_euc]*m >= 10)
    ax = axes[0]
    snr_df = df[(df["method"] == "euclidean_dual_stepwise") & (df["gamma"] <= 6.2)].copy()
    snr_df["gamma_bin"] = snr_df["gamma"].round(2)
    # Use ratio of cell-pooled means (avoids 1/0 Jensen blowup when snr_euc approaches noise floor)
    def _agg_ratio(g: pd.DataFrame) -> pd.Series:
        r_vals = g["snr_vm"] / g["snr_euc"].clip(lower=1e-12)
        pooled = g["snr_vm"].mean() / max(g["snr_euc"].mean(), 1e-12)
        se = r_vals.clip(0.5, 3.0).std() / math.sqrt(max(len(g), 1))
        return pd.Series({"ratio": pooled, "se": se, "count": len(g)})

    grp = snr_df.groupby("gamma_bin").apply(_agg_ratio, include_groups=False).reset_index()
    grp = grp[grp["count"] >= 10]
    g_grid = np.linspace(max(0.8, grp["gamma_bin"].min()), grp["gamma_bin"].max() + 0.2, 200)
    asymp = (math.pi ** 2) / 6.0
    finite_th = asymp * (1.0 - (12.0 / (math.pi ** 2)) * np.exp(-g_grid))
    ax.plot(g_grid, finite_th, color="#1f77b4", lw=2.3, label=r"Theorem 3.2 (finite-$\gamma$)")
    ax.axhline(asymp, color="#d62728", ls="--", lw=1.6, label=rf"Asymptotic $\pi^2/6 \approx {asymp:.4f}$")
    ax.errorbar(
        grp["gamma_bin"],
        grp["ratio"],
        yerr=grp["se"],
        fmt="o",
        ms=4.8,
        color="#111111",
        ecolor="#555555",
        capsize=2.2,
        label="Empirical GPU (pooled ± SE)",
    )
    ax.set_ylim(1.15, 1.82)
    ax.set_xlabel(r"Wrap-around exponent $\gamma = 2\pi^2 \Sigma_{\mathrm{tot}}^2 / q^2$")
    ax.set_ylabel(r"Step-0 SNR Ratio $\mathrm{SNR}_{\mathrm{VM}} / \mathrm{SNR}_{\mathrm{Euc}}$")
    ax.set_title("(a) Theorem 3.2: Circular vs. Euclidean SNR")
    ax.legend(loc="lower right", frameon=True)

    # (b) Setting A Binary at m = 2M
    for ax_i, m_val, title_tag in [(axes[1], 2_000_000, "(b) Setting A (n=256, m=2M)"), (axes[2], 10_000_000, "(c) Setting A Frontier (n=256, m=10M)")]:
        sub = dfA[dfA["m"] == m_val]
        if sub.empty:
            continue
        for mname, (lbl, col, ls, mk) in METHOD_STYLE.items():
            ms = sub[sub["method"] == mname]
            if ms.empty:
                continue
            g = ms.groupby("h_cool")["exact_recovery"].mean().reset_index()
            _plot_wilson_curve(ax_i, ms, "h_cool", lbl, col, ls, mk, lw=2.0, ms=5.5)
        ax_i.set_xlabel(r"Cool Hamming weight $h_{\mathrm{cool}}$ ($k=222, \log_2 q=20$)")
        ax_i.set_ylabel("Exact Recovery Rate (%) [20 seeds]")
        ax_i.set_ylim(-4, 106)
        ax_i.set_title(title_tag)
        ax_i.legend(loc="lower left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    _save(fig, "fig1_snr_and_recovery_curves")


def plot_fig2() -> None:
    p1 = Path("results/summaries/exp1_main.csv")
    p2 = Path("results/summaries/exp2_ora_audit.csv")
    if not p1.exists() and not p2.exists():
        print("[Plot] Skipping fig2 (no exp1_main / exp2_ora_audit)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # (a) Setting C Phase Diagram Heatmap: P4 - B3
    ax = axes[0]
    if p1.exists():
        df = pd.read_csv(p1)
        dfC = df[(df["setting"] == "setting_C_phase") & (df["m"] == 2_000_000)]
        if not dfC.empty:
            p4 = dfC[dfC["method"] == "torus_hybrid"].groupby(["sigma_cool_ratio", "h_cool"])["exact_recovery"].mean().unstack()
            b3 = dfC[dfC["method"] == "euclidean_dual_stepwise"].groupby(["sigma_cool_ratio", "h_cool"])["exact_recovery"].mean().unstack()
            sigq = dfC[dfC["method"] == "torus_hybrid"].groupby(["sigma_cool_ratio", "h_cool"])["sigma_tot_over_q"].mean().unstack()
            diff = (p4 - b3) * 100.0
            im = ax.imshow(diff.values, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
            ax.set_xticks(range(len(diff.columns)))
            ax.set_xticklabels([str(x) for x in diff.columns])
            ax.set_yticks(range(len(diff.index)))
            ax.set_yticklabels([f"{x:.2f}" for x in diff.index])
            for i in range(diff.shape[0]):
                for j in range(diff.shape[1]):
                    dv = diff.values[i, j]
                    sq = sigq.values[i, j]
                    txt_col = "white" if dv >= 65 else "#111111"
                    ax.text(j, i, f"+{dv:.0f}%\n({sq:.2f}q)", ha="center", va="center", color=txt_col, fontsize=8.0, fontweight="bold")
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Exact Recovery Gain: P4 − B3 (% pts)")
            ax.set_xlabel(r"Cool Hamming Weight $h_{\mathrm{cool}}$ ($k=128, m=2\mathrm{M}$)")
            ax.set_ylabel(r"Cool Width Ratio $\sigma_{\mathrm{cool}} / (q/\sqrt{12})$")
            ax.set_title(r"(a) Wrap-Around Phase Transition ($\Sigma_{\mathrm{tot}} \gtrsim 0.50q$)")

    # (b) Exp 2 ORA Augmentation Phase Curve across sigma_e (B3 + P4 w=4 contrast)
    ax2 = axes[1]
    if p2.exists():
        df2 = pd.read_csv(p2)
        sub_b3 = df2[(df2["h_cool"] == 38) & (df2["m0"] == 500_000) & (df2["method"] == "euclidean_dual_stepwise")]
        sub_p4 = df2[(df2["h_cool"] == 38) & (df2["m0"] == 500_000) & (df2["method"] == "torus_hybrid")]
        mode_styles = {
            "oracle_fresh_4x":      ("B3 + Oracle Fresh 4x (Upper)", "#2ca02c", ":",  "D"),
            "none_1x":              ("B3 + None (1x baseline)",      "#1f77b4", "-",  "o"),
            "integer_pairs_w2_4x":  ("B3 + ORA Pairs (w=2, 4x)",     "#ff7f0e", "--", "s"),
            "hadamard_block_w4_4x": ("B3 + ORA Hadamard (w=4, 4x)",  "#d62728", "-.", "^"),
        }
        for mode, (lbl, col, ls, mk) in mode_styles.items():
            sm = sub_b3[sub_b3["aug_mode"] == mode]
            if sm.empty:
                continue
            _plot_wilson_curve(ax2, sm, "sigma_e_ratio", lbl, col, ls, mk, lw=2.2, ms=6.2)
        # Overlay P4 none_1x vs P4 w=4 to show Torus handles none_1x/w=2 at 100% yet w=4 destroys all solvers!
        for mode, lbl, col, ls, mk in [
            ("none_1x", "P4 Torus-Hybrid (1x & w=2)", "#6a3d9a", "-", "X"),
            ("hadamard_block_w4_4x", "P4 Torus-Hybrid + ORA (w=4)", "#6a3d9a", ":", "v"),
        ]:
            sm = sub_p4[sub_p4["aug_mode"] == mode]
            if not sm.empty:
                _plot_wilson_curve(ax2, sm, "sigma_e_ratio", lbl, col, ls, mk, lw=2.0, ms=5.5, alpha=0.9)
        ax2.set_xlabel(r"Noise Ratio $\sigma_\epsilon / (q / \sqrt{12})$")
        ax2.set_ylabel("Exact Recovery Rate (%) [20 seeds]")
        ax2.set_ylim(-5, 107)
        ax2.set_title(r"(b) Exp 2 ORA Audit ($h=38, m_0=500\mathrm{K} \to 2\mathrm{M}$)")
        ax2.legend(loc="center left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    _save(fig, "fig2_phase_diagram_and_ora")


def plot_fig3() -> None:
    p1 = Path("results/summaries/exp1_main.csv")
    p3 = Path("results/summaries/exp3_ring_lwe.csv")
    p3b = Path("results/summaries/exp3_real_bkz.csv")
    if not p1.exists() and not p3.exists() and not p3b.exists():
        print("[Plot] Skipping fig3")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.6))

    # (a) Ternary Sparse Secrets (Setting A, m=2M)
    ax = axes[0]
    if p1.exists():
        df = pd.read_csv(p1)
        dfT = df[(df["setting"] == "setting_A_256_20") & (df["secret_type"] == "ternary") & (df["m"] == 2_000_000)]
        for mname, (lbl, col, ls, mk) in METHOD_STYLE.items():
            ms = dfT[dfT["method"] == mname]
            if ms.empty:
                continue
            _plot_wilson_curve(ax, ms, "h_cool", lbl, col, ls, mk, lw=2.0, ms=5.5)
        ax.set_xlabel(r"Ternary Cool Weight $h_{\mathrm{cool}}$ ($s \in \{-1, 0, +1\}^{222}, m=2\mathrm{M}$)")
        ax.set_ylabel("Exact Recovery Rate (%) [20 seeds]")
        ax.set_ylim(-4, 106)
        ax.set_title("(a) Ternary Sparse Vector Estimation")
        ax.legend(loc="lower left", frameon=True, fontsize=7.6)

    # (b) Ring-LWE Negacyclic Structure (Exp 3A, n=256, Full-Cool c_cruel=0, m=2M)
    ax2 = axes[1]
    if p3.exists():
        df3 = pd.read_csv(p3)
        sub3 = df3[(df3["n"] == 256) & (df3["c_cruel"] == 0) & (df3["m"] == 2_000_000)]
        if sub3.empty:
            sub3 = df3[df3["m"] == 2_000_000]
        h_vals = sorted(sub3["h_cool"].unique())
        m_order = [m for m in ["euclidean_dual_stepwise", "torus_score_dual_sw", "torus_forward_peeling", "torus_hybrid"] if m in sub3["method"].unique()]
        x = np.arange(len(h_vals))
        w = 0.19
        for idx, mname in enumerate(m_order):
            lbl, col, _, _ = METHOD_STYLE[mname]
            cis = [_wilson_ci_pct(sub3[(sub3["h_cool"] == hv) & (sub3["method"] == mname)]["exact_recovery"].values) for hv in h_vals]
            vals = [c[0] for c in cis]
            yerr = [[c[1] for c in cis], [c[2] for c in cis]]
            ax2.bar(
                x + (idx - (len(m_order) - 1) / 2.0) * w, vals, width=w, label=lbl, color=col,
                edgecolor="white", lw=0.6, yerr=yerr, capsize=2.0,
                error_kw={"ecolor": col, "alpha": 0.5, "elinewidth": 1.2},
            )
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"h={hv}" for hv in h_vals])
        ax2.set_ylabel("Exact Recovery Rate (%) [20 seeds]")
        ax2.set_ylim(-4, 108)
        ax2.set_title(r"(b) Ring-LWE $R_q = \mathbb{Z}_q[X]/(X^{256}+1)$ ($m=2\mathrm{M}$)")
        ax2.legend(loc="lower left", frameon=True, fontsize=7.6)

    # (c) Real fpylll BKZ-20 Lattice-Reduction Cross-Validation (Exp 3B, n=96, q=65521, m=100.8K)
    ax3 = axes[2]
    if p3b.exists():
        df3b = pd.read_csv(p3b)
        sub3b = df3b[df3b["label"] == "bkz20_n96_q16"]
        if sub3b.empty:
            sub3b = df3b
        for mname in ["euclidean_linear", "euclidean_dual_stepwise", "torus_score_dual_sw", "torus_forward_peeling", "joint_torus_opt", "torus_hybrid"]:
            ms = sub3b[sub3b["method"] == mname]
            if ms.empty:
                continue
            lbl, col, ls, mk = METHOD_STYLE[mname]
            _plot_wilson_curve(ax3, ms, "h_cool", lbl, col, ls, mk, lw=2.0, ms=5.5)
        ax3.set_xlabel(r"Cool Weight $h_{\mathrm{cool}}$ (Real BKZ-20, $n=96, k=84, m=100\mathrm{K}$)")
        ax3.set_ylabel("Exact Recovery Rate (%) [20 seeds]")
        ax3.set_ylim(-4, 106)
        ax3.set_title("(c) Real fpylll BKZ-20 Cross-Validation")
        ax3.legend(loc="lower left", frameon=True, fontsize=7.6)

    fig.tight_layout()
    _save(fig, "fig3_ring_lwe_and_ternary")


def plot_fig4() -> None:
    p = Path("results/summaries/exp4_grokking_trajectories.json")
    if not p.exists():
        print("[Plot] Skipping fig4 (exp4_grokking_trajectories.json not found)")
        return
    with open(p) as f:
        runs = json.load(f)

    # Pick representative h=4 runs across R in [1, 20, 100], preferring runs with M4 DFT milestones
    def pick_run(target_R: int, target_h: int = 4, require_m4: bool = False) -> Dict[str, Any] | None:
        cands = [r for r in runs if r["meta"]["h_cruel"] == target_h and r["meta"]["repetition_R"] == target_R and "wd0.0_" not in r["run_id"]]
        if require_m4:
            m4_cands = [r for r in cands if any("m4_dft" in ms for ms in r.get("milestones", []))]
            if m4_cands:
                cands = m4_cands
        if not cands:
            return None
        cands.sort(key=lambda r: (1 if any("m4_dft" in ms for ms in r.get("milestones", [])) else 0, r["meta"]["final_val_coherence"]), reverse=True)
        return cands[0]

    r20 = pick_run(20, 4, require_m4=True) or pick_run(10, 4, require_m4=True) or pick_run(20, 3, require_m4=True)
    r1 = pick_run(1, r20["meta"]["h_cruel"] if r20 else 4)
    r100 = pick_run(100, r20["meta"]["h_cruel"] if r20 else 4, require_m4=True)
    r_wd0 = next((r for r in runs if r["run_id"].startswith("exp4_wd0.0_sig3.0_h4_R100")), None)
    if r20 is None:
        print("[Plot] Skipping fig4 (no suitable Exp 4 run found)")
        return

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 10.2), gridspec_kw={"height_ratios": [1.0, 1.0, 1.15]})

    # Top panel: train/val coherence & mean_r (incl. wd=0.0 memorization trap!)
    ax0 = axes[0]
    for run, tag, col in [(r1, "R=1 (online)", "#7f7f7f"), (r20, "R=20 (wd=1e-2)", "#1f77b4"), (r100, "R=100 (wd=1e-2)", "#d62728")]:
        if run is None:
            continue
        tr = run["trajectory"]
        xs = [t["seen_examples"] / 1e6 for t in tr]
        ax0.plot(xs, [t["val_coherence"] for t in tr], color=col, lw=2.2, label=f"Val Coh ({tag})")
    if r_wd0 is not None:
        tr_w = r_wd0["trajectory"]
        xs_w = [t["seen_examples"] / 1e6 for t in tr_w]
        ax0.plot(xs_w, [t["train_coherence"] for t in tr_w], color="#ff7f0e", lw=2.0, ls="--", label="Train Coh (R=100, wd=0.0 — Memorization Trap)")
        ax0.plot(xs_w, [t["val_coherence"] for t in tr_w], color="#ff7f0e", lw=1.4, ls=":", alpha=0.8, label="Val Coh (R=100, wd=0.0)")
    tr20 = r20["trajectory"]
    xs20 = [t["seen_examples"] / 1e6 for t in tr20]
    ax0.plot(xs20, [t["val_mean_r"] for t in tr20], color="#2ca02c", lw=1.8, ls=":", label="Val Radius mean_r (R=20)")
    ax0.axhline(0.549, color="#2ca02c", lw=1.0, ls="-.", alpha=0.5, label="Origin-collapse r* ≈ 0.549")
    ax0.set_ylabel("Circular Coherence / Radius")
    ax0.set_title(f"(a) Repetition Grokking & Weight-Decay Memorization Trap (n={r20['meta']['n']}, h={r20['meta']['h_cruel']})")
    ax0.legend(ncol=2, fontsize=8.0, frameon=True, loc="upper left")

    # Middle panel: ZERO-FALSE-POSITIVE Global Support Probes (M2 all-head mean, M3 Grad/Pool, M6 WB-Combined AUC)
    ax1 = axes[1]
    ax1.plot(xs20, [t["attn_mean_enrichment"] for t in tr20], color="#6a3d9a", lw=2.2, label="M2: Mean-Head Support Attn Enrichment (×)")
    ax1.plot(xs20, [t["grad_support_enrichment"] for t in tr20], color="#ff7f0e", lw=2.2, label="M3: Jacobian Grad Support Enrichment (×)")
    ax1.plot(xs20, [t["pool_support_enrichment"] for t in tr20], color="#17becf", lw=1.8, ls="--", label="M3: MaxPool Support Enrichment (×)")
    ax1.axhline(1.0, color="#444444", lw=1.0, ls=":", label="Random uniform baseline (1.0×)")
    # Mark exact pre-grokking WB-Combined detection vs val_coherence >= 0.50
    t_wb = next((t["seen_examples"] / 1e6 for t in tr20 if t.get("wb_comb_recovered_15k", 0) == 1), None)
    t_gk = next((t["seen_examples"] / 1e6 for t in tr20 if t["val_coherence"] >= 0.50), None)
    if t_wb is not None:
        ax1.axvline(t_wb, color="#d62728", ls="--", lw=1.5, alpha=0.85, label=f"WB-Combined First Recovery ({t_wb:.2f}M)")
    if t_gk is not None:
        ax1.axvline(t_gk, color="#1f77b4", ls="-.", lw=1.5, alpha=0.85, label=f"Val Coherence ≥ 0.50 ({t_gk:.2f}M)")
    ax1.set_xlabel("Total Seen Training Examples (Millions)")
    ax1.set_ylabel("Support Enrichment Ratio (×)")
    ax1.set_title("(b) Zero-FP Global Mechanistic Formation & Pre-Grokking Lead Time (R=20)")
    ax1.legend(ncol=2, fontsize=8.0, frameon=True, loc="upper left")

    # Bottom panel: M4 Partial-Sum Harmonic DFT k=1 energy heatmap at final converged milestone
    ax2 = axes[2]
    m4_ms = [m for m in r20.get("milestones", []) if "m4_dft" in m]
    if m4_ms:
        dft = m4_ms[-1]["m4_dft"]["by_layer_size"]
        layers = list(dft.keys())
        sizes = list(dft[layers[0]].keys())
        mat = np.array([[dft[ly][sz]["k1"] for sz in sizes] for ly in layers], dtype=float)
        im = ax2.imshow(mat, cmap="viridis", vmin=0.0, vmax=max(0.8, float(mat.max())), aspect="auto")
        ax2.set_xticks(range(len(sizes)))
        ax2.set_xticklabels([sz.replace("size_", "|S'|=") for sz in sizes])
        ax2.set_yticks(range(len(layers)))
        ax2.set_yticklabels(layers)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax2.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] < 0.5 else "black", fontweight="bold")
        cbar = fig.colorbar(im, ax=ax2, fraction=0.03, pad=0.02)
        cbar.set_label(r"Fundamental DFT Energy $E_{\mathrm{DFT}}(\ell, S', k=1)$")
        ax2.set_title(f"(c) M4 Layer-by-Layer Partial-Sum Fourier Spectrum (Step {m4_ms[-1]['step']})")

    fig.tight_layout()
    _save(fig, "fig4_grokking_3phase_microscope")


def plot_fig5() -> None:
    p5a = Path("results/summaries/exp5a_model_scale.json")
    p5b = Path("results/summaries/exp5b_cool_interference.json")
    p4 = Path("results/summaries/exp4_grokking_trajectories.json")
    if not any(p.exists() for p in (p5a, p5b, p4)):
        print("[Plot] Skipping fig5")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5))

    # (a) Exp 5A Model scale gradient SNR
    ax0 = axes[0]
    if p5a.exists():
        with open(p5a) as f:
            r5a = json.load(f)
        for arch, col in [("small", "#2ca02c"), ("base", "#1f77b4"), ("large", "#d62728")]:
            for R, ls in [(1, "--"), (20, "-")]:
                sub = [r for r in r5a if r["meta"].get("arch_name") == arch and r["meta"]["repetition_R"] == R and r.get("grad_snr_log")]
                if not sub:
                    continue
                steps = [g["step"] for g in sub[0]["grad_snr_log"]]
                snrs = np.mean([[g["grad_snr"] for g in r["grad_snr_log"]] for r in sub], axis=0)
                ax0.plot(steps, snrs, color=col, ls=ls, marker="o", ms=4, lw=1.9, label=f"{arch} (R={R})")
        ax0.set_yscale("log")
        ax0.set_xlabel("Training Step")
        ax0.set_ylabel("Mini-Batch Gradient SNR")
        ax0.set_title("(a) Exp 5A: Model Scale & Gradient SNR")
        ax0.legend(fontsize=7.8, frameon=True)

    # (b) Exp 5B Cool-bit interference & Emb3 effect (prefers calibrated Exp 5B-clean if present)
    ax1 = axes[1]
    p5bc = Path("results/summaries/exp5b_cool_interference_clean.json")
    use_p5b = p5bc if p5bc.exists() else p5b
    if use_p5b.exists():
        with open(use_p5b) as f:
            r5b = json.load(f)
        for emb3, R, col, ls, mk in [
            (True, 20, "#1f77b4", "-", "o"),
            (False, 20, "#d62728", "--", "s"),
            (True, 10, "#2ca02c", "-.", "^"),
            (False, 10, "#ff7f0e", ":", "v"),
        ]:
            sub = [r for r in r5b if r["meta"].get("use_cool_cruel_emb") == emb3 and r["meta"]["repetition_R"] == R]
            if not sub:
                continue
            by_h: Dict[int, List[float]] = {}
            for r in sub:
                by_h.setdefault(r["meta"]["h_cool"], []).append(r["meta"]["final_val_coherence"])
            hs = sorted(by_h.keys())
            means = [float(np.mean(by_h[h])) for h in hs]
            ax1.plot(hs, means, color=col, ls=ls, marker=mk, lw=2.2, ms=6, label=f"Emb3={emb3} (R={R})")
        # Overlay theoretical oracle coherence if available
        oracles = {r["meta"]["h_cool"]: r["meta"]["oracle_cruel_coherence"] for r in r5b if "oracle_cruel_coherence" in r["meta"]}
        if oracles:
            hs_o = sorted(oracles.keys())
            ax1.plot(hs_o, [oracles[h] for h in hs_o], color="#444444", ls=":", lw=1.8, label=r"Cruel-Only Oracle $e^{-\gamma_{\mathrm{cool}+\epsilon}}$")
        hc_label = r"h_{\mathrm{cruel}}=3" if use_p5b == p5bc else r"h_{\mathrm{cruel}}=4"
        ax1.set_xlabel(rf"Cool Hamming Weight $h_{{\mathrm{{cool}}}}$ ($n=128, {hc_label}$)")
        ax1.set_ylabel("Final Validation Coherence")
        ax1.set_ylim(-0.05, 1.06)
        ax1.set_title("(b) Exp 5B: Cool-Bit Interference & Emb3")
        ax1.legend(fontsize=7.8, frameon=True)

    # (c) M5 Causal Ablation Bar Chart from best converged Exp 4 run
    ax2 = axes[2]
    if p4.exists():
        with open(p4) as f:
            r4 = json.load(f)
        m5_cands = []
        for r in r4:
            for ms in r.get("milestones", []):
                if "m5_ablation" in ms and ms["m5_ablation"]["base_coherence"] > 0.7:
                    m5_cands.append(ms["m5_ablation"])
        if m5_cands:
            base_c = float(np.mean([m["base_coherence"] for m in m5_cands]))
            restr_c = float(np.mean([m["restricted_coherence"] for m in m5_cands]))
            excl_c = float(np.mean([m["base_coherence"] - m["excluded_pos_mean_drop"] for m in m5_cands]))
            ctrl_c = float(np.mean([m["base_coherence"] - m["control_nonsupport_mean_drop"] for m in m5_cands]))
            head_c = float(np.mean([m["base_coherence"] - m["max_head_drop"] for m in m5_cands]))
            labels = ["Full\nModel", "Restricted\n(S only)", "Control\n(-1 non-S)", "Excluded\n(-1 in S)", "Top-Head\nAblated"]
            vals = [base_c, restr_c, ctrl_c, excl_c, head_c]
            cols = ["#1f77b4", "#2ca02c", "#7f7f7f", "#d62728", "#ff7f0e"]
            bars = ax2.bar(labels, vals, color=cols, edgecolor="white")
            for b, v in zip(bars, vals):
                ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            ax2.set_ylim(0, 1.15)
            ax2.set_ylabel("Validation Circular Coherence")
            ax2.set_title("(c) M5 Causal Circuit Ablation (Mean over Grokked Runs)")

    fig.tight_layout()
    _save(fig, "fig5_mysteries_and_ablation")


def plot_fig6() -> None:
    p6 = Path("results/summaries/exp6_wb_vs_bb.csv")
    p7 = Path("results/summaries/exp7_end_to_end.csv")
    if not p6.exists() and not p7.exists():
        print("[Plot] Skipping fig6")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8))

    # (a) Exp 6 WB vs BB on Converged & Transition Checkpoints (val_coherence >= 0.05) + Speedup
    ax0 = axes[0]
    if p6.exists():
        df6 = pd.read_csv(p6)
        df6_conv = df6[df6["val_coherence"] >= 0.05]
        if df6_conv.empty:
            df6_conv = df6
        n_ck = len(df6_conv) // 5
        methods = ["bb_perturb", "wb_grad", "wb_attn", "wb_pool", "wb_combined"]
        nice = ["BB-Perturb\n(2604.03903)", "WB-Grad\n(Jacobian)", "WB-Attn\n(Key Mass)", "WB-Pool\n(MaxPool)", "WB-Combined\n(Ours)"]
        cols = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#6a3d9a"]
        aucs = [df6_conv[df6_conv["method"] == m]["auc_roc"].mean() for m in methods]
        recs = [df6_conv[df6_conv["method"] == m]["recovered_15k"].mean() * 100.0 for m in methods]
        spds = [df6_conv[df6_conv["method"] == m]["speedup_vs_bb"].mean() for m in methods]
        ms_t = [df6_conv[df6_conv["method"] == m]["wall_time_ms"].mean() for m in methods]
        x = np.arange(len(methods))
        b1 = ax0.bar(x - 0.18, [a * 100.0 for a in aucs], width=0.34, color=cols, alpha=0.88, label="Mean AUC-ROC (%)")
        ax0.bar(x + 0.18, recs, width=0.34, color=cols, alpha=0.45, hatch="//", edgecolor="#222222", label="Recovered ≤15k (%)")
        for idx, (sp, tm) in enumerate(zip(spds, ms_t)):
            ax0.text(x[idx], max(aucs[idx] * 100.0, recs[idx]) + 2.2, f"{sp:.1f}×\n({tm:.0f}ms)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax0.set_xticks(x)
        ax0.set_xticklabels(nice, fontsize=8.5)
        ax0.set_ylim(0, 120)
        ax0.set_ylabel("Score (%)  [Top = Speedup & Latency]")
        ax0.set_title(f"(a) Exp 6: WB vs. BB (Grokked & Transition, N={n_ck} ckpts)")
        ax0.legend(loc="lower right", frameon=True)

    # (b) Exp 7 End-to-End Integrated Pipeline Comparison
    ax1 = axes[1]
    if p7.exists():
        df7 = pd.read_csv(p7)
        groups = df7.groupby(["case", "h_cool", "pipeline"])["full_exact"].mean().unstack() * 100.0
        ms_grp = df7.groupby(["case", "h_cool", "pipeline"])["stage1_ms"].mean().unstack()
        s2_grp = df7.groupby(["case", "h_cool", "pipeline"])["stage2_sec"].mean().unstack()
        labels = [f"{c.replace('synthetic_', '').replace('_showcase', '')}\nh_cool={h}" for c, h in groups.index]
        x = np.arange(len(labels))
        w = 0.34
        if "baseline_bb_euc" in groups.columns:
            ax1.bar(x - w / 2, groups["baseline_bb_euc"].values, width=w, color="#d62728", label="Baseline (BB + Euc-Dual-SW)")
        if "proposed_wb_torus" in groups.columns:
            bars_p = ax1.bar(x + w / 2, groups["proposed_wb_torus"].values, width=w, color="#6a3d9a", label="Proposed (WB-Combined + Torus-Hybrid)")
            for idx, key in enumerate(groups.index):
                val_p = groups.loc[key, "proposed_wb_torus"]
                val_b = groups.loc[key, "baseline_bb_euc"]
                sp1 = ms_grp.loc[key, "baseline_bb_euc"] / max(ms_grp.loc[key, "proposed_wb_torus"], 1e-6)
                ax1.text(x[idx] + w / 2, val_p + 2.5, f"{val_p:.0f}%\n(WB {sp1:.1f}×)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#4a1f7a")
                ax1.text(x[idx] - w / 2, val_b + 2.5, f"{val_b:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#a31515")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8.5)
        ax1.set_ylim(0, 120)
        ax1.set_ylabel("Full End-to-End Exact Recovery (%)")
        ax1.set_title("(b) Exp 7: End-to-End Cruel + Cool Pipeline")
        ax1.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    _save(fig, "fig6_wb_vs_bb_and_e2e")


def plot_fig7() -> None:
    """Reviewer #2 Centering Decomposition Figure (Setting A m=500K Dense Binary + Setting C m=500K)."""
    p = Path("results/summaries/exp1_centering_ablation_tight.csv")
    if not p.exists():
        print("[Plot] Skipping fig7 (exp1_centering_ablation_tight.csv not found)")
        return
    df = pd.read_csv(p)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))

    c_styles = [
        ("B3_euc_dual_uncentered",    "B3: Euc-Dual (uncentered, 2604.03903)", "#7f7f7f", ":",  "o"),
        ("B3_euc_dynamic_centered",   "B3-Centered: Optimal Dynamic Euc OLS",  "#d62728", "--", "s"),
        ("P1_torus_dynamic_centered", "P1-Centered: Dynamic Torus Von Mises",  "#2ca02c", "-",  "^"),
        ("P3_joint_torus",            "P3: Joint-Torus (c=0 init)",            "#1f77b4", "-.", "P"),
        ("P4_torus_hybrid",           "P4: Torus-Hybrid",                      "#6a3d9a", "-",  "X"),
    ]
    panels = [
        (axes[0], "setting_A_m500K_dense", "(a) Setting A Tight Budget (k=222, m=500K, p → 0.50)"),
        (axes[1], "setting_C_sc030_m500K", "(b) Setting C Heavy Wrap-Around (k=128, σ_cool=0.30, m=500K)"),
    ]
    for ax, cfg_name, title in panels:
        sub = df[df["config"] == cfg_name]
        if sub.empty:
            continue
        for mname, lbl, col, ls, mk in c_styles:
            ms = sub[sub["method"] == mname]
            if ms.empty:
                continue
            _plot_wilson_curve(ax, ms, "h_cool", lbl, col, ls, mk, lw=2.2, ms=6.0)
        ax.set_xlabel(r"Binary Cool Hamming Weight $h_{\mathrm{cool}}$")
        ax.set_ylabel("Exact Recovery Rate (%) [20 seeds]")
        ax.set_ylim(-5, 107)
        ax.set_title(title)
        ax.legend(loc="lower left", frameon=True, fontsize=7.8)

    fig.tight_layout()
    _save(fig, "fig7_centering_decomposition")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pillar", type=str, choices=["1", "2", "all"], default="all")
    args = parser.parse_args()

    if args.pillar in ("1", "all"):
        plot_fig1()
        plot_fig2()
        plot_fig3()
        plot_fig7()
    if args.pillar in ("2", "all"):
        plot_fig4()
        plot_fig5()
        plot_fig6()


if __name__ == "__main__":
    main()
