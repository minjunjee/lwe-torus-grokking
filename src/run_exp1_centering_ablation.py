"""Reviewer #2 Ablation: Disentangling Binary Mean-Centering vs. Torus Geometry vs. Joint Unwrapping.

On Setting A Binary (k=222, log2 q=20, sigma_cool=0.23, sigma_e=0.90, m=2M), compares:
  1. B3_uncentered  : Verbatim arXiv:2604.03903 Alg. 1 (Euclidean Dual-SW, uncentered)
  2. B1_centered    : Single-shot Euclidean OLS on mean-centered b - round(p * sum_j a_j)
  3. B3_centered    : Dynamic Mean-Centered Euclidean Stepwise (re-centers residual by p_rem = ones/|active| at every step!)
  4. P1_centered    : Dynamic Mean-Centered Von Mises Torus Stepwise (same exact algorithm as B3_centered, replacing OLS with sin(theta))
  5. P2_torus_peel  : Uncentered Torus Forward-Peeling + 1-Swap Polish
  6. P3_joint_torus : Continuous Joint Torus Optimization (c in [0, 1]^k)
  7. P4_torus_hybrid: Joint Torus Init -> Forward-Peeling + 1-Swap Polish

Cleanly separates:
  - Mean-centering gain       (B3_uncentered -> B3_centered)
  - Pure Torus geometry gain  (B3_centered   -> P1_centered)
  - Joint unwrapping gain     (P1_centered   -> P3/P4)
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.cool_solvers import (
    SolverResult,
    _chunked_vm_score_f32,
    _chunked_xtx_f64,
    _chunked_xty_f64,
    _circular_coherence,
    _matvec_int64,
    solve_euclidean_stepwise,
    solve_joint_torus_opt,
    solve_torus_forward_peeling,
    solve_torus_hybrid,
)
from src.lwe_data import centered_angles_f32, generate_synthetic_cool_lwe, sample_sparse_secret, wrap_q


def solve_euclidean_linear_centered(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: int,
    xtx_cache: torch.Tensor,
) -> SolverResult:
    """B1-Centered: Single-shot Euclidean OLS on mean-centered b_cent = wrap_q(b - round(p * A @ 1), q)."""
    t0 = time.perf_counter()
    dev = A_f32.device
    m, k = A_f32.shape
    r_init = _circular_coherence(b_i64, q)

    p = float(h_cool) / float(k)
    row_sum = _matvec_int64(A_f32, torch.ones(k, dtype=torch.int64, device=dev))
    shift = torch.round(row_sum.to(torch.float64) * p).to(torch.int64)
    b_cent = wrap_q(b_i64 - shift, q)

    all_idx = torch.arange(k, device=dev)
    xty = _chunked_xty_f64(A_f32, b_cent, all_idx)
    eye = torch.eye(k, dtype=torch.float64, device=dev) * 1e-8
    coef = torch.linalg.solve(xtx_cache + eye, xty)

    s_hat = torch.zeros(k, dtype=torch.int64, device=dev)
    s_hat[torch.topk(coef, h_cool).indices] = 1
    res = wrap_q(b_i64 - _matvec_int64(A_f32, s_hat), q)
    return SolverResult(s_hat=s_hat, r_bar_init=r_init, r_bar_final=_circular_coherence(res, q), wall_time_sec=time.perf_counter() - t0, extra={})


def solve_dynamic_centered_stepwise(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: int,
    mode: str,  # "euclidean" or "torus"
    xtx_cache: torch.Tensor | None = None,
) -> SolverResult:
    """Strongest possible dynamic mean-centered stepwise solver (Euclidean OLS vs. Von Mises Torus score).

    At each step with `ones` remaining 1s and `zeros` remaining 0s among `active` columns (p_rem = ones/|active|):
      y_cent = wrap_q(b_primal - round(p_rem * sum_{j in active} a_j), q)
    Under y_cent, true active coordinates have centered weights (1 - p_rem) > 0 and zeros have (-p_rem) < 0,
    minimizing residual variance to ones * (1 - p_rem) * sigma_cool^2 at EVERY single step!
    We decide the most extreme coordinate (highest positive -> fix 1 & peel; most negative -> fix 0)
    respecting remaining counts `ones` and `zeros`.
    """
    t0 = time.perf_counter()
    dev = A_f32.device
    m, k = A_f32.shape
    r_init = _circular_coherence(b_i64, q)
    col_std = A_f32.std(dim=0).clamp_min(1e-8)

    g = torch.zeros(k, dtype=torch.int64, device=dev)
    active = torch.ones(k, dtype=torch.bool, device=dev)
    b_primal = b_i64.clone()
    active_sum = _matvec_int64(A_f32, torch.ones(k, dtype=torch.int64, device=dev))
    ones = int(h_cool)
    zeros = k - ones

    while ones > 0 and zeros > 0:
        active_idx = torch.where(active)[0]
        n_act = int(active_idx.numel())
        p_rem = float(ones) / float(n_act)
        shift = torch.round(active_sum.to(torch.float64) * p_rem).to(torch.int64)
        y_cent = wrap_q(b_primal - shift, q)

        if mode == "euclidean":
            assert xtx_cache is not None
            xtx_sub = xtx_cache[active_idx][:, active_idx]
            xty_sub = _chunked_xty_f64(A_f32, y_cent, active_idx)
            eye = torch.eye(n_act, dtype=torch.float64, device=dev) * 1e-8
            coef = torch.linalg.solve(xtx_sub + eye, xty_sub)
        elif mode == "torus":
            sin_th = torch.sin(centered_angles_f32(y_cent, q))
            coef = _chunked_vm_score_f32(A_f32, sin_th, active_idx, col_std).to(torch.float64)
        else:
            raise ValueError(mode)

        # Normalize relative to expected positive (+(1-p)) vs negative (-p) signal magnitude
        pos_j_loc = int(torch.argmax(coef).item())
        neg_j_loc = int(torch.argmin(coef).item())
        pos_margin = float(coef[pos_j_loc].item()) / max(1.0 - p_rem, 1e-6)
        neg_margin = float(-coef[neg_j_loc].item()) / max(p_rem, 1e-6)

        if pos_margin >= neg_margin:
            j_global = int(active_idx[pos_j_loc].item())
            col_j = A_f32[:, j_global].to(torch.int64)
            active[j_global] = False
            active_sum = active_sum - col_j
            b_primal = wrap_q(b_primal - col_j, q)
            g[j_global] = 1
            ones -= 1
        else:
            j_global = int(active_idx[neg_j_loc].item())
            col_j = A_f32[:, j_global].to(torch.int64)
            active[j_global] = False
            active_sum = active_sum - col_j
            zeros -= 1

    if ones > 0:
        g[torch.where(active)[0]] = 1

    res = wrap_q(b_i64 - _matvec_int64(A_f32, g), q)
    return SolverResult(s_hat=g, r_bar_init=r_init, r_bar_final=_circular_coherence(res, q), wall_time_sec=time.perf_counter() - t0, extra={})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-secrets", type=int, default=20)
    parser.add_argument("--m", type=int, default=2_000_000)
    parser.add_argument("--mode", type=str, choices=["standard", "tight"], default="standard")
    args = parser.parse_args()

    if args.mode == "standard":
        configs = [
            ("setting_A_m2M", 222, 1048576, 0.23, 0.90, args.m, [38, 45, 52, 60, 68, 76]),
        ]
        out_path = Path("results/summaries/exp1_centering_ablation.csv")
    else:
        # Tight-budget extreme-density stress test where even B3_euc_dynamic_centered hits the pi^2/6 wall!
        configs = [
            ("setting_A_m500K_dense", 222, 1048576, 0.23, 0.90, 500_000, [60, 76, 90, 100, 111]),
            ("setting_C_sc030_m500K", 128, 65536, 0.30, 0.80, 500_000, [30, 40, 50, 60]),
        ]
        out_path = Path("results/summaries/exp1_centering_ablation_tight.csv")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for label, k, q, scr, ser, m_use, h_list in configs:
        for h_cool in h_list:
            p = float(h_cool) / float(k)
            for sid in range(args.num_secrets):
                sec_seed = 42 + sid * 1009 + h_cool * 31 + (0 if k == 222 else 5555)
                data_seed = sec_seed * 17 + m_use
                s_true = sample_sparse_secret(k, h_cool, "binary", seed=sec_seed, device=args.device)
                A_f32, b_i64 = generate_synthetic_cool_lwe(m_use, k, q, scr, ser, s_true, seed=data_seed, device=args.device)
                xtx = _chunked_xtx_f64(A_f32)

                solvers = [
                    ("B3_euc_dual_uncentered", lambda: solve_euclidean_stepwise(A_f32, b_i64, q, h_cool, True, "binary", xtx)),
                    ("B1_euc_linear_centered", lambda: solve_euclidean_linear_centered(A_f32, b_i64, q, h_cool, xtx)),
                    ("B3_euc_dynamic_centered", lambda: solve_dynamic_centered_stepwise(A_f32, b_i64, q, h_cool, "euclidean", xtx)),
                    ("P1_torus_dynamic_centered", lambda: solve_dynamic_centered_stepwise(A_f32, b_i64, q, h_cool, "torus", None)),
                    ("P2_torus_peel_uncentered", lambda: solve_torus_forward_peeling(A_f32, b_i64, q, h_cool, "binary")),
                    ("P3_joint_torus", lambda: solve_joint_torus_opt(A_f32, b_i64, q, h_cool, "binary", seed=sec_seed)),
                    ("P4_torus_hybrid", lambda: solve_torus_hybrid(A_f32, b_i64, q, h_cool, "binary", seed=sec_seed)),
                ]
                for nm, fn in solvers:
                    res = fn()
                    exact = int(torch.equal(res.s_hat.cpu(), s_true.cpu()))
                    herr = int((res.s_hat.cpu() != s_true.cpu()).sum().item())
                    rows.append(
                        {
                            "config": label,
                            "k": k,
                            "q": q,
                            "sigma_cool_ratio": scr,
                            "sigma_e_ratio": ser,
                            "m": m_use,
                            "h_cool": h_cool,
                            "density_p": round(p, 4),
                            "method": nm,
                            "secret_id": sid,
                            "exact_recovery": exact,
                            "hamming_error": herr,
                            "R_bar_final": round(res.r_bar_final, 6),
                            "wall_time_sec": round(res.wall_time_sec, 4),
                        }
                    )
                del A_f32, b_i64, xtx
                torch.cuda.empty_cache()

            with open(out_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            cell = [r for r in rows if r["config"] == label and r["h_cool"] == h_cool]
            summary = " | ".join(
                f"{m[:10]}={100*sum(r['exact_recovery'] for r in cell if r['method']==m)/args.num_secrets:.0f}%"
                for m in [s[0] for s in solvers]
            )
            print(f"[CenteringAbl {label} h={h_cool} (p={p:.2f})]: {summary}")

    print(f"[CenteringAbl-{args.mode}] COMPLETE! Saved {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
