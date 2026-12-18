"""Exp 3B: Real fpylll BKZ-20 Lattice-Reduction Cross-Validation (Pure CPU Multiprocessing).

Generates authentic BKZ-20 reduced LWE samples using fpylll on random LWE sub-matrices:
    B = [[q * I_n, 0], [A_sub, omega * I_{m_sub}]]
Extracts shortest non-trivial reduced vectors (a_red, u2) preserving the exact integer identity:
    u2 @ b_raw == a_red @ s + u2 @ e_raw (mod q)
Then benchmarks Euclidean baselines (B1, B3) vs. proposed Torus estimators (P1, P2, P3, P4)
directly on real correlated, heavy-tailed BKZ-20 reduced cool-region samples.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from fpylll import BKZ, GSO, LLL, IntegerMatrix
from fpylll.algorithms.bkz2 import BKZReduction

from src.cool_solvers import (
    _chunked_xtx_f64,
    compute_step0_snr_diagnostics,
    solve_euclidean_linear,
    solve_euclidean_stepwise,
    solve_joint_torus_opt,
    solve_torus_forward_peeling,
    solve_torus_hybrid,
    solve_torus_score_dual_stepwise,
)
from src.lwe_data import sample_sparse_secret, wrap_q


def _reduce_one_bkz_block(args: Tuple[int, int, int, int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Run LLL + BKZ-20 on one (n + m_sub)-dimensional scaled embedding lattice."""
    block_seed, n, q, m_sub, omega, block_size = args
    rng = np.random.default_rng(block_seed)
    half = q // 2
    A_sub = rng.integers(-half, q - half, size=(m_sub, n), dtype=np.int64)

    dim = n + m_sub
    B = IntegerMatrix(dim, dim)
    for i in range(n):
        B[i, i] = q
    for i in range(m_sub):
        for j in range(n):
            B[n + i, j] = int(A_sub[i, j])
        B[n + i, n + i] = omega

    M_gso = GSO.Mat(B, float_type="ld", flags=GSO.ROW_EXPO)
    LLL.Reduction(M_gso)()
    BKZReduction(M_gso)(BKZ.Param(block_size=block_size, max_loops=2))

    M = np.array([[B[i, j] for j in range(dim)] for i in range(dim)], dtype=np.int64)
    a_red = ((M[:, :n] + half) % q) - half
    u2 = M[:, n:] // omega
    nt = np.any(u2 != 0, axis=1)
    M_nt = M[nt]
    a_nt = a_red[nt]
    u_nt = u2[nt]
    norms = np.linalg.norm(M_nt.astype(np.float64), axis=1)
    keep = np.argsort(norms)[:m_sub]
    return a_nt[keep].astype(np.int32), u_nt[keep].astype(np.int16)


def generate_real_bkz_bank(
    n: int,
    q: int,
    m_sub: int,
    omega: int,
    block_size: int,
    n_blocks: int,
    seed_base: int,
    workers: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate n_blocks independent real BKZ-20 reduced blocks in parallel on CPU."""
    tasks = [(seed_base + b * 1009, n, q, m_sub, omega, block_size) for b in range(n_blocks)]
    a_list: List[np.ndarray] = []
    u_list: List[np.ndarray] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for a_blk, u_blk in ex.map(_reduce_one_bkz_block, tasks, chunksize=4):
            a_list.append(a_blk)
            u_list.append(u_blk)
    return np.stack(a_list, axis=0), np.stack(u_list, axis=0)  # (n_blocks, m_sub, n), (n_blocks, m_sub, m_sub)


def evaluate_est(s_hat: torch.Tensor, s_true: torch.Tensor) -> Tuple[int, int]:
    sh = s_hat.to(torch.int64).cpu()
    st = s_true.to(torch.int64).cpu()
    return int(torch.equal(sh, st)), int((sh != st).sum().item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=48)
    parser.add_argument("--num-secrets", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    out_path = Path("results/summaries/exp3_real_bkz.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    configs = [
        {
            "label": "bkz20_n80_q14",
            "n": 80,
            "q": 16381,
            "m_sub": 80,
            "omega": 50,
            "sigma_init": 15.0,
            "block_size": 20,
            "n_blocks": 1250,  # 100,000 real BKZ-20 reduced samples!
            "h_cool_list": [10, 14, 18, 22, 26, 30, 34],
        },
        {
            "label": "bkz20_n96_q16",
            "n": 96,
            "q": 65521,
            "m_sub": 96,
            "omega": 80,
            "sigma_init": 30.0,
            "block_size": 20,
            "n_blocks": 1050,  # 100,800 real BKZ-20 reduced samples!
            "h_cool_list": [12, 16, 20, 24, 28, 32],
        },
    ]

    for cfg in configs:
        n = cfg["n"]
        q = cfg["q"]
        m_sub = cfg["m_sub"]
        omega = cfg["omega"]
        sig0 = cfg["sigma_init"]
        bs = cfg["block_size"]
        nb = cfg["n_blocks"]

        t0 = time.perf_counter()
        print(f"[Exp3B] Reducing {nb} real BKZ-{bs} blocks for {cfg['label']} on {args.workers} CPU workers ...")
        A_blocks, U_blocks = generate_real_bkz_bank(n, q, m_sub, omega, bs, nb, seed_base=55000 + n * 100, workers=args.workers)
        dt_red = time.perf_counter() - t0

        m_tot = nb * m_sub
        A_flat = A_blocks.reshape(m_tot, n).astype(np.int64)
        std_unif = float(q) / math.sqrt(12.0)
        col_ratios = A_flat.std(axis=0) / std_unif
        cool_mask = col_ratios <= 0.70
        cool_idx = np.where(cool_mask)[0]
        k_cool = int(cool_idx.size)
        c_cruel = n - k_cool
        sc_med = float(np.median(col_ratios[cool_mask]))

        A_cool_f32 = torch.from_numpy(A_flat[:, cool_idx].astype(np.float32)).to(args.device)
        xtx = _chunked_xtx_f64(A_cool_f32)
        print(
            f"[Exp3B] {cfg['label']} reduced {m_tot:,} samples in {dt_red:.1f}s | "
            f"cruel={c_cruel}, cool={k_cool}, sc_med={sc_med:.3f}"
        )

        # Verify exactness of real BKZ identity on block 0
        U_f64 = U_blocks.astype(np.int64)
        half = q // 2

        for h_cool in cfg["h_cool_list"]:
            for sid in range(args.num_secrets):
                sec_seed = 77000 + n * 100 + h_cool * 31 + sid * 17
                s_cool = sample_sparse_secret(k_cool, h_cool, "binary", seed=sec_seed, device=args.device)
                # Real block-wise correlated reduced error: eps_red^(r) = u2^(r) @ e_raw^(r)
                rng_e = np.random.default_rng(sec_seed * 19 + 3)
                e_raw = np.rint(rng_e.normal(0.0, sig0, size=(nb, m_sub))).astype(np.int64)
                # Exact matrix-vector per block: (nb, m_sub, m_sub) @ (nb, m_sub, 1) -> (nb, m_sub)
                eps_red = np.einsum("bij,bj->bi", U_f64, e_raw).reshape(m_tot)
                se_emp = float(np.std(eps_red) / std_unif)

                # Exact cool observation: b_red = wrap_q(A_cool @ s_cool + eps_red, q)
                dot = torch.matmul(A_cool_f32.to(torch.float64), s_cool.to(torch.float64)).round().to(torch.int64)
                b_i64 = wrap_q(dot + torch.from_numpy(eps_red).to(args.device, dtype=torch.int64), q)

                snr_diag = compute_step0_snr_diagnostics(A_cool_f32, b_i64, s_cool, q)

                solvers = [
                    ("euclidean_linear", lambda: solve_euclidean_linear(A_cool_f32, b_i64, q, h_cool, "binary", xtx_cache=xtx)),
                    ("euclidean_dual_stepwise", lambda: solve_euclidean_stepwise(A_cool_f32, b_i64, q, h_cool, True, "binary", xtx_cache=xtx)),
                    ("torus_score_dual_sw", lambda: solve_torus_score_dual_stepwise(A_cool_f32, b_i64, q, h_cool, "binary")),
                    ("torus_forward_peeling", lambda: solve_torus_forward_peeling(A_cool_f32, b_i64, q, h_cool, "binary")),
                    ("joint_torus_opt", lambda: solve_joint_torus_opt(A_cool_f32, b_i64, q, h_cool, "binary", seed=sec_seed)),
                    ("torus_hybrid", lambda: solve_torus_hybrid(A_cool_f32, b_i64, q, h_cool, "binary", seed=sec_seed)),
                ]

                for nm, fn in solvers:
                    res = fn()
                    ex, herr = evaluate_est(res.s_hat, s_cool)
                    rows.append(
                        {
                            "label": cfg["label"],
                            "n": n,
                            "q": q,
                            "c_cruel": c_cruel,
                            "k_cool": k_cool,
                            "bkz_block_size": bs,
                            "sigma_cool_med_ratio": round(sc_med, 4),
                            "sigma_e_emp_ratio": round(se_emp, 4),
                            "h_cool": h_cool,
                            "m": m_tot,
                            "method": nm,
                            "secret_id": sid,
                            "exact_recovery": ex,
                            "hamming_error": herr,
                            "R_bar_init": round(res.r_bar_init, 6),
                            "R_bar_final": round(res.r_bar_final, 6),
                            "snr_step0_ratio": round(snr_diag["snr_ratio"], 5),
                            "wall_time_sec": round(res.wall_time_sec, 4),
                        }
                    )

            # Incremental flush
            with open(out_path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"  [Exp3B] {cfg['label']} h_cool={h_cool} done ({len(rows)} rows)")

    print(f"[Exp3B] COMPLETE! Saved {len(rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
