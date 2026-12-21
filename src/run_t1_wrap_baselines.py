"""T1: Wrap-corrected iterative Euclidean baselines (B5_euc_wrap_iter, B3_wrap, B3_centered_polish).

Reuses the exact same secrets and data seeds as exp1_main.csv and exp1_centering_ablation_tight.csv
for paired comparison. Never modifies existing summary files; writes to:
    results/summaries/exp1_wrap_baselines.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.cool_solvers import (
    SolverResult,
    _chunked_xtx_f64,
    _circular_coherence,
    _matvec_int64,
    _polish_1swap,
    compute_step0_snr_diagnostics,
    solve_euclidean_dual_stepwise_wrap,
    solve_euclidean_wrap_iter,
)
from src.lwe_data import compute_gamma_delta, generate_synthetic_cool_lwe, sample_sparse_secret, wrap_q
from src.run_exp1_centering_ablation import solve_dynamic_centered_stepwise


def solve_b3_centered_polish(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: int,
    xtx_cache: torch.Tensor,
    max_polish: int = 5,
) -> SolverResult:
    """B3_centered_polish: solve_dynamic_centered_stepwise(..., 'euclidean') + existing _polish_1swap."""
    t0 = time.perf_counter()
    base = solve_dynamic_centered_stepwise(A_f32, b_i64, q, h_cool, "euclidean", xtx_cache=xtx_cache)
    s_hat = base.s_hat.clone()
    col_std = A_f32.std(dim=0).clamp_min(1e-8)
    b_cur = wrap_q(b_i64 - _matvec_int64(A_f32, s_hat), q)
    r_cur = _circular_coherence(b_cur, q)
    s_hat, b_cur, r_cur, n_swaps = _polish_1swap(
        A_f32,
        b_i64,
        q,
        s_hat,
        b_cur,
        r_cur,
        col_std,
        h_cool=h_cool,
        secret_type="binary",
        max_polish=max_polish,
    )
    return SolverResult(
        s_hat=s_hat,
        r_bar_init=base.r_bar_init,
        r_bar_final=r_cur,
        wall_time_sec=time.perf_counter() - t0,
        extra={"n_swaps": float(n_swaps)},
    )


def evaluate_est(s_hat: torch.Tensor, s_true: torch.Tensor) -> Dict[str, float]:
    s_h = s_hat.to(torch.int64).cpu()
    s_t = s_true.to(torch.int64).cpu()
    exact = int(torch.equal(s_h, s_t))
    hamming_err = int((s_h != s_t).sum().item())
    tp = int(((s_h == s_t) & (s_t != 0)).sum().item())
    pred_pos = int((s_h != 0).sum().item())
    true_pos = int((s_t != 0).sum().item())
    prec = tp / max(pred_pos, 1)
    rec = tp / max(true_pos, 1)
    f1 = (2.0 * prec * rec) / max(prec + rec, 1e-12)
    return {
        "exact_recovery": float(exact),
        "hamming_error": float(hamming_err),
        "f1_score": float(f1),
    }


def write_csv_atomic(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-secrets", type=int, default=20)
    args = parser.parse_args()

    out_path = Path("results/summaries/exp1_wrap_baselines.csv")
    rows: List[Dict[str, Any]] = []
    seed_base = 42

    # Build exact task list matching exp1_main.csv & exp1_centering_ablation_tight.csv
    tasks = []
    # 1. Setting A Binary (matches Table 1)
    kA, log2_qA, qA, scrA, serA = 222, 20, 1048576, 0.23, 0.90
    for m, h_list in [
        (500_000, [38, 45, 52, 60, 68, 76]),
        (2_000_000, [45, 52, 60, 68, 76]),
        (10_000_000, [52, 60, 68, 76, 84]),
    ]:
        for h in h_list:
            tasks.append(("setting_A_256_20", "binary", kA, log2_qA, qA, scrA, serA, h, m, 0, ["B5_euc_wrap_iter", "B3_wrap", "B3_centered_polish"]))

    # 2. Setting A Ternary (matches Table 3; exclude B3_centered_polish since zero-mean)
    for m, h_list in [
        (1_000_000, [40, 48, 56, 64]),
        (2_000_000, [40, 48, 56, 64]),
        (10_000_000, [48, 56, 64, 72]),
    ]:
        for h in h_list:
            tasks.append(("setting_A_256_20", "ternary", kA, log2_qA, qA, scrA, serA, h, m, 77777, ["B5_euc_wrap_iter", "B3_wrap"]))

    # 3. Tight Centering Decomposition cells (m=500K, exact seeds of exp1_centering_ablation_tight.csv)
    for h in [90, 100, 111]:
        tasks.append(("setting_A_m500K_dense", "binary", kA, log2_qA, qA, scrA, serA, h, 500_000, 0, ["B5_euc_wrap_iter", "B3_wrap", "B3_centered_polish"]))
    for h in [50, 60]:
        tasks.append(("setting_C_sc030_m500K", "binary", 128, 16, 65536, 0.30, 0.80, h, 500_000, 5555, ["B5_euc_wrap_iter", "B3_wrap", "B3_centered_polish"]))

    t_all = time.perf_counter()
    for setting, stype, k, log2_q, q, scr, ser, h_cool, m, seed_off, methods in tasks:
        t_cell = time.perf_counter()
        sigma_tot_q, gamma, _ = compute_gamma_delta(h_cool, scr, ser)
        for sid in range(args.num_secrets):
            sec_seed = seed_base + sid * 1009 + h_cool * 31 + seed_off
            data_seed = sec_seed * 17 + m
            s_true = sample_sparse_secret(k, h_cool, secret_type=stype, seed=sec_seed, device=args.device)
            A_f32, b_i64 = generate_synthetic_cool_lwe(m, k, q, scr, ser, s_true, seed=data_seed, device=args.device)
            snr_diag = compute_step0_snr_diagnostics(A_f32, b_i64, s_true, q)
            xtx = _chunked_xtx_f64(A_f32)

            for nm in methods:
                if nm == "B5_euc_wrap_iter":
                    res = solve_euclidean_wrap_iter(A_f32, b_i64, q, h_cool, secret_type=stype, xtx_cache=xtx)
                elif nm == "B3_wrap":
                    res = solve_euclidean_dual_stepwise_wrap(
                        A_f32, b_i64, q, h_cool, use_dual_algo=True, secret_type=stype, xtx_cache=xtx
                    )
                elif nm == "B3_centered_polish":
                    res = solve_b3_centered_polish(A_f32, b_i64, q, h_cool, xtx_cache=xtx)
                else:
                    raise ValueError(nm)

                ev = evaluate_est(res.s_hat, s_true)
                rows.append(
                    {
                        "setting": setting,
                        "secret_type": stype,
                        "k": k,
                        "log2_q": log2_q,
                        "sigma_cool_ratio": scr,
                        "sigma_e_ratio": ser,
                        "sigma_tot_over_q": round(sigma_tot_q, 5),
                        "gamma": round(gamma, 5),
                        "h_cool": h_cool,
                        "m": m,
                        "method": nm,
                        "secret_id": sid,
                        "exact_recovery": int(ev["exact_recovery"]),
                        "hamming_error": int(ev["hamming_error"]),
                        "f1_score": round(ev["f1_score"], 5),
                        "R_bar_init": round(res.r_bar_init, 6),
                        "R_bar_final": round(res.r_bar_final, 6),
                        "snr_euc": round(snr_diag["snr_euc"], 6),
                        "snr_vm": round(snr_diag["snr_vm"], 6),
                        "snr_step0_ratio": round(snr_diag["snr_ratio"], 5),
                        "wall_time_sec": round(res.wall_time_sec, 4),
                    }
                )
            del A_f32, b_i64, xtx
            torch.cuda.empty_cache()

        write_csv_atomic(out_path, rows)
        cell_rows = [r for r in rows if r["setting"] == setting and r["secret_type"] == stype and r["m"] == m and r["h_cool"] == h_cool]
        summary = " | ".join(
            f"{nm}={sum(r['exact_recovery'] for r in cell_rows if r['method']==nm)}/{args.num_secrets}"
            for nm in methods
        )
        print(f"[T1] {setting} {stype} m={m:,} h={h_cool}: {summary} ({time.perf_counter()-t_cell:.1f}s)")

    print(f"[T1] COMPLETE! {len(rows)} rows in {time.perf_counter()-t_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
