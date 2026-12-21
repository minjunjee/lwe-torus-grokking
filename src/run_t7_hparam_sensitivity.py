"""T7: One-at-a-time Hyperparameter Sensitivity Sweep for P2, P3, and P4.

Defaults:
    peeling_K_cand = 16, hybrid_conf_thresh = 0.65,
    joint_bin_lambda_max = 0.05, joint_steps = 120, joint_l1_lambda = 0.001

Cells (20 seeds each):
    1. setting_A_bin_2M_h68  (k=222, q=2^20, binary, m=2M, h=68)
    2. setting_A_bin_2M_h76  (k=222, q=2^20, binary, m=2M, h=76)
    3. setting_A_ter_2M_h64  (k=222, q=2^20, ternary, m=2M, h=64)
    4. setting_C_sc030_500K_h60 (k=128, q=2^16, binary, sigma_cool=0.30, sigma_e=0.80, m=500K, h=60)

Output:
    results/summaries/exp1_hparam_sensitivity.csv
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from src.cool_solvers import (
    solve_joint_torus_opt,
    solve_torus_forward_peeling,
    solve_torus_hybrid,
)
from src.lwe_data import generate_synthetic_cool_lwe, sample_sparse_secret


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-secrets", type=int, default=20)
    args = parser.parse_args()

    out_path = Path("results/summaries/exp1_hparam_sensitivity.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seed_base = 42

    cells = [
        ("setting_A_bin_2M_h68", "binary", 222, 1048576, 0.23, 0.90, 68, 2_000_000, 0),
        ("setting_A_bin_2M_h76", "binary", 222, 1048576, 0.23, 0.90, 76, 2_000_000, 0),
        ("setting_A_ter_2M_h64", "ternary", 222, 1048576, 0.23, 0.90, 64, 2_000_000, 77777),
        ("setting_C_sc030_500K_h60", "binary", 128, 65536, 0.30, 0.80, 60, 500_000, 5555),
    ]

    sweeps = [
        ("K_cand", [8, 16, 32], ["torus_forward_peeling", "torus_hybrid"]),
        ("conf_thresh", [0.55, 0.65, 0.75], ["torus_hybrid"]),
        ("bin_lambda_max", [0.02, 0.05, 0.10], ["joint_torus_opt", "torus_hybrid"]),
        ("joint_steps", [60, 120, 240], ["joint_torus_opt", "torus_hybrid"]),
        ("l1_lambda", [0.0, 0.001, 0.01], ["joint_torus_opt", "torus_hybrid"]),
    ]

    rows: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    for cname, stype, k, q, scr, ser, h_cool, m, seed_off in cells:
        agg: Dict[tuple[str, str, float], Dict[str, float]] = {}
        for sid in range(args.num_secrets):
            sec_seed = seed_base + sid * 1009 + h_cool * 31 + seed_off
            data_seed = sec_seed * 17 + m
            s_true = sample_sparse_secret(k, h_cool, secret_type=stype, seed=sec_seed, device=args.device)
            A_f32, b_i64 = generate_synthetic_cool_lwe(m, k, q, scr, ser, s_true, seed=data_seed, device=args.device)

            for pname, pvals, solvers in sweeps:
                for pval in pvals:
                    kw = {
                        "K_cand": 16,
                        "conf_thresh": 0.65,
                        "bin_lambda_max": 0.05,
                        "steps": 120,
                        "l1_lambda": 0.001,
                    }
                    if pname == "K_cand":
                        kw["K_cand"] = int(pval)
                    elif pname == "conf_thresh":
                        kw["conf_thresh"] = float(pval)
                    elif pname == "bin_lambda_max":
                        kw["bin_lambda_max"] = float(pval)
                    elif pname == "joint_steps":
                        kw["steps"] = int(pval)
                    elif pname == "l1_lambda":
                        kw["l1_lambda"] = float(pval)

                    for sname in solvers:
                        if sname == "torus_forward_peeling":
                            res = solve_torus_forward_peeling(A_f32, b_i64, q, h_cool=h_cool, secret_type=stype, K_cand=kw["K_cand"])
                        elif sname == "joint_torus_opt":
                            res = solve_joint_torus_opt(
                                A_f32, b_i64, q, h_cool=h_cool, secret_type=stype,
                                steps=kw["steps"], l1_lambda=kw["l1_lambda"], bin_lambda_max=kw["bin_lambda_max"], seed=sec_seed,
                            )
                        else:
                            res = solve_torus_hybrid(
                                A_f32, b_i64, q, h_cool=h_cool, secret_type=stype,
                                K_cand=kw["K_cand"], conf_thresh=kw["conf_thresh"],
                                steps=kw["steps"], l1_lambda=kw["l1_lambda"], bin_lambda_max=kw["bin_lambda_max"], seed=sec_seed,
                            )
                        ex = int(torch.equal(res.s_hat.cpu(), s_true.cpu()))
                        he = int((res.s_hat.cpu() != s_true.cpu()).sum().item())
                        key = (sname, pname, float(pval))
                        d = agg.setdefault(key, {"exact": 0.0, "herr": 0.0, "time": 0.0, "n": 0.0})
                        d["exact"] += ex
                        d["herr"] += he
                        d["time"] += res.wall_time_sec
                        d["n"] += 1.0

            del A_f32, b_i64
            torch.cuda.empty_cache()

        for (sname, pname, pval), d in sorted(agg.items()):
            rows.append(
                {
                    "cell": cname,
                    "solver": sname,
                    "param": pname,
                    "value": pval,
                    "exact_recovery_count": f"{int(d['exact'])}/{int(d['n'])}",
                    "exact_recovery": int(d["exact"]),
                    "n_seeds": int(d["n"]),
                    "mean_hamming_error": round(d["herr"] / d["n"], 4),
                    "mean_wall_time_sec": round(d["time"] / d["n"], 4),
                }
            )
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[T7] Finished cell {cname} ({len(rows)} rows so far)")

    print(f"[T7] COMPLETE! {len(rows)} rows in {time.perf_counter()-t_all:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
