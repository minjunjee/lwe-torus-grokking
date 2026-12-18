"""Runner for Pillar 1 experiments (Exp 1, Exp 2, Exp 3A, Exp 3B)."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml
from tqdm import tqdm

from src.cool_solvers import (
    SolverResult,
    compute_step0_snr_diagnostics,
    solve_euclidean_linear,
    solve_euclidean_stepwise,
    solve_joint_torus_opt,
    solve_torus_forward_peeling,
    solve_torus_hybrid,
    solve_torus_score_dual_stepwise,
)
from src.lwe_data import (
    augment_ora_samples,
    compute_gamma_delta,
    generate_ring_lwe_cool,
    generate_synthetic_cool_lwe,
    sample_sparse_secret,
    wrap_q,
)


def evaluate_estimate(s_hat: torch.Tensor, s_true: torch.Tensor) -> Dict[str, float]:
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


def dispatch_solver(
    name: str,
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: int | None,
    secret_type: str,
    hp: Dict[str, Any],
    xtx_cache: torch.Tensor | None = None,
    seed: int = 0,
) -> SolverResult:
    if name == "euclidean_linear":
        assert h_cool is not None
        return solve_euclidean_linear(A_f32, b_i64, q, h_cool, secret_type, xtx_cache=xtx_cache)
    if name == "euclidean_stepwise":
        assert h_cool is not None
        return solve_euclidean_stepwise(
            A_f32, b_i64, q, h_cool, use_dual_algo=False, secret_type=secret_type, xtx_cache=xtx_cache
        )
    if name == "euclidean_dual_stepwise":
        assert h_cool is not None
        return solve_euclidean_stepwise(
            A_f32, b_i64, q, h_cool, use_dual_algo=True, secret_type=secret_type, xtx_cache=xtx_cache
        )
    if name == "torus_score_dual_sw":
        assert h_cool is not None
        return solve_torus_score_dual_stepwise(A_f32, b_i64, q, h_cool, secret_type=secret_type)
    if name == "torus_forward_peeling":
        return solve_torus_forward_peeling(
            A_f32,
            b_i64,
            q,
            h_cool=h_cool,
            secret_type=secret_type,
            K_cand=int(hp.get("peeling_K_cand", 16)),
            max_polish=int(hp.get("peeling_max_polish", 5)),
        )
    if name == "joint_torus_opt":
        return solve_joint_torus_opt(
            A_f32,
            b_i64,
            q,
            h_cool=h_cool,
            secret_type=secret_type,
            lr=float(hp.get("joint_lr", 0.05)),
            steps=int(hp.get("joint_steps", 120)),
            batch_size=int(hp.get("joint_batch_size", 131072)),
            l1_lambda=float(hp.get("joint_l1_lambda", 0.001)),
            bin_lambda_max=float(hp.get("joint_bin_lambda_max", 0.05)),
            harmonics=tuple(hp.get("joint_harmonics", [1])),
            seed=seed,
        )
    if name == "joint_torus_2harmonic":
        return solve_joint_torus_opt(
            A_f32,
            b_i64,
            q,
            h_cool=h_cool,
            secret_type=secret_type,
            lr=float(hp.get("joint_lr", 0.05)),
            steps=int(hp.get("joint_steps", 120)),
            batch_size=int(hp.get("joint_batch_size", 131072)),
            l1_lambda=float(hp.get("joint_l1_lambda", 0.001)),
            bin_lambda_max=float(hp.get("joint_bin_lambda_max", 0.05)),
            harmonics=(1, 2),
            seed=seed,
        )
    if name == "torus_hybrid":
        return solve_torus_hybrid(
            A_f32,
            b_i64,
            q,
            h_cool=h_cool,
            secret_type=secret_type,
            K_cand=int(hp.get("peeling_K_cand", 16)),
            max_polish=int(hp.get("peeling_max_polish", 5)),
            lr=float(hp.get("joint_lr", 0.05)),
            steps=int(hp.get("joint_steps", 120)),
            batch_size=int(hp.get("joint_batch_size", 131072)),
            l1_lambda=float(hp.get("joint_l1_lambda", 0.001)),
            bin_lambda_max=float(hp.get("joint_bin_lambda_max", 0.05)),
            harmonics=tuple(hp.get("joint_harmonics", [1])),
            seed=seed,
        )
    raise ValueError(f"Unknown solver name={name!r}")


def write_csv_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def load_existing_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_exp1_main(cfg: Dict[str, Any], device: str, max_m: int | None = None) -> None:
    from src.cool_solvers import _chunked_xtx_f64

    seed_base = int(cfg["global"]["seed_base"])
    num_secrets = int(cfg["global"]["num_secrets"])
    hp = cfg["solvers"]["hyperparams"]
    methods = list(cfg["solvers"]["baselines"]) + list(cfg["solvers"]["proposed"])
    out_path = Path("results/summaries/exp1_main.csv")

    rows: List[Dict[str, Any]] = load_existing_csv(out_path)
    done_cells = {
        (str(r["setting"]), str(r["secret_type"]), float(r["sigma_cool_ratio"]), int(r["h_cool"]), int(r["m"]))
        for r in rows
    }
    if done_cells:
        print(f"[Exp1] Resuming with {len(done_cells)} completed cells ({len(rows)} existing rows)")
    e1 = cfg["exp1_main"]

    # Build unified task list for Setting A (binary & ternary), Setting B (binary), Setting C (phase diagram)
    tasks = []
    # Setting A
    sA = e1["setting_A_256_20"]
    kA = int(sA["n"]) - int(sA["c_cruel"])
    for m in sA["sample_budgets_m"]:
        if max_m is not None and m > max_m:
            continue
        for h in sA["binary_h_cool"]:
            tasks.append(("setting_A_256_20", "binary", kA, sA["log2_q"], sA["q"], sA["sigma_cool_ratio"], sA["sigma_e_ratio"], h, m, methods))
        for h in sA["ternary_h_cool"]:
            # For ternary, skip binary-only euclidean_dual_stepwise duplicate and keep linear/stepwise + all torus
            t_methods = [nm for nm in methods if nm != "euclidean_dual_stepwise"]
            tasks.append(("setting_A_256_20", "ternary", kA, sA["log2_q"], sA["q"], sA["sigma_cool_ratio"], sA["sigma_e_ratio"], h, m, t_methods))
    # High-density 10M frontier cells (matches 2604.03903 Table 18 high-m frontier)
    if max_m is None or max_m >= 10_000_000:
        for h in sA.get("frontier_10m_binary_h_cool", []):
            tasks.append(("setting_A_256_20", "binary", kA, sA["log2_q"], sA["q"], sA["sigma_cool_ratio"], sA["sigma_e_ratio"], h, 10_000_000, methods))
        t_methods = [nm for nm in methods if nm != "euclidean_dual_stepwise"]
        for h in sA.get("frontier_10m_ternary_h_cool", []):
            tasks.append(("setting_A_256_20", "ternary", kA, sA["log2_q"], sA["q"], sA["sigma_cool_ratio"], sA["sigma_e_ratio"], h, 10_000_000, t_methods))

    # Setting B
    sB = e1["setting_B_256_12"]
    kB = int(sB["n"]) - int(sB["c_cruel"])
    for m in sB["sample_budgets_m"]:
        if max_m is not None and m > max_m:
            continue
        for h in sB["binary_h_cool"]:
            tasks.append(("setting_B_256_12", "binary", kB, sB["log2_q"], sB["q"], sB["sigma_cool_ratio"], sB["sigma_e_ratio"], h, m, methods))

    # Setting C (Phase Diagram)
    sC = e1["setting_C_phase_diagram"]
    c_methods = [
        "euclidean_dual_stepwise",
        "torus_score_dual_sw",
        "torus_forward_peeling",
        "joint_torus_opt",
        "joint_torus_2harmonic",
        "torus_hybrid",
    ]
    for m in sC["sample_budgets_m"]:
        if max_m is not None and m > max_m:
            continue
        for scr in sC["sigma_cool_ratios"]:
            for h in sC["binary_h_cool"]:
                tasks.append(("setting_C_phase", "binary", sC["k_cool"], sC["log2_q"], sC["q"], scr, sC["sigma_e_ratio"], h, m, c_methods))

    for setting, stype, k, log2_q, q, scr, ser, h_cool, m, cell_methods in tqdm(tasks, desc="Exp1"):
        if (str(setting), str(stype), float(scr), int(h_cool), int(m)) in done_cells:
            continue
        sigma_tot_q, gamma, delta = compute_gamma_delta(h_cool, scr, ser)
        for sid in range(num_secrets):
            sec_seed = seed_base + sid * 1009 + h_cool * 31 + (0 if stype == "binary" else 77777)
            data_seed = sec_seed * 17 + m
            s_true = sample_sparse_secret(k, h_cool, secret_type=stype, seed=sec_seed, device=device)
            A_f32, b_i64 = generate_synthetic_cool_lwe(m, k, q, scr, ser, s_true, seed=data_seed, device=device)

            snr_diag = compute_step0_snr_diagnostics(A_f32, b_i64, s_true, q)
            need_xtx = any(nm.startswith("euclidean_") for nm in cell_methods)
            xtx_cache = _chunked_xtx_f64(A_f32) if need_xtx else None

            for nm in cell_methods:
                res = dispatch_solver(nm, A_f32, b_i64, q, h_cool, stype, hp, xtx_cache=xtx_cache, seed=sec_seed)
                ev = evaluate_estimate(res.s_hat, s_true)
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
            del A_f32, b_i64, xtx_cache
            torch.cuda.empty_cache()
        # Flush incrementally so progress is never lost
        write_csv_rows(out_path, rows)

    print(f"[Exp1] Saved {len(rows)} rows to {out_path}")


def run_exp1_unknown_h(cfg: Dict[str, Any], device: str) -> None:
    seed_base = int(cfg["global"]["seed_base"])
    num_secrets = int(cfg["global"]["num_secrets"])
    hp = cfg["solvers"]["hyperparams"]
    u_cfg = cfg["exp1_unknown_h"]
    sA = cfg["exp1_main"][u_cfg["setting_ref"]]
    k = int(sA["n"]) - int(sA["c_cruel"])
    q = int(sA["q"])
    scr = float(sA["sigma_cool_ratio"])
    ser = float(sA["sigma_e_ratio"])

    rows: List[Dict[str, Any]] = []
    out_path = Path("results/summaries/exp1_unknown_h.csv")

    for m in u_cfg["sample_budgets_m"]:
        for h_cool in u_cfg["binary_h_cool"]:
            for sid in range(num_secrets):
                sec_seed = seed_base + 50000 + sid * 1009 + h_cool * 31
                s_true = sample_sparse_secret(k, h_cool, "binary", seed=sec_seed, device=device)
                A_f32, b_i64 = generate_synthetic_cool_lwe(m, k, q, scr, ser, s_true, seed=sec_seed * 13 + m, device=device)
                for rule in u_cfg["stopping_rules"]:
                    res = solve_torus_forward_peeling(
                        A_f32,
                        b_i64,
                        q,
                        h_cool=None,
                        secret_type="binary",
                        K_cand=int(hp.get("peeling_K_cand", 16)),
                        max_polish=int(hp.get("peeling_max_polish", 5)),
                        stopping_rule=rule,
                    )
                    ev = evaluate_estimate(res.s_hat, s_true)
                    rows.append(
                        {
                            "k": k,
                            "q": q,
                            "h_true": h_cool,
                            "h_est": int(res.extra.get("est_h", 0)),
                            "m": m,
                            "stopping_rule": rule,
                            "secret_id": sid,
                            "exact_recovery": int(ev["exact_recovery"]),
                            "hamming_error": int(ev["hamming_error"]),
                            "f1_score": round(ev["f1_score"], 5),
                            "R_bar_final": round(res.r_bar_final, 6),
                            "wall_time_sec": round(res.wall_time_sec, 4),
                        }
                    )
                del A_f32, b_i64
                torch.cuda.empty_cache()
        write_csv_rows(out_path, rows)

    print(f"[Exp1-UnknownH] Saved {len(rows)} rows to {out_path}")


def run_exp2_ora_audit(cfg: Dict[str, Any], device: str) -> None:
    from src.cool_solvers import _chunked_xtx_f64

    seed_base = int(cfg["global"]["seed_base"])
    num_secrets = int(cfg["global"]["num_secrets"])
    hp = cfg["solvers"]["hyperparams"]
    e2 = cfg["exp2_ora_audit"]
    k = int(e2["k_cool"])
    q = int(e2["q"])
    scr = float(e2["sigma_cool_ratio"])
    methods = list(e2["solvers"])
    out_path = Path("results/summaries/exp2_ora_audit.csv")

    rows: List[Dict[str, Any]] = load_existing_csv(out_path)
    done_cells = {
        (round(float(r["sigma_e_ratio"]), 4), int(r["h_cool"]), int(r["m0"]))
        for r in rows
    }
    if done_cells:
        print(f"[Exp2-ORA] Resuming with {len(done_cells)} completed cells ({len(rows)} existing rows)")
    combos = [
        (ser, h_cool, m0)
        for ser in e2["sigma_e_ratios"]
        for h_cool in e2["h_cool"]
        for m0 in e2["base_m0"]
    ]
    for ser, h_cool, m0 in tqdm(combos, desc="Exp2-ORA"):
        if (round(float(ser), 4), int(h_cool), int(m0)) in done_cells:
            continue
        _, gamma, _ = compute_gamma_delta(h_cool, scr, ser)
        for sid in range(num_secrets):
            sec_seed = seed_base + 90000 + sid * 1009 + h_cool * 31
            s_true = sample_sparse_secret(k, h_cool, "binary", seed=sec_seed, device=device)
            A0, b0 = generate_synthetic_cool_lwe(m0, k, q, scr, ser, s_true, seed=sec_seed * 19 + m0, device=device)
            for mode in e2["augmentation_modes"]:
                if mode == "oracle_fresh_4x":
                    A_use, b_use = generate_synthetic_cool_lwe(
                        4 * m0, k, q, scr, ser, s_true, seed=sec_seed * 23 + 4 * m0, device=device
                    )
                else:
                    A_use, b_use = augment_ora_samples(A0, b0, q, mode=mode, seed=sec_seed + 123)
                xtx = _chunked_xtx_f64(A_use) if "euclidean_dual_stepwise" in methods else None
                for nm in methods:
                    res = dispatch_solver(nm, A_use, b_use, q, h_cool, "binary", hp, xtx_cache=xtx, seed=sec_seed)
                    ev = evaluate_estimate(res.s_hat, s_true)
                    rows.append(
                        {
                            "k": k,
                            "q": q,
                            "sigma_cool_ratio": scr,
                            "sigma_e_ratio": ser,
                            "gamma_base": round(gamma, 5),
                            "h_cool": h_cool,
                            "m0": m0,
                            "m_eff": A_use.shape[0],
                            "aug_mode": mode,
                            "method": nm,
                            "secret_id": sid,
                            "exact_recovery": int(ev["exact_recovery"]),
                            "hamming_error": int(ev["hamming_error"]),
                            "f1_score": round(ev["f1_score"], 5),
                            "R_bar_init": round(res.r_bar_init, 6),
                            "R_bar_final": round(res.r_bar_final, 6),
                            "wall_time_sec": round(res.wall_time_sec, 4),
                        }
                    )
                if mode != "none_1x":
                    del A_use, b_use
                del xtx
                torch.cuda.empty_cache()
            del A0, b0
            torch.cuda.empty_cache()
        write_csv_rows(out_path, rows)

    print(f"[Exp2-ORA] Saved {len(rows)} rows to {out_path}")


def run_exp3_ring_lwe(cfg: Dict[str, Any], device: str) -> None:
    from src.cool_solvers import _chunked_xtx_f64

    seed_base = int(cfg["global"]["seed_base"])
    num_secrets = int(cfg["global"]["num_secrets"])
    hp = cfg["solvers"]["hyperparams"]
    e3 = cfg["exp3_ring_lwe"]
    q = int(e3["q"])
    scr = float(e3["sigma_cool_ratio"])
    ser = float(e3["sigma_e_ratio"])
    methods = list(e3["solvers"])
    out_path = Path("results/summaries/exp3_ring_lwe.csv")

    rows: List[Dict[str, Any]] = load_existing_csv(out_path)
    done_cells = {
        (int(r["n"]), int(r["c_cruel"]), int(r["h_cool"]), int(r["m"]))
        for r in rows
    }
    if done_cells:
        print(f"[Exp3A-RingLWE] Resuming with {len(done_cells)} completed cells ({len(rows)} existing rows)")
    combos = [
        (n, c_ratio, h_cool, m)
        for n in e3["dimensions_n"]
        for c_ratio in [0.0, float(e3["c_cruel_ratio"])]
        for h_cool in e3["binary_h_cool"]
        for m in e3["sample_budgets_m"]
        if h_cool < n - int(round(n * c_ratio))
    ]
    for n, c_ratio, h_cool, m in tqdm(combos, desc="Exp3A-RingLWE"):
        c_cruel = int(round(n * c_ratio))
        if (int(n), int(c_cruel), int(h_cool), int(m)) in done_cells:
            continue
        k = n - c_cruel
        for sid in range(num_secrets):
            sec_seed = seed_base + 120000 + sid * 1009 + n * 7 + h_cool * 31
            s_true = sample_sparse_secret(k, h_cool, "binary", seed=sec_seed, device=device)
            A_f32, b_i64 = generate_ring_lwe_cool(
                m, n, q, scr, ser, s_true, c_cruel=c_cruel, seed=sec_seed * 29 + m, device=device
            )
            xtx = _chunked_xtx_f64(A_f32) if "euclidean_dual_stepwise" in methods else None
            for nm in methods:
                res = dispatch_solver(nm, A_f32, b_i64, q, h_cool, "binary", hp, xtx_cache=xtx, seed=sec_seed)
                ev = evaluate_estimate(res.s_hat, s_true)
                rows.append(
                    {
                        "n": n,
                        "c_cruel": c_cruel,
                        "k": k,
                        "q": q,
                        "h_cool": h_cool,
                        "m": m,
                        "method": nm,
                        "secret_id": sid,
                        "exact_recovery": int(ev["exact_recovery"]),
                        "hamming_error": int(ev["hamming_error"]),
                        "f1_score": round(ev["f1_score"], 5),
                        "R_bar_init": round(res.r_bar_init, 6),
                        "R_bar_final": round(res.r_bar_final, 6),
                        "wall_time_sec": round(res.wall_time_sec, 4),
                    }
                )
            del A_f32, b_i64, xtx
            torch.cuda.empty_cache()
        write_csv_rows(out_path, rows)

    print(f"[Exp3A-RingLWE] Saved {len(rows)} rows to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pillar1_torus_sweep.yaml")
    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        choices=["exp1_main", "exp1_unknown_h", "exp2_ora_audit", "exp3_ring_lwe"],
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-m", type=int, default=None, help="Optional cap on sample budget m")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.exp == "exp1_main":
        run_exp1_main(cfg, args.device, max_m=args.max_m)
    elif args.exp == "exp1_unknown_h":
        run_exp1_unknown_h(cfg, args.device)
    elif args.exp == "exp2_ora_audit":
        run_exp2_ora_audit(cfg, args.device)
    elif args.exp == "exp3_ring_lwe":
        run_exp3_ring_lwe(cfg, args.device)


if __name__ == "__main__":
    main()
