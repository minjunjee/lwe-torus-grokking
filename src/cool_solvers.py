"""Baseline Euclidean (arXiv:2604.03903 Alg. 1) and Proposed Torus-Geometry Cool-Region Solvers."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from src.lwe_data import centered_angles_f32, wrap_q


@dataclass
class SolverResult:
    s_hat: torch.Tensor              # (k,) int64 estimated sparse vector
    r_bar_init: float
    r_bar_final: float
    wall_time_sec: float
    extra: Dict[str, float]


def _chunked_xtx_f64(A_f32: torch.Tensor, chunk_size: int = 500_000) -> torch.Tensor:
    """Compute exact A^T A in float64 (k x k) via chunking to keep memory minimal."""
    m, k = A_f32.shape
    xtx = torch.zeros((k, k), dtype=torch.float64, device=A_f32.device)
    for s in range(0, m, chunk_size):
        e = min(s + chunk_size, m)
        Ac = A_f32[s:e].to(torch.float64)
        xtx.addmm_(Ac.T, Ac)
    return xtx


def _chunked_xty_f64(
    A_f32: torch.Tensor, y_i64: torch.Tensor, active_idx: torch.Tensor, chunk_size: int = 500_000
) -> torch.Tensor:
    """Compute X^T y in float64 for active columns."""
    m = A_f32.shape[0]
    k_act = active_idx.numel()
    xty = torch.zeros((k_act,), dtype=torch.float64, device=A_f32.device)
    for s in range(0, m, chunk_size):
        e = min(s + chunk_size, m)
        Xc = A_f32[s:e, active_idx].to(torch.float64)
        yc = y_i64[s:e].to(torch.float64)
        xty.addmv_(Xc.T, yc)
    return xty


def _chunked_vm_score_f32(
    A_f32: torch.Tensor,
    sin_theta: torch.Tensor,
    active_idx: torch.Tensor,
    col_std: torch.Tensor,
    chunk_size: int = 1_000_000,
) -> torch.Tensor:
    """Compute O(mk) inversion-free Von Mises score (1/m) * (X^T sin(theta)) / col_std."""
    m = A_f32.shape[0]
    k_act = active_idx.numel()
    acc = torch.zeros((k_act,), dtype=torch.float32, device=A_f32.device)
    for s in range(0, m, chunk_size):
        e = min(s + chunk_size, m)
        acc.addmv_(A_f32[s:e, active_idx].T, sin_theta[s:e])
    return acc / (float(m) * col_std[active_idx])


def _matvec_int64(A_f32: torch.Tensor, s_i64: torch.Tensor, chunk_size: int = 1_000_000) -> torch.Tensor:
    """Compute exact integer matrix-vector product A @ s in float64 chunks (avoids full float64 matrix allocation)."""
    m = A_f32.shape[0]
    out = torch.empty(m, dtype=torch.int64, device=A_f32.device)
    s_f64 = s_i64.to(torch.float64)
    for st in range(0, m, chunk_size):
        en = min(st + chunk_size, m)
        out[st:en] = torch.mv(A_f32[st:en].to(torch.float64), s_f64).round().to(torch.int64)
    return out


def _circular_coherence(b_i64: torch.Tensor, q: int) -> float:
    """Compute observable circular coherence R_bar(b) = mean(cos(2*pi*b/q))."""
    return float(torch.cos(centered_angles_f32(b_i64, q)).mean().item())


def _batch_coherence_after_peel(
    theta_cur: torch.Tensor,
    A_f32: torch.Tensor,
    cand_cols: torch.Tensor,
    signs: Sequence[int],
    q: int,
    chunk_size: int = 500_000,
) -> Tuple[float, int, int]:
    """Evaluate exact R_bar(b - sig * A[:, j]) for all (j in cand_cols, sig in signs) without OOM."""
    m = theta_cur.shape[0]
    scale = (2.0 * math.pi) / float(q)
    n_c = cand_cols.numel()
    n_s = len(signs)
    sums = torch.zeros((n_s, n_c), dtype=torch.float64, device=theta_cur.device)
    signs_t = torch.tensor(signs, dtype=torch.float32, device=theta_cur.device)

    for s in range(0, m, chunk_size):
        e = min(s + chunk_size, m)
        th = theta_cur[s:e].unsqueeze(1)  # (bs, 1)
        phi_c = (A_f32[s:e, cand_cols].to(torch.float64) * scale).to(torch.float32)  # (bs, n_c)
        for si in range(n_s):
            sums[si] += torch.cos(th - signs_t[si] * phi_c).sum(dim=0, dtype=torch.float64)

    means = sums / float(m)
    flat_idx = int(torch.argmax(means).item())
    best_si = flat_idx // n_c
    best_ci = flat_idx % n_c
    return float(means[best_si, best_ci].item()), int(cand_cols[best_ci].item()), int(signs[best_si])


def compute_step0_snr_diagnostics(
    A_f32: torch.Tensor, b_i64: torch.Tensor, s_true: torch.Tensor, q: int
) -> Dict[str, float]:
    """Compute exact Step-0 per-sample empirical SNR of Euclidean correlation vs Von Mises score (Theorem 3.2)."""
    m, k = A_f32.shape
    s_t = s_true.to(A_f32.device)
    active_mask = s_t != 0
    zero_mask = s_t == 0
    if active_mask.sum() == 0 or zero_mask.sum() == 0:
        return {"ols_mean_active": float("nan"), "snr_euc": float("nan"), "snr_vm": float("nan"), "snr_ratio": float("nan")}

    y_f64 = b_i64.to(torch.float64)
    sin_th_f64 = torch.sin(centered_angles_f32(b_i64, q)).to(torch.float64)

    col_sum = torch.zeros(k, dtype=torch.float64, device=A_f32.device)
    col_sq_sum = torch.zeros(k, dtype=torch.float64, device=A_f32.device)
    euc_sum = torch.zeros(k, dtype=torch.float64, device=A_f32.device)
    vm_sum = torch.zeros(k, dtype=torch.float64, device=A_f32.device)
    y_sq_mean = float((y_f64 * y_f64).mean().item())
    sin_sq_mean = float((sin_th_f64 * sin_th_f64).mean().item())

    chunk = 500_000
    for s in range(0, m, chunk):
        e = min(s + chunk, m)
        Ac = A_f32[s:e].to(torch.float64)
        col_sum += Ac.sum(dim=0)
        col_sq_sum += (Ac * Ac).sum(dim=0)
        euc_sum.addmv_(Ac.T, y_f64[s:e])
        vm_sum.addmv_(Ac.T, sin_th_f64[s:e])

    col_mean = col_sum / float(m)
    col_var = (col_sq_sum / float(m) - col_mean * col_mean).clamp_min(1e-8)

    euc_mean = euc_sum / float(m)       # E[a_j * y]
    vm_mean = vm_sum / float(m)         # E[a_j * sin(theta)]
    ols_coef = euc_mean / col_var

    s_sign = torch.sign(s_t[active_mask].to(torch.float64))
    mu_ols = float((ols_coef[active_mask] * s_sign).mean().item())
    mu_euc = float((euc_mean[active_mask] * s_sign).mean().item())
    mu_vm = float((vm_mean[active_mask] * s_sign).mean().item())

    # Exact per-sample null variance: Var(a_j * y | s_j=0) = E[a_j^2] * E[y^2]
    sigma_a2 = float(col_var[zero_mask].mean().item())
    var_euc_per_sample = sigma_a2 * y_sq_mean
    var_vm_per_sample = sigma_a2 * sin_sq_mean

    snr_euc = (mu_euc ** 2) / max(var_euc_per_sample, 1e-30)
    snr_vm = (mu_vm ** 2) / max(var_vm_per_sample, 1e-30)

    return {
        "ols_mean_active": mu_ols,
        "snr_euc": snr_euc,
        "snr_vm": snr_vm,
        "snr_ratio": snr_vm / max(snr_euc, 1e-30),
    }


def solve_euclidean_linear(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: int,
    secret_type: str = "binary",
    xtx_cache: Optional[torch.Tensor] = None,
) -> SolverResult:
    """B1: Single-shot Euclidean linear regression (Wenger et al., IEEE S&P 2025 baseline)."""
    t0 = time.perf_counter()
    dev = A_f32.device
    _, k = A_f32.shape
    r_init = _circular_coherence(b_i64, q)

    xtx = xtx_cache if xtx_cache is not None else _chunked_xtx_f64(A_f32)
    all_idx = torch.arange(k, device=dev)
    xty = _chunked_xty_f64(A_f32, b_i64, all_idx)
    eye = torch.eye(k, dtype=torch.float64, device=dev) * 1e-8
    coef = torch.linalg.solve(xtx + eye, xty)

    s_hat = torch.zeros(k, dtype=torch.int64, device=dev)
    if secret_type == "binary":
        top_idx = torch.topk(coef, h_cool).indices
        s_hat[top_idx] = 1
    else:
        top_idx = torch.topk(coef.abs(), h_cool).indices
        s_hat[top_idx] = torch.where(coef[top_idx] >= 0, 1, -1).to(torch.int64)

    res = wrap_q(b_i64 - _matvec_int64(A_f32, s_hat), q)
    r_fin = _circular_coherence(res, q)
    return SolverResult(s_hat=s_hat, r_bar_init=r_init, r_bar_final=r_fin, wall_time_sec=time.perf_counter() - t0, extra={})


def solve_euclidean_stepwise(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: int,
    use_dual_algo: bool = True,
    secret_type: str = "binary",
    xtx_cache: Optional[torch.Tensor] = None,
) -> SolverResult:
    """B2 (use_dual_algo=False) & B3 (use_dual_algo=True): Verbatim arXiv:2604.03903 Algorithm 1."""
    t0 = time.perf_counter()
    dev = A_f32.device
    m, k = A_f32.shape
    r_init = _circular_coherence(b_i64, q)

    # For ternary, binary (1 - s) dual flip does not apply; fall back to backward elimination.
    effective_dual = bool(use_dual_algo and secret_type == "binary")

    xtx_full = xtx_cache if xtx_cache is not None else _chunked_xtx_f64(A_f32)

    g = torch.zeros(k, dtype=torch.int64, device=dev)
    active = torch.ones(k, dtype=torch.bool, device=dev)
    b_primal = b_i64.clone()
    ones = int(h_cool)
    zeros = int(k - h_cool)

    # Maintain running sum of active columns in int64 for O(m) dual updates
    active_sum = None
    if effective_dual:
        active_sum = torch.zeros(m, dtype=torch.int64, device=dev)
        chunk = 500_000
        for s in range(0, m, chunk):
            e = min(s + chunk, m)
            active_sum[s:e] = A_f32[s:e].to(torch.int64).sum(dim=1)

    # Cache X^T b_primal whenever b_primal has not changed (exact same math, ~5x faster!)
    all_idx = torch.arange(k, device=dev)
    xty_primal_full = _chunked_xty_f64(A_f32, b_primal, all_idx)
    primal_dirty = False

    while (effective_dual and int(active.sum().item()) > 0) or (
        (not effective_dual) and int(active.sum().item()) > h_cool
    ):
        use_dual = (ones > zeros) and effective_dual
        active_idx = torch.where(active)[0]

        if use_dual:
            y = wrap_q(active_sum - b_primal, q)
            xty_sub = _chunked_xty_f64(A_f32, y, active_idx)
        else:
            if primal_dirty:
                xty_primal_full = _chunked_xty_f64(A_f32, b_primal, all_idx)
                primal_dirty = False
            xty_sub = xty_primal_full[active_idx]

        xtx_sub = xtx_full[active_idx][:, active_idx]
        eye = torch.eye(active_idx.numel(), dtype=torch.float64, device=dev) * 1e-8
        coef = torch.linalg.solve(xtx_sub + eye, xty_sub)
        max_abs = float(coef.abs().max().item())
        if max_abs > 0.0:
            coef = coef / max_abs

        j_local = int(torch.argmin(coef.abs()).item())
        j_global = int(active_idx[j_local].item())
        active[j_global] = False

        if effective_dual:
            active_sum -= A_f32[:, j_global].to(torch.int64)

        if use_dual:
            b_primal = wrap_q(b_primal - A_f32[:, j_global].to(torch.int64), q)
            primal_dirty = True
            g[j_global] = 1
            ones -= 1
        else:
            zeros -= 1

    if not effective_dual:
        rem_idx = torch.where(active)[0]
        if secret_type == "binary":
            g[rem_idx] = 1
        else:
            # Re-solve OLS on final h_cool active columns to determine exact signs cleanly
            xtx_sub = xtx_full[rem_idx][:, rem_idx]
            xty_sub = _chunked_xty_f64(A_f32, b_primal, rem_idx)
            eye = torch.eye(rem_idx.numel(), dtype=torch.float64, device=dev) * 1e-8
            final_coef = torch.linalg.solve(xtx_sub + eye, xty_sub)
            g[rem_idx] = torch.where(final_coef >= 0, 1, -1).to(torch.int64)

    res = wrap_q(b_i64 - _matvec_int64(A_f32, g), q)
    r_fin = _circular_coherence(res, q)
    return SolverResult(s_hat=g, r_bar_init=r_init, r_bar_final=r_fin, wall_time_sec=time.perf_counter() - t0, extra={})


def _matvec_f64_round_int64(A_f32: torch.Tensor, c_f64: torch.Tensor, chunk_size: int = 1_000_000) -> torch.Tensor:
    """Compute round(A @ c) in float64 chunks -> int64."""
    m = A_f32.shape[0]
    out = torch.empty(m, dtype=torch.int64, device=A_f32.device)
    for st in range(0, m, chunk_size):
        en = min(st + chunk_size, m)
        out[st:en] = torch.mv(A_f32[st:en].to(torch.float64), c_f64).round().to(torch.int64)
    return out


def _wrap_iter_ols_f64(
    A_f32: torch.Tensor,
    y_i64: torch.Tensor,
    q: int,
    active_idx: torch.Tensor,
    xtx_sub: torch.Tensor,
    c_init: torch.Tensor,
    max_iter: int = 20,
    tol: float = 1e-3,
) -> Tuple[torch.Tensor, int]:
    """Iteratively wrap-corrected Euclidean OLS on active columns."""
    dev = A_f32.device
    n_act = int(active_idx.numel())
    eye = torch.eye(n_act, dtype=torch.float64, device=dev) * 1e-8
    A_sub = A_f32[:, active_idx] if n_act < A_f32.shape[1] else A_f32
    c = c_init.clone().to(dtype=torch.float64, device=dev)
    xtx_reg = xtx_sub + eye
    n_iters = 0
    for it in range(1, max_iter + 1):
        n_iters = it
        pred = _matvec_f64_round_int64(A_sub, c)
        r = wrap_q(y_i64 - pred, q)
        xty = _chunked_xty_f64(A_f32, r, active_idx)
        delta = torch.linalg.solve(xtx_reg, xty)
        c = c + delta
        if float(delta.abs().max().item()) < tol:
            break
    return c, n_iters


def solve_euclidean_wrap_iter(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: int,
    secret_type: str = "binary",
    xtx_cache: Optional[torch.Tensor] = None,
    max_iter: int = 20,
    tol: float = 1e-3,
) -> SolverResult:
    """B5_euc_wrap_iter: Wrap-corrected iterative Euclidean OLS (no torus score)."""
    t0 = time.perf_counter()
    dev = A_f32.device
    _, k = A_f32.shape
    r_init = _circular_coherence(b_i64, q)

    xtx = xtx_cache if xtx_cache is not None else _chunked_xtx_f64(A_f32)
    all_idx = torch.arange(k, device=dev)
    if secret_type == "binary":
        p = float(h_cool) / float(k)
        c0 = torch.full((k,), p, dtype=torch.float64, device=dev)
    else:
        c0 = torch.zeros((k,), dtype=torch.float64, device=dev)

    coef, n_iters = _wrap_iter_ols_f64(A_f32, b_i64, q, all_idx, xtx, c0, max_iter=max_iter, tol=tol)

    s_hat = torch.zeros(k, dtype=torch.int64, device=dev)
    if secret_type == "binary":
        top_idx = torch.topk(coef, h_cool).indices
        s_hat[top_idx] = 1
    else:
        top_idx = torch.topk(coef.abs(), h_cool).indices
        s_hat[top_idx] = torch.where(coef[top_idx] >= 0, 1, -1).to(torch.int64)

    res = wrap_q(b_i64 - _matvec_int64(A_f32, s_hat), q)
    r_fin = _circular_coherence(res, q)
    return SolverResult(
        s_hat=s_hat,
        r_bar_init=r_init,
        r_bar_final=r_fin,
        wall_time_sec=time.perf_counter() - t0,
        extra={"n_iters": float(n_iters)},
    )


def solve_euclidean_dual_stepwise_wrap(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: int,
    use_dual_algo: bool = True,
    secret_type: str = "binary",
    xtx_cache: Optional[torch.Tensor] = None,
    wrap_max_iter: int = 5,
    tol: float = 1e-3,
) -> SolverResult:
    """B3_wrap: Identical to solve_euclidean_stepwise(Alg. 1), replacing each OLS step with wrap-iter OLS (max 5 iters)."""
    t0 = time.perf_counter()
    dev = A_f32.device
    m, k = A_f32.shape
    r_init = _circular_coherence(b_i64, q)

    effective_dual = bool(use_dual_algo and secret_type == "binary")
    xtx_full = xtx_cache if xtx_cache is not None else _chunked_xtx_f64(A_f32)

    g = torch.zeros(k, dtype=torch.int64, device=dev)
    active = torch.ones(k, dtype=torch.bool, device=dev)
    b_primal = b_i64.clone()
    ones = int(h_cool)
    zeros = int(k - h_cool)

    active_sum = None
    if effective_dual:
        active_sum = torch.zeros(m, dtype=torch.int64, device=dev)
        chunk = 500_000
        for s in range(0, m, chunk):
            e = min(s + chunk, m)
            active_sum[s:e] = A_f32[s:e].to(torch.int64).sum(dim=1)

    while (effective_dual and int(active.sum().item()) > 0) or (
        (not effective_dual) and int(active.sum().item()) > h_cool
    ):
        use_dual = (ones > zeros) and effective_dual
        active_idx = torch.where(active)[0]
        n_act = int(active_idx.numel())

        if use_dual:
            y = wrap_q(active_sum - b_primal, q)
            p_rem = float(zeros) / float(n_act)
            c0 = torch.full((n_act,), p_rem, dtype=torch.float64, device=dev)
        else:
            y = b_primal
            if secret_type == "binary":
                p_rem = float(ones) / float(n_act)
                c0 = torch.full((n_act,), p_rem, dtype=torch.float64, device=dev)
            else:
                c0 = torch.zeros((n_act,), dtype=torch.float64, device=dev)

        xtx_sub = xtx_full[active_idx][:, active_idx]
        coef, _ = _wrap_iter_ols_f64(A_f32, y, q, active_idx, xtx_sub, c0, max_iter=wrap_max_iter, tol=tol)
        max_abs = float(coef.abs().max().item())
        if max_abs > 0.0:
            coef = coef / max_abs

        j_local = int(torch.argmin(coef.abs()).item())
        j_global = int(active_idx[j_local].item())
        active[j_global] = False

        if effective_dual:
            active_sum -= A_f32[:, j_global].to(torch.int64)

        if use_dual:
            b_primal = wrap_q(b_primal - A_f32[:, j_global].to(torch.int64), q)
            g[j_global] = 1
            ones -= 1
        else:
            zeros -= 1

    if not effective_dual:
        rem_idx = torch.where(active)[0]
        if secret_type == "binary":
            g[rem_idx] = 1
        else:
            xtx_sub = xtx_full[rem_idx][:, rem_idx]
            c0 = torch.zeros((int(rem_idx.numel()),), dtype=torch.float64, device=dev)
            final_coef, _ = _wrap_iter_ols_f64(
                A_f32, b_primal, q, rem_idx, xtx_sub, c0, max_iter=wrap_max_iter, tol=tol
            )
            g[rem_idx] = torch.where(final_coef >= 0, 1, -1).to(torch.int64)

    res = wrap_q(b_i64 - _matvec_int64(A_f32, g), q)
    r_fin = _circular_coherence(res, q)
    return SolverResult(s_hat=g, r_bar_init=r_init, r_bar_final=r_fin, wall_time_sec=time.perf_counter() - t0, extra={})


def solve_torus_score_dual_stepwise(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: int,
    secret_type: str = "binary",
) -> SolverResult:
    """P1: Drop-in replacement of OLS in Alg. 1 with inversion-free Von Mises torus score."""
    t0 = time.perf_counter()
    dev = A_f32.device
    m, k = A_f32.shape
    r_init = _circular_coherence(b_i64, q)

    effective_dual = (secret_type == "binary")
    col_std = A_f32.std(dim=0).clamp_min(1e-8)

    g = torch.zeros(k, dtype=torch.int64, device=dev)
    active = torch.ones(k, dtype=torch.bool, device=dev)
    b_primal = b_i64.clone()
    ones = int(h_cool)
    zeros = int(k - h_cool)

    active_sum = None
    if effective_dual:
        active_sum = torch.zeros(m, dtype=torch.int64, device=dev)
        chunk = 500_000
        for s in range(0, m, chunk):
            e = min(s + chunk, m)
            active_sum[s:e] = A_f32[s:e].to(torch.int64).sum(dim=1)

    all_idx = torch.arange(k, device=dev)
    vm_primal_full = _chunked_vm_score_f32(A_f32, torch.sin(centered_angles_f32(b_primal, q)), all_idx, col_std)
    primal_dirty = False

    while (effective_dual and int(active.sum().item()) > 0) or (
        (not effective_dual) and int(active.sum().item()) > h_cool
    ):
        use_dual = (ones > zeros) and effective_dual
        active_idx = torch.where(active)[0]

        if use_dual:
            y = wrap_q(active_sum - b_primal, q)
            sin_th = torch.sin(centered_angles_f32(y, q))
            coef = _chunked_vm_score_f32(A_f32, sin_th, active_idx, col_std)
        else:
            if primal_dirty:
                vm_primal_full = _chunked_vm_score_f32(
                    A_f32, torch.sin(centered_angles_f32(b_primal, q)), all_idx, col_std
                )
                primal_dirty = False
            coef = vm_primal_full[active_idx]

        max_abs = float(coef.abs().max().item())
        if max_abs > 0.0:
            coef = coef / max_abs

        j_local = int(torch.argmin(coef.abs()).item())
        j_global = int(active_idx[j_local].item())
        active[j_global] = False

        if effective_dual:
            active_sum -= A_f32[:, j_global].to(torch.int64)

        if use_dual:
            b_primal = wrap_q(b_primal - A_f32[:, j_global].to(torch.int64), q)
            primal_dirty = True
            g[j_global] = 1
            ones -= 1
        else:
            zeros -= 1

    if not effective_dual:
        rem_idx = torch.where(active)[0]
        if secret_type == "binary":
            g[rem_idx] = 1
        else:
            sin_th = torch.sin(centered_angles_f32(b_primal, q))
            final_coef = _chunked_vm_score_f32(A_f32, sin_th, rem_idx, col_std)
            g[rem_idx] = torch.where(final_coef >= 0, 1, -1).to(torch.int64)

    res = wrap_q(b_i64 - _matvec_int64(A_f32, g), q)
    r_fin = _circular_coherence(res, q)
    return SolverResult(s_hat=g, r_bar_init=r_init, r_bar_final=r_fin, wall_time_sec=time.perf_counter() - t0, extra={})


def _polish_1swap(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    s_hat: torch.Tensor,
    b_cur: torch.Tensor,
    r_cur: float,
    col_std: torch.Tensor,
    h_cool: Optional[int],
    secret_type: str,
    max_polish: int = 5,
    k_swap_cand: int = 8,
    stop_thresh: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, float, int]:
    """Monotone circular-coherence coordinate-ascent 1-swap / drop-add polish."""
    dev = A_f32.device
    signs = [1] if secret_type == "binary" else [1, -1]
    n_swaps = 0

    for _ in range(max_polish):
        improved = False
        active_cols = torch.where(s_hat != 0)[0]
        for j_t in active_cols:
            j = int(j_t.item())
            old_sig = int(s_hat[j].item())
            b_without = wrap_q(b_cur + old_sig * A_f32[:, j].to(torch.int64), q)
            th_without = centered_angles_f32(b_without, q)
            r_drop = float(torch.cos(th_without).mean().item())

            if h_cool is None:
                if r_drop > r_cur + max(1e-7, stop_thresh):
                    s_hat[j] = 0
                    b_cur = b_without
                    r_cur = r_drop
                    n_swaps += 1
                    improved = True
                    continue
                if secret_type == "ternary":
                    # Check flipping sign of j
                    b_flip = wrap_q(b_without + old_sig * A_f32[:, j].to(torch.int64), q)
                    r_flip = _circular_coherence(b_flip, q)
                    if r_flip > r_cur + 1e-7:
                        s_hat[j] = -old_sig
                        b_cur = b_flip
                        r_cur = r_flip
                        n_swaps += 1
                        improved = True
                        continue
            else:
                inactive_idx = torch.where(s_hat == 0)[0]
                if inactive_idx.numel() == 0:
                    continue
                sin_w = torch.sin(th_without)
                vm_w = _chunked_vm_score_f32(A_f32, sin_w, inactive_idx, col_std)
                rank_w = vm_w if secret_type == "binary" else vm_w.abs()
                top_loc = torch.topk(rank_w, min(k_swap_cand, inactive_idx.numel())).indices
                cand2 = inactive_idx[top_loc]
                r_best, j2_best, sig2_best = _batch_coherence_after_peel(th_without, A_f32, cand2, signs, q)
                # Also check sign-flip of same j for ternary
                if secret_type == "ternary":
                    r_self, _, sig_self = _batch_coherence_after_peel(
                        th_without, A_f32, torch.tensor([j], device=dev), [-old_sig], q
                    )
                    if r_self > r_best:
                        r_best, j2_best, sig2_best = r_self, j, sig_self
                if r_best > r_cur + 1e-7:
                    s_hat[j] = 0
                    s_hat[j2_best] = sig2_best
                    b_cur = wrap_q(b_without - sig2_best * A_f32[:, j2_best].to(torch.int64), q)
                    r_cur = r_best
                    n_swaps += 1
                    improved = True

        # If h_cool is unknown, also check adding a missed coordinate
        if h_cool is None:
            inactive_idx = torch.where(s_hat == 0)[0]
            if inactive_idx.numel() > 0:
                th_cur = centered_angles_f32(b_cur, q)
                vm_cur = _chunked_vm_score_f32(A_f32, torch.sin(th_cur), inactive_idx, col_std)
                rank_cur = vm_cur if secret_type == "binary" else vm_cur.abs()
                top_loc = torch.topk(rank_cur, min(k_swap_cand, inactive_idx.numel())).indices
                cand_add = inactive_idx[top_loc]
                r_best, j_add, sig_add = _batch_coherence_after_peel(th_cur, A_f32, cand_add, signs, q)
                if r_best - r_cur > max(1e-7, stop_thresh):
                    s_hat[j_add] = sig_add
                    b_cur = wrap_q(b_cur - sig_add * A_f32[:, j_add].to(torch.int64), q)
                    r_cur = r_best
                    n_swaps += 1
                    improved = True

        if not improved:
            break

    return s_hat, b_cur, r_cur, n_swaps


def solve_torus_forward_peeling(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: Optional[int] = None,
    secret_type: str = "binary",
    K_cand: int = 16,
    max_polish: int = 5,
    stopping_rule: str = "zero_threshold",
    init_s_hat: Optional[torch.Tensor] = None,
) -> SolverResult:
    """P2: Torus Forward-Peeling with exact Delta R_bar oracle and 1-swap polish."""
    t0 = time.perf_counter()
    dev = A_f32.device
    m, k = A_f32.shape
    col_std = A_f32.std(dim=0).clamp_min(1e-8)
    signs = [1] if secret_type == "binary" else [1, -1]

    r_init = _circular_coherence(b_i64, q)

    if init_s_hat is not None:
        s_hat = init_s_hat.to(dev, dtype=torch.int64).clone()
        b_cur = wrap_q(b_i64 - _matvec_int64(A_f32, s_hat), q)
        r_cur = _circular_coherence(b_cur, q)
        peeled_so_far = int((s_hat != 0).sum().item())
    else:
        s_hat = torch.zeros(k, dtype=torch.int64, device=dev)
        b_cur = b_i64.clone()
        r_cur = r_init
        peeled_so_far = 0

    if stopping_rule == "zero_threshold":
        stop_thresh = 0.0
    elif stopping_rule == "bonferroni_stat":
        stop_thresh = math.sqrt(math.log(max(k, 2)) / float(m))
    else:
        raise ValueError(f"Unknown stopping_rule={stopping_rule!r}")

    target_steps = (h_cool - peeled_so_far) if h_cool is not None else (k - peeled_so_far)
    for _ in range(max(0, target_steps)):
        inactive_idx = torch.where(s_hat == 0)[0]
        if inactive_idx.numel() == 0:
            break
        th_cur = centered_angles_f32(b_cur, q)
        vm = _chunked_vm_score_f32(A_f32, torch.sin(th_cur), inactive_idx, col_std)
        rank = vm if secret_type == "binary" else vm.abs()
        top_loc = torch.topk(rank, min(K_cand, inactive_idx.numel())).indices
        cand_cols = inactive_idx[top_loc]

        r_best, best_j, best_sig = _batch_coherence_after_peel(th_cur, A_f32, cand_cols, signs, q)
        gain = r_best - r_cur

        if h_cool is None and gain <= stop_thresh:
            break

        s_hat[best_j] = best_sig
        b_cur = wrap_q(b_cur - best_sig * A_f32[:, best_j].to(torch.int64), q)
        r_cur = r_best

    s_hat, b_cur, r_cur, n_swaps = _polish_1swap(
        A_f32,
        b_i64,
        q,
        s_hat,
        b_cur,
        r_cur,
        col_std,
        h_cool=h_cool,
        secret_type=secret_type,
        max_polish=max_polish,
        stop_thresh=stop_thresh if h_cool is None else 0.0,
    )

    return SolverResult(
        s_hat=s_hat,
        r_bar_init=r_init,
        r_bar_final=r_cur,
        wall_time_sec=time.perf_counter() - t0,
        extra={"n_swaps": float(n_swaps), "est_h": float((s_hat != 0).sum().item())},
    )


def _run_joint_torus_continuous(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    secret_type: str = "binary",
    lr: float = 0.05,
    steps: int = 120,
    batch_size: int = 131072,
    l1_lambda: float = 0.001,
    bin_lambda_max: float = 0.05,
    harmonics: Sequence[int] = (1,),
    seed: int = 0,
) -> torch.Tensor:
    """Continuous torus optimization on T = R/qZ via exact chunked full-batch analytic-gradient Adam."""
    del batch_size, seed  # Exact full-batch analytic gradient needs no stochastic minibatching
    dev = A_f32.device
    m, k = A_f32.shape
    scale_f64 = (2.0 * math.pi) / float(q)
    scale_f32 = float(scale_f64)

    theta_b = centered_angles_f32(b_i64, q)  # (m,)

    # For m <= 2M, cache A_rad (~<=1.77GB) once; for larger m (4M, 10M), compute chunked on the fly!
    cache_rad = m <= 2_000_000
    A_rad: Optional[torch.Tensor] = None
    if cache_rad:
        A_rad = torch.empty((m, k), dtype=torch.float32, device=dev)
        for st in range(0, m, 500_000):
            en = min(st + 500_000, m)
            A_rad[st:en] = (A_f32[st:en].to(torch.float64) * scale_f64).to(torch.float32)

    c = torch.zeros(k, dtype=torch.float32, device=dev, requires_grad=False)
    opt = torch.optim.Adam([c], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # Harmonic weights: 1/r^2 decay if multiple harmonics
    h_weights = [1.0 / (r * r) for r in harmonics]
    w_sum = sum(h_weights)
    h_weights = [w / w_sum for w in h_weights]

    lo, hi = (0.0, 1.0) if secret_type == "binary" else (-1.0, 1.0)
    anneal_start = max(1, int(steps * 0.67))
    chunk = 1_000_000
    inv_m = 1.0 / float(m)
    inv_k = 1.0 / float(k)

    with torch.no_grad():
        for step in range(steps):
            grad = torch.zeros(k, dtype=torch.float32, device=dev)
            if cache_rad and A_rad is not None:
                res = theta_b - torch.mv(A_rad, c)
                g_res = torch.zeros_like(res)
                for r, wr in zip(harmonics, h_weights):
                    g_res.add_(torch.sin(float(r) * res), alpha=-wr * float(r))
                grad.addmv_(A_rad.T, g_res, alpha=inv_m)
            else:
                for st in range(0, m, chunk):
                    en = min(st + chunk, m)
                    a_b = A_f32[st:en] * scale_f32
                    res = theta_b[st:en] - torch.mv(a_b, c)
                    g_res = torch.zeros_like(res)
                    for r, wr in zip(harmonics, h_weights):
                        g_res.add_(torch.sin(float(r) * res), alpha=-wr * float(r))
                    grad.addmv_(a_b.T, g_res, alpha=inv_m)

            if l1_lambda > 0.0:
                grad.add_(torch.sign(c), alpha=l1_lambda * inv_k)

            if bin_lambda_max > 0.0 and step >= anneal_start:
                frac = float(step - anneal_start + 1) / float(max(1, steps - anneal_start))
                lam_b = bin_lambda_max * frac
                if secret_type == "binary":
                    # d/dc [c^2 (1 - c)^2] = 2 c (1 - c) (1 - 2c)
                    grad.add_(2.0 * c * (1.0 - c) * (1.0 - 2.0 * c), alpha=lam_b * inv_k)
                else:
                    # d/dc [c^2 (1 - c^2)^2] = 2 c (1 - c^2) (1 - 3c^2)
                    c2 = c * c
                    grad.add_(2.0 * c * (1.0 - c2) * (1.0 - 3.0 * c2), alpha=lam_b * inv_k)

            c.grad = grad
            opt.step()
            sched.step()
            c.clamp_(lo, hi)

    return c.detach()


def solve_joint_torus_opt(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: Optional[int] = None,
    secret_type: str = "binary",
    lr: float = 0.05,
    steps: int = 120,
    batch_size: int = 131072,
    l1_lambda: float = 0.001,
    bin_lambda_max: float = 0.05,
    harmonics: Sequence[int] = (1,),
    seed: int = 0,
) -> SolverResult:
    """P3: Joint Continuous Torus Optimization with discrete projection."""
    t0 = time.perf_counter()
    dev = A_f32.device
    _, k = A_f32.shape
    r_init = _circular_coherence(b_i64, q)

    c = _run_joint_torus_continuous(
        A_f32, b_i64, q, secret_type, lr, steps, batch_size, l1_lambda, bin_lambda_max, harmonics, seed
    )

    s_hat = torch.zeros(k, dtype=torch.int64, device=dev)
    if h_cool is not None:
        if secret_type == "binary":
            top_idx = torch.topk(c, h_cool).indices
            s_hat[top_idx] = 1
        else:
            top_idx = torch.topk(c.abs(), h_cool).indices
            s_hat[top_idx] = torch.where(c[top_idx] >= 0, 1, -1).to(torch.int64)
    else:
        if secret_type == "binary":
            s_hat = (c >= 0.5).to(torch.int64)
        else:
            s_hat = torch.where(c.abs() >= 0.5, torch.sign(c), torch.zeros_like(c)).to(torch.int64)

    res = wrap_q(b_i64 - _matvec_int64(A_f32, s_hat), q)
    r_fin = _circular_coherence(res, q)
    return SolverResult(s_hat=s_hat, r_bar_init=r_init, r_bar_final=r_fin, wall_time_sec=time.perf_counter() - t0, extra={})


def solve_torus_hybrid(
    A_f32: torch.Tensor,
    b_i64: torch.Tensor,
    q: int,
    h_cool: Optional[int] = None,
    secret_type: str = "binary",
    K_cand: int = 16,
    max_polish: int = 5,
    lr: float = 0.05,
    steps: int = 120,
    batch_size: int = 131072,
    l1_lambda: float = 0.001,
    bin_lambda_max: float = 0.05,
    harmonics: Sequence[int] = (1,),
    conf_thresh: float = 0.65,
    seed: int = 0,
) -> SolverResult:
    """P4: Joint Torus Continuous Init -> High-Confidence Seed -> Forward-Peeling + 1-Swap Polish."""
    t0 = time.perf_counter()
    dev = A_f32.device
    _, k = A_f32.shape
    r_init = _circular_coherence(b_i64, q)

    c = _run_joint_torus_continuous(
        A_f32, b_i64, q, secret_type, lr, steps, batch_size, l1_lambda, bin_lambda_max, harmonics, seed
    )

    # Extract high-confidence coordinates from continuous solution (capped at h_cool if known)
    seed_s = torch.zeros(k, dtype=torch.int64, device=dev)
    if secret_type == "binary":
        high_idx = torch.where(c >= conf_thresh)[0]
        if h_cool is not None and high_idx.numel() > h_cool:
            high_idx = torch.topk(c, h_cool).indices
        seed_s[high_idx] = 1
    else:
        high_idx = torch.where(c.abs() >= conf_thresh)[0]
        if h_cool is not None and high_idx.numel() > h_cool:
            high_idx = torch.topk(c.abs(), h_cool).indices
        seed_s[high_idx] = torch.where(c[high_idx] >= 0, 1, -1).to(torch.int64)

    # Guard against non-convex warm-start trap: only keep warm-start if it strictly improves R_bar!
    if int((seed_s != 0).sum().item()) > 0:
        res_seed = wrap_q(b_i64 - _matvec_int64(A_f32, seed_s), q)
        r_seed = _circular_coherence(res_seed, q)
        if r_seed <= r_init:
            seed_s.zero_()

    n_seeded = int((seed_s != 0).sum().item())
    peel_res = solve_torus_forward_peeling(
        A_f32,
        b_i64,
        q,
        h_cool=h_cool,
        secret_type=secret_type,
        K_cand=K_cand,
        max_polish=max_polish,
        init_s_hat=seed_s if n_seeded > 0 else None,
    )
    peel_res.r_bar_init = r_init
    peel_res.wall_time_sec = time.perf_counter() - t0
    peel_res.extra["n_seeded"] = float(n_seeded)
    return peel_res
