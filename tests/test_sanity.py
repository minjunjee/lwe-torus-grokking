"""Mandatory pre-sweep unit tests (docs/07_implementation_spec.md Section 6)."""

from __future__ import annotations

import math

import pytest
import torch

from src.cool_solvers import (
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
    build_negacyclic_matrix,
    compute_gamma_delta,
    generate_ring_lwe_cool,
    generate_synthetic_cool_lwe,
    sample_sparse_secret,
    theoretical_ols_attenuation,
    wrap_q,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_1_data_invariants() -> None:
    """Test 1: wrap_q range, Ring-LWE negacyclic polynomial product, ORA linear relation preservation."""
    q = 1048576
    x = torch.randint(-10 * q, 10 * q, (10000,), dtype=torch.int64)
    w = wrap_q(x, q)
    assert int(w.min().item()) >= -(q // 2)
    assert int(w.max().item()) < q - (q // 2)
    assert torch.equal((w - x) % q, torch.zeros_like(w))

    # Ring-LWE negacyclic identity: (rot(a) @ s)[k] == sum_{i+j=k} a_i s_j - sum_{i+j=k+n} a_i s_j mod q
    n = 32
    q_ring = 4093
    a = torch.randint(-q_ring // 2, q_ring // 2, (4, n), dtype=torch.int64)
    s = sample_sparse_secret(n, 7, "ternary", seed=123, device="cpu")
    rot_a = build_negacyclic_matrix(a)  # (4, n, n)
    lhs = wrap_q(torch.einsum("bij,j->bi", rot_a, s), q_ring)

    # Naive polynomial multiplication mod (X^n + 1, q)
    rhs = torch.zeros_like(lhs)
    for b_idx in range(4):
        for i in range(n):
            for j in range(n):
                prod = int(a[b_idx, i].item()) * int(s[j].item())
                if i + j < n:
                    rhs[b_idx, i + j] += prod
                else:
                    rhs[b_idx, i + j - n] -= prod
    rhs = wrap_q(rhs, q_ring)
    assert torch.equal(lhs, rhs), "Negacyclic matrix does not match polynomial product mod X^n + 1"

    # ORA augmentation exact linear relation preservation (noiseless => A_aug @ s == b_aug mod q)
    k = 40
    s_ora = sample_sparse_secret(k, 8, "binary", seed=7, device=DEVICE)
    A0, b0 = generate_synthetic_cool_lwe(2000, k, q, 0.23, 0.0, s_ora, seed=11, device=DEVICE)
    for mode in ["integer_pairs_w2_4x", "hadamard_block_w4_4x"]:
        A_aug, b_aug = augment_ora_samples(A0, b0, q, mode=mode, seed=99)
        assert A_aug.shape == (8000, k)
        lhs_ora = wrap_q(torch.matmul(A_aug.to(torch.float64), s_ora.to(torch.float64)).round().to(torch.int64), q)
        assert torch.equal(lhs_ora, b_aug), f"ORA mode {mode} broke linear relation!"


def test_2_theorem_3_1_and_3_2() -> None:
    """Test 2: Empirical verification of Theorem 3.1 (OLS attenuation) and Theorem 3.2 (finite-gamma & asymptotic pi^2/6 SNR ratio)."""
    q = 1048576
    scr = 0.23
    ser = 0.90

    # Regime 1: moderate wrap-around (h=15, gamma=2.64) — checks exact finite-gamma correction
    # Regime 2: heavy wrap-around    (h=32, gamma=4.12) — checks convergence to asymptotic pi^2/6 = 1.6449
    for k, h, m in [(50, 15, 300_000), (80, 32, 800_000)]:
        _, gamma, _ = compute_gamma_delta(h, scr, ser)
        kappa_theory = theoretical_ols_attenuation(gamma)
        ratio_theory = (math.pi ** 2 / 6.0) * (1.0 - (12.0 / (math.pi ** 2)) * math.exp(-gamma))

        ols_means = []
        ratios = []
        for sid in range(3):
            s_true = sample_sparse_secret(k, h, "binary", seed=100 + h * 10 + sid, device=DEVICE)
            A_f32, b_i64 = generate_synthetic_cool_lwe(m, k, q, scr, ser, s_true, seed=200 + h * 10 + sid, device=DEVICE)
            diag = compute_step0_snr_diagnostics(A_f32, b_i64, s_true, q)
            ols_means.append(diag["ols_mean_active"])
            ratios.append(diag["snr_ratio"])

        avg_ols = sum(ols_means) / len(ols_means)
        avg_ratio = sum(ratios) / len(ratios)
        rel_ols = abs(avg_ols - kappa_theory) / max(abs(kappa_theory), 1e-12)
        rel_rat = abs(avg_ratio - ratio_theory) / ratio_theory
        print(
            f"[h={h}, gamma={gamma:.2f}] OLS={avg_ols:.5f} vs {kappa_theory:.5f} ({rel_ols:.2%}) | "
            f"SNR_ratio={avg_ratio:.4f} vs {ratio_theory:.4f} ({rel_rat:.2%}, asymp pi^2/6={math.pi**2/6:.4f})"
        )
        assert rel_ols < 0.08, f"OLS attenuation mismatch at h={h}: {avg_ols} vs {kappa_theory}"
        assert rel_rat < 0.05, f"SNR ratio mismatch at h={h}: {avg_ratio} vs {ratio_theory}"


def test_3_noiseless_all_solvers() -> None:
    """Test 3: All 7 solvers achieve 100% exact estimation on noiseless low-density binary & ternary."""
    k = 40
    h = 6
    q = 65536
    m = 5000

    # Binary
    s_bin = sample_sparse_secret(k, h, "binary", seed=77, device=DEVICE)
    A_b, b_b = generate_synthetic_cool_lwe(m, k, q, 0.20, 0.0, s_bin, seed=88, device=DEVICE)
    for name, fn in [
        ("B1", lambda: solve_euclidean_linear(A_b, b_b, q, h, "binary")),
        ("B2", lambda: solve_euclidean_stepwise(A_b, b_b, q, h, use_dual_algo=False, secret_type="binary")),
        ("B3", lambda: solve_euclidean_stepwise(A_b, b_b, q, h, use_dual_algo=True, secret_type="binary")),
        ("P1", lambda: solve_torus_score_dual_stepwise(A_b, b_b, q, h, "binary")),
        ("P2", lambda: solve_torus_forward_peeling(A_b, b_b, q, h, "binary")),
        ("P2-unk", lambda: solve_torus_forward_peeling(A_b, b_b, q, None, "binary", stopping_rule="bonferroni_stat")),
        ("P3", lambda: solve_joint_torus_opt(A_b, b_b, q, h, "binary")),
        ("P4", lambda: solve_torus_hybrid(A_b, b_b, q, h, "binary")),
    ]:
        res = fn()
        assert torch.equal(res.s_hat.cpu(), s_bin.cpu()), f"Binary solver {name} failed on noiseless test!"

    # Ternary
    s_ter = sample_sparse_secret(k, h, "ternary", seed=79, device=DEVICE)
    A_t, b_t = generate_synthetic_cool_lwe(m, k, q, 0.20, 0.0, s_ter, seed=89, device=DEVICE)
    for name, fn in [
        ("B1-ter", lambda: solve_euclidean_linear(A_t, b_t, q, h, "ternary")),
        ("B2-ter", lambda: solve_euclidean_stepwise(A_t, b_t, q, h, use_dual_algo=False, secret_type="ternary")),
        ("P1-ter", lambda: solve_torus_score_dual_stepwise(A_t, b_t, q, h, "ternary")),
        ("P2-ter", lambda: solve_torus_forward_peeling(A_t, b_t, q, h, "ternary")),
        ("P3-ter", lambda: solve_joint_torus_opt(A_t, b_t, q, h, "ternary")),
        ("P4-ter", lambda: solve_torus_hybrid(A_t, b_t, q, h, "ternary")),
    ]:
        res = fn()
        assert torch.equal(res.s_hat.cpu(), s_ter.cpu()), f"Ternary solver {name} failed on noiseless test!"
