"""Data generators for synthetic BKZ-reduced LWE, Ring-LWE, ORA augmentation, and optional fpylll BKZ."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch


def wrap_q(x: torch.Tensor, q: int) -> torch.Tensor:
    """Center integer tensor modulo q into [-q // 2, q - q // 2 - 1] in int64."""
    half = q // 2
    return ((x + half) % q) - half


def centered_angles_f32(b_int: torch.Tensor, q: int) -> torch.Tensor:
    """Guardrail #2: compute 2*pi*b/q in float64 from centered int64 before casting to float32."""
    b_centered = wrap_q(b_int.to(torch.int64), q)
    scale = (2.0 * math.pi) / float(q)
    return (b_centered.to(torch.float64) * scale).to(torch.float32)


def sample_sparse_secret(
    dim: int,
    h: int,
    secret_type: str = "binary",
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Sample a sparse binary {0,1} or ternary {-1,0,+1} vector of exact Hamming weight h."""
    if h < 0 or h > dim:
        raise ValueError(f"Invalid Hamming weight h={h} for dim={dim}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    idx = torch.randperm(dim, generator=gen)[:h]
    s = torch.zeros(dim, dtype=torch.int64)
    if secret_type == "binary":
        s[idx] = 1
    elif secret_type == "ternary":
        signs = torch.randint(0, 2, (h,), generator=gen, dtype=torch.int64) * 2 - 1
        s[idx] = signs
    else:
        raise ValueError(f"Unknown secret_type={secret_type!r}")
    return s.to(device)


def sample_discrete_gaussian_mod_q(
    shape: Tuple[int, ...],
    sigma: float,
    q: int,
    gen: torch.Generator,
    device: str | torch.device,
) -> torch.Tensor:
    """Sample rounded discrete Gaussian centered modulo q in int64."""
    if sigma <= 0.0:
        return torch.zeros(shape, dtype=torch.int64, device=device)
    z = torch.randn(shape, generator=gen, device=device, dtype=torch.float32) * float(sigma)
    return wrap_q(torch.round(z).to(torch.int64), q)


def generate_synthetic_cool_lwe(
    m: int,
    k: int,
    q: int,
    sigma_cool_ratio: float,
    sigma_e_ratio: float,
    secret: torch.Tensor,
    seed: int = 0,
    device: str | torch.device = "cuda",
    chunk_size: int = 1_000_000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic BKZ-reduced cool-region LWE samples (arXiv:2604.03903 Appendix B).

    Returns:
        A_f32: (m, k) float32 tensor holding exact centered integers (exact for q <= 2^24).
        b_i64: (m,)   int64 tensor holding exact centered modular observations in [-q/2, q/2).
    """
    dev = torch.device(device)
    s_i64 = secret.to(dev, dtype=torch.int64)
    assert s_i64.shape == (k,)

    sigma_cool = sigma_cool_ratio * (float(q) / math.sqrt(12.0))
    sigma_e = sigma_e_ratio * (float(q) / math.sqrt(12.0))

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    A_f32 = torch.empty((m, k), dtype=torch.float32, device=dev)
    b_i64 = torch.empty((m,), dtype=torch.int64, device=dev)

    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        bs = end - start
        A_chunk = sample_discrete_gaussian_mod_q((bs, k), sigma_cool, q, gen, dev)
        eps_chunk = sample_discrete_gaussian_mod_q((bs,), sigma_e, q, gen, dev)
        # Exact int64 inner product mod q
        dot = (A_chunk * s_i64.unsqueeze(0)).sum(dim=1) if k <= 32 else torch.matmul(
            A_chunk.to(torch.float64), s_i64.to(torch.float64)
        ).round().to(torch.int64)
        # Verify int64 exactness: for q <= 2^20 and k <= 512, |dot| <= 512 * 2^19 = 2^28 << 2^53 (float64 exact!)
        b_i64[start:end] = wrap_q(dot + eps_chunk, q)
        A_f32[start:end] = A_chunk.to(torch.float32)

    return A_f32, b_i64


def generate_synthetic_full_lwe(
    m: int,
    n: int,
    q: int,
    c_cruel: int,
    sigma_cool_ratio: float,
    sigma_e_ratio: float,
    secret: torch.Tensor,
    seed: int = 0,
    device: str | torch.device = "cuda",
    sigma_e_abs: float | None = None,
    chunk_size: int = 500_000,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate full synthetic LWE (c_cruel uniform cols + n-c_cruel cool Gaussian cols).

    If sigma_e_abs is provided (e.g., 0.0 or 3.0 for unreduced Exp 4), it overrides sigma_e_ratio.
    Returns (A_i64_or_i32, b_i64) where A is int32 (exact up to q <= 2^30) and b is int64.
    """
    dev = torch.device(device)
    s_i64 = secret.to(dev, dtype=torch.int64)
    assert s_i64.shape == (n,)

    sigma_cool = sigma_cool_ratio * (float(q) / math.sqrt(12.0))
    sigma_e = (
        float(sigma_e_abs)
        if sigma_e_abs is not None
        else sigma_e_ratio * (float(q) / math.sqrt(12.0))
    )

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    half = q // 2
    low, high = -half, q - half

    A_i32 = torch.empty((m, n), dtype=torch.int32, device=dev)
    b_i64 = torch.empty((m,), dtype=torch.int64, device=dev)

    for start in range(0, m, chunk_size):
        end = min(start + chunk_size, m)
        bs = end - start
        A_chunk = torch.empty((bs, n), dtype=torch.int64, device=dev)
        if c_cruel > 0:
            A_chunk[:, :c_cruel] = torch.randint(
                low, high, (bs, c_cruel), generator=gen, device=dev, dtype=torch.int64
            )
        if c_cruel < n:
            A_chunk[:, c_cruel:] = sample_discrete_gaussian_mod_q(
                (bs, n - c_cruel), sigma_cool, q, gen, dev
            )
        eps_chunk = sample_discrete_gaussian_mod_q((bs,), sigma_e, q, gen, dev)
        dot = torch.matmul(A_chunk.to(torch.float64), s_i64.to(torch.float64)).round().to(torch.int64)
        b_i64[start:end] = wrap_q(dot + eps_chunk, q)
        A_i32[start:end] = A_chunk.to(torch.int32)

    return A_i32, b_i64


def build_negacyclic_matrix(a_poly: torch.Tensor) -> torch.Tensor:
    """Build exact negacyclic matrix rot(a) in Z[X]/(X^n + 1) for batched polynomials (B, n).

    For each row i and col j:
        rot(a)[b, i, j] = +a[b, i - j]        if i >= j
                        = -a[b, n + i - j]    if i < j
    So (rot(a) @ s)[i] equals the i-th coefficient of a(X)*s(X) mod (X^n + 1).
    """
    B, n = a_poly.shape
    dev = a_poly.device
    idx_i = torch.arange(n, device=dev).unsqueeze(1)  # (n, 1)
    idx_j = torch.arange(n, device=dev).unsqueeze(0)  # (1, n)
    diff = idx_i - idx_j                              # (n, n)
    idx_mod = diff % n                                # (n, n) in [0, n-1]
    signs = torch.where(diff >= 0, 1, -1).to(a_poly.dtype)  # (n, n)
    # Gather along last dim: a_poly[:, idx_mod] -> (B, n, n)
    return a_poly[:, idx_mod] * signs.unsqueeze(0)


def generate_ring_lwe_cool(
    m: int,
    n: int,
    q: int,
    sigma_cool_ratio: float,
    sigma_e_ratio: float,
    secret: torch.Tensor,
    c_cruel: int = 0,
    seed: int = 0,
    device: str | torch.device = "cuda",
    blocks_per_chunk: int = 2048,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate Ring-LWE negacyclic cool-region samples over Z_q[X]/(X^n + 1).

    If c_cruel == 0: full-cool negacyclic blocks (k = n).
    If c_cruel > 0:  first c_cruel coordinates removed as already-known cruel cols (k = n - c_cruel),
                     generating b_cool from only the cool slice of rot(a) @ s_full.
    """
    dev = torch.device(device)
    k = n - c_cruel
    s_cool = secret.to(dev, dtype=torch.int64)
    assert s_cool.shape == (k,)

    sigma_cool = sigma_cool_ratio * (float(q) / math.sqrt(12.0))
    sigma_e = sigma_e_ratio * (float(q) / math.sqrt(12.0))

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    total_blocks = (m + n - 1) // n
    A_f32 = torch.empty((m, k), dtype=torch.float32, device=dev)
    b_i64 = torch.empty((m,), dtype=torch.int64, device=dev)

    row_cursor = 0
    for blk_start in range(0, total_blocks, blocks_per_chunk):
        blk_end = min(blk_start + blocks_per_chunk, total_blocks)
        nb = blk_end - blk_start
        a_polys = sample_discrete_gaussian_mod_q((nb, n), sigma_cool, q, gen, dev)
        rot_blocks = build_negacyclic_matrix(a_polys)  # (nb, n, n) int64
        A_flat = rot_blocks.reshape(nb * n, n)
        if c_cruel > 0:
            A_flat = A_flat[:, c_cruel:]
        take = min(m - row_cursor, A_flat.shape[0])
        A_sub = A_flat[:take]
        eps_sub = sample_discrete_gaussian_mod_q((take,), sigma_e, q, gen, dev)
        dot = torch.matmul(A_sub.to(torch.float64), s_cool.to(torch.float64)).round().to(torch.int64)
        b_i64[row_cursor : row_cursor + take] = wrap_q(dot + eps_sub, q)
        A_f32[row_cursor : row_cursor + take] = A_sub.to(torch.float32)
        row_cursor += take

    return A_f32, b_i64


def augment_ora_samples(
    A0_f32: torch.Tensor,
    b0_i64: torch.Tensor,
    q: int,
    mode: str,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Corrected integer row-mixing augmentation auditing arXiv:2604.03903 Appendix B.

    Modes:
      - none_1x: returns (A0, b0) unchanged.
      - integer_pairs_w2_4x: keeps original m0 rows + 3*m0 signed pairs (a_i +/- a_j, b_i +/- b_j) mod q.
      - hadamard_block_w4_4x: m0 random 4-tuples transformed by 4x4 Walsh-Hadamard H_4 -> 4*m0 rows.
    """
    if mode == "none_1x":
        return A0_f32, b0_i64

    dev = A0_f32.device
    m0, k = A0_f32.shape
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    A0_i64 = A0_f32.to(torch.int64)

    if mode == "integer_pairs_w2_4x":
        n_new = 3 * m0
        i1 = torch.randint(0, m0, (n_new,), generator=gen, device=dev)
        offset = torch.randint(1, m0, (n_new,), generator=gen, device=dev)
        i2 = (i1 + offset) % m0
        u = torch.randint(0, 2, (n_new,), generator=gen, device=dev, dtype=torch.int64) * 2 - 1

        A_out = torch.empty((4 * m0, k), dtype=torch.float32, device=dev)
        b_out = torch.empty((4 * m0,), dtype=torch.int64, device=dev)
        A_out[:m0] = A0_f32
        b_out[:m0] = b0_i64

        chunk = 500_000
        for s in range(0, n_new, chunk):
            e = min(s + chunk, n_new)
            a_comb = wrap_q(A0_i64[i1[s:e]] + u[s:e].unsqueeze(1) * A0_i64[i2[s:e]], q)
            b_comb = wrap_q(b0_i64[i1[s:e]] + u[s:e] * b0_i64[i2[s:e]], q)
            A_out[m0 + s : m0 + e] = a_comb.to(torch.float32)
            b_out[m0 + s : m0 + e] = b_comb
        return A_out, b_out

    if mode == "hadamard_block_w4_4x":
        A_out = torch.empty((4 * m0, k), dtype=torch.float32, device=dev)
        b_out = torch.empty((4 * m0,), dtype=torch.int64, device=dev)

        chunk_blks = 125_000  # 125k blocks -> 500k rows per chunk
        for s in range(0, m0, chunk_blks):
            e = min(s + chunk_blks, m0)
            nb = e - s
            idx = torch.randint(0, m0, (nb, 4), generator=gen, device=dev)
            a0, a1, a2, a3 = A0_i64[idx[:, 0]], A0_i64[idx[:, 1]], A0_i64[idx[:, 2]], A0_i64[idx[:, 3]]
            b0, b1, b2, b3 = b0_i64[idx[:, 0]], b0_i64[idx[:, 1]], b0_i64[idx[:, 2]], b0_i64[idx[:, 3]]
            # Exact H_4 Walsh-Hadamard transform in int64 (CUDA-safe, zero einsum)
            A_mix = torch.stack(
                [a0 + a1 + a2 + a3, a0 - a1 + a2 - a3, a0 + a1 - a2 - a3, a0 - a1 - a2 + a3], dim=1
            ).reshape(4 * nb, k)
            b_mix = torch.stack(
                [b0 + b1 + b2 + b3, b0 - b1 + b2 - b3, b0 + b1 - b2 - b3, b0 - b1 - b2 + b3], dim=1
            ).reshape(4 * nb)
            A_out[4 * s : 4 * e] = wrap_q(A_mix, q).to(torch.float32)
            b_out[4 * s : 4 * e] = wrap_q(b_mix, q)
        return A_out, b_out

    raise ValueError(f"Unknown ORA augmentation mode={mode!r}")


def theoretical_ols_attenuation(gamma: float, max_r: int = 20) -> float:
    """Theorem 3.1 exact Euclidean OLS attenuation kappa_OLS(gamma) = 2 * sum_{r>=1} (-1)^{r-1} exp(-r^2 * gamma)."""
    total = 0.0
    for r in range(1, max_r + 1):
        term = math.exp(-(r * r) * gamma)
        total += term if (r % 2 == 1) else -term
    return 2.0 * total


def compute_gamma_delta(h_cool: int, sigma_cool_ratio: float, sigma_e_ratio: float) -> Tuple[float, float, float]:
    """Return (sigma_tot_over_q, gamma, delta) matching Section 3.2 definitions."""
    sc_q = sigma_cool_ratio / math.sqrt(12.0)
    se_q = sigma_e_ratio / math.sqrt(12.0)
    sigma_tot_q = math.sqrt(h_cool * (sc_q ** 2) + (se_q ** 2))
    gamma = 2.0 * (math.pi ** 2) * (sigma_tot_q ** 2)
    delta = 2.0 * (math.pi ** 2) * (sc_q ** 2)
    return sigma_tot_q, gamma, delta
