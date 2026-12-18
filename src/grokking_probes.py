"""Mechanistic Interpretability Probes (M1-M6) & White-Box vs. Black-Box Evaluation for Pillar 2.

Implements:
- Exact ranking metrics (A_prefix, exact min-heap rank-sum A_enum, recovered_15k, AUC-ROC, Top-k Recall)
- M1: Angular loss, prediction radius mean_r, circular coherence
- M2: Per-head incoming attention mass, support enrichment ratio, attention entropy
- M3: Input-angle Jacobian Frobenius norm (grad_attr) and max-pooling selection frequency
- M4: 64-bin Partial-Sum Harmonic DFT energy (Clock vs. Pizza circuit diagnostic)
- M5: Causal ablations (Restricted, Excluded-Pos, Control-NonSupport, Excluded-Head)
- M6: Black-box perturbation distinguisher (2604.03903 Sec. 3) vs. White-box XAI scorers + wall-clock timing
"""

from __future__ import annotations

import heapq
import itertools
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.lwe_data import wrap_q
from src.transformer_lwe import LWETransformerEncoder, compute_angular_loss


def compute_exact_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U AUC-ROC for binary labels (0/1) without external dependencies."""
    pos = scores[labels != 0]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / (pos.size * neg.size))


def compute_a_enum_exact(
    true_ranks_1based: Tuple[int, ...],
    c_total: int,
    max_cap: int = 100_000,
) -> int:
    """Exact 1-based rank of true_ranks_1based under rank-sum priority enumeration (tie-break by max rank).

    Returns -1 if the true subset does not appear within max_cap enumerations.
    """
    k = len(true_ranks_1based)
    if k == 0:
        return 1
    target = tuple(sorted(int(r) for r in true_ranks_1based))
    init = tuple(range(1, k + 1))
    if target == init:
        return 1

    # Quick lower-bound check: if rank_sum is massive, still run up to max_cap cleanly.
    heap: List[Tuple[int, int, Tuple[int, ...]]] = [(sum(init), init[-1], init)]
    visited = {init}
    count = 0

    while heap and count < max_cap:
        r_sum, _, cur = heapq.heappop(heap)
        count += 1
        if cur == target:
            return count
        # Generate strictly increasing +1 neighbor subsets
        for idx in range(k):
            nxt_val = cur[idx] + 1
            if nxt_val > c_total:
                continue
            if idx + 1 < k and nxt_val >= cur[idx + 1]:
                continue
            nxt = cur[:idx] + (nxt_val,) + cur[idx + 1 :]
            if nxt not in visited:
                visited.add(nxt)
                heapq.heappush(heap, (r_sum + 1, nxt[-1], nxt))

    return -1


def compute_ranking_metrics(
    scores: np.ndarray,
    s_true_sub: np.ndarray,
    max_enum_cap: int = 100_000,
    recovery_budget: int = 15_000,
) -> Dict[str, Any]:
    """Compute A_prefix, A_enum, recovered_15k, AUC-ROC, and Top-k Recall for coordinate scores."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = (np.asarray(s_true_sub).reshape(-1) != 0).astype(np.int64)
    c = int(scores.shape[0])
    support = np.where(labels != 0)[0]
    k_supp = int(support.size)

    if k_supp == 0:
        return {
            "k_supp": 0,
            "r_max": 0,
            "A_prefix": 1,
            "A_enum": 1,
            "recovered_15k": 1,
            "auc_roc": float("nan"),
            "top_k_recall": 1.0,
        }

    # Descending order -> 1-based rank (deterministic tie-break by index)
    order = np.argsort(-scores, kind="mergesort")
    ranks = np.empty(c, dtype=np.int64)
    ranks[order] = np.arange(1, c + 1, dtype=np.int64)

    true_ranks = tuple(sorted(int(ranks[j]) for j in support))
    r_max = max(true_ranks)
    a_prefix = int(math.comb(r_max, k_supp))
    a_enum = compute_a_enum_exact(true_ranks, c, max_cap=max_enum_cap)
    recovered = int(1 <= a_enum <= recovery_budget)
    top_k_set = set(int(j) for j in order[:k_supp])
    recall = float(sum(1 for j in support if int(j) in top_k_set) / float(k_supp))
    auc = compute_exact_auc(scores, labels)

    return {
        "k_supp": k_supp,
        "r_max": int(r_max),
        "A_prefix": a_prefix,
        "A_enum": int(a_enum),
        "recovered_15k": recovered,
        "auc_roc": float(auc),
        "top_k_recall": recall,
    }


@torch.no_grad()
def evaluate_m1_m2(
    model: LWETransformerEncoder,
    a_eval: torch.Tensor,
    b_eval: torch.Tensor,
    q: int,
    c_cruel: int,
    support_idx: Sequence[int],
    alpha: float = 0.1,
    beta: float = 0.1,
    batch_size: int = 512,
    ablate_heads: Optional[Dict[int, List[int]]] = None,
    mask_positions: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Compute M1 (loss, mean_r, coherence) and M2 (attention mass, enrichment, entropy) on eval set."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    N, n = a_eval.shape
    L = model.n_layers
    H = model.n_heads

    total_loss = 0.0
    total_mse = 0.0
    total_pen = 0.0
    total_r = 0.0
    total_coh = 0.0
    in_mass_sum = torch.zeros((L, H, n), dtype=torch.float64, device=dev)
    ent_sum = torch.zeros((L, H), dtype=torch.float64, device=dev)
    pool_counts = torch.zeros((n,), dtype=torch.float64, device=dev)

    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        bs = en - st
        ab = a_eval[st:en].to(dev)
        bb = b_eval[st:en].to(dev)
        xy, internals = model(
            ab,
            q=q,
            c_cruel=c_cruel,
            return_internals=True,
            ablate_heads=ablate_heads,
            mask_positions=mask_positions,
        )
        _, stats = compute_angular_loss(xy, bb, q=q, alpha=alpha, beta=beta)
        total_loss += stats["loss"] * bs
        total_mse += stats["mse"] * bs
        total_pen += stats["penalty"] * bs
        total_r += stats["mean_r"] * bs
        total_coh += stats["coherence"] * bs

        for l_idx, attn_w in enumerate(internals["attn_weights"]):
            # attn_w: (bs, H, n, n); incoming mass to key j averaged over queries
            in_mass_sum[l_idx] += attn_w.mean(dim=2).sum(dim=0, dtype=torch.float64)
            ent = -(attn_w * (attn_w + 1e-12).log()).sum(dim=-1)  # (bs, H, n)
            ent_sum[l_idx] += ent.mean(dim=-1).sum(dim=0, dtype=torch.float64)

        p_idx = internals["pool_indices"].reshape(-1)
        pool_counts += torch.bincount(p_idx, minlength=n).to(torch.float64)

    if was_training:
        model.train()

    in_mass = (in_mass_sum / float(N)).cpu()  # (L, H, n)
    attn_entropy = (ent_sum / float(N)).cpu()  # (L, H)
    maxpool_freq = (pool_counts / pool_counts.sum().clamp_min(1.0)).cpu().numpy()  # (n,)

    supp = [int(i) for i in support_idx]
    baseline_mass = max(len(supp) / float(n), 1e-12)
    supp_mass = in_mass[:, :, supp].sum(dim=-1) if supp else torch.zeros((L, H))
    enrichment = supp_mass / baseline_mass
    wb_attn_vec = in_mass.mean(dim=(0, 1)).numpy()  # (n,)

    return {
        "loss": total_loss / float(N),
        "mse": total_mse / float(N),
        "penalty": total_pen / float(N),
        "mean_r": total_r / float(N),
        "coherence": total_coh / float(N),
        "support_attn_mass": supp_mass.tolist(),
        "enrichment_ratio": enrichment.tolist(),
        "max_enrichment": float(enrichment.max().item()) if supp else 0.0,
        "mean_enrichment": float(enrichment.mean().item()) if supp else 0.0,
        "per_layer_enrichment": enrichment.mean(dim=1).tolist(),
        "attn_entropy": attn_entropy.tolist(),
        "mean_attn_entropy": float(attn_entropy.mean().item()),
        "wb_attn": wb_attn_vec,
        "maxpool_freq": maxpool_freq,
        "pool_support_enrichment": float(maxpool_freq[supp].sum() / baseline_mass) if supp else 0.0,
    }


def compute_m3_whitebox_bundle(
    model: LWETransformerEncoder,
    a_eval: torch.Tensor,
    q: int,
    c_cruel: int,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Single-pass extraction of WB-Grad (Jacobian Frobenius norm), WB-Attn, and WB-Pool + timing."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    N, n = a_eval.shape
    L = model.n_layers
    H = model.n_heads

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    grad_sum = torch.zeros(n, dtype=torch.float64, device=dev)
    attn_sum = torch.zeros(n, dtype=torch.float64, device=dev)
    pool_counts = torch.zeros(n, dtype=torch.float64, device=dev)

    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        ab = a_eval[st:en].to(dev)
        xy, internals = model(ab, q=q, c_cruel=c_cruel, return_internals=True, retain_ang_grad=True)
        ang = internals["ang"]  # (bs, n, 2)

        gx = torch.autograd.grad(xy[:, 0].sum(), ang, retain_graph=True)[0]
        gy = torch.autograd.grad(xy[:, 1].sum(), ang, retain_graph=False)[0]
        j_norm = torch.sqrt((gx * gx).sum(dim=-1) + (gy * gy).sum(dim=-1) + 1e-12)  # (bs, n)
        grad_sum += j_norm.detach().sum(dim=0, dtype=torch.float64)

        with torch.no_grad():
            for attn_w in internals["attn_weights"]:
                attn_sum += attn_w.mean(dim=2).sum(dim=(0, 1), dtype=torch.float64)
            p_idx = internals["pool_indices"].reshape(-1)
            pool_counts += torch.bincount(p_idx, minlength=n).to(torch.float64)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    if was_training:
        model.train()

    wb_grad = (grad_sum / float(N)).cpu().numpy()
    wb_attn = (attn_sum / float(N * L * H)).cpu().numpy()
    wb_pool = (pool_counts / pool_counts.sum().clamp_min(1.0)).cpu().numpy()

    return {
        "wb_grad": wb_grad,
        "wb_attn": wb_attn,
        "wb_pool": wb_pool,
        "wall_time_ms": float(wall_ms),
    }


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = float(np.std(x))
    if sd < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    return (x - float(np.mean(x))) / sd


@torch.no_grad()
def compute_bb_perturb_scores(
    model: LWETransformerEncoder,
    a_probe: torch.Tensor,
    q: int,
    c_cruel: int,
    batch_size: int = 1000,
) -> Tuple[np.ndarray, float]:
    """Exact arXiv:2604.03903 Sec. 3 black-box perturbation distinguisher: |T(a) - T(a + (q/2) e_j)|."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    N = a_probe.shape[0]
    a_dev = a_probe.to(dev)
    half_q = q // 2

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    # Baseline forward pass
    base_preds: List[torch.Tensor] = []
    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        base_preds.append(model(a_dev[st:en], q=q, c_cruel=c_cruel, return_internals=False))
    base_xy = torch.cat(base_preds, dim=0)  # (N, 2)

    scores = np.zeros(c_cruel, dtype=np.float64)
    a_pert = a_dev.clone()
    for j in range(c_cruel):
        orig_col = a_dev[:, j]
        a_pert[:, j] = wrap_q(orig_col + half_q, q)
        pert_preds: List[torch.Tensor] = []
        for st in range(0, N, batch_size):
            en = min(st + batch_size, N)
            pert_preds.append(model(a_pert[st:en], q=q, c_cruel=c_cruel, return_internals=False))
        pert_xy = torch.cat(pert_preds, dim=0)
        scores[j] = float((base_xy - pert_xy).norm(dim=-1).mean().item())
        a_pert[:, j] = orig_col

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    if was_training:
        model.train()

    return scores, float(wall_ms)


def evaluate_m6_wb_vs_bb(
    model: LWETransformerEncoder,
    a_probe: torch.Tensor,
    s_true: torch.Tensor,
    q: int,
    c_cruel: int,
    max_enum_cap: int = 100_000,
    recovery_budget: int = 15_000,
) -> Dict[str, Any]:
    """Compare BB perturbation vs WB-Grad, WB-Attn, WB-Pool, WB-Combined on cruel coordinates [0:c_cruel]."""
    s_cruel = s_true[:c_cruel].detach().cpu().numpy()

    bb_scores, bb_ms = compute_bb_perturb_scores(model, a_probe, q=q, c_cruel=c_cruel)
    wb = compute_m3_whitebox_bundle(model, a_probe, q=q, c_cruel=c_cruel)
    wb_ms = wb["wall_time_ms"]

    wb_grad = wb["wb_grad"][:c_cruel]
    wb_attn = wb["wb_attn"][:c_cruel]
    wb_pool = wb["wb_pool"][:c_cruel]
    wb_comb = _zscore(wb_grad) + _zscore(wb_attn) + _zscore(wb_pool)

    scorers = {
        "bb_perturb": (bb_scores, bb_ms),
        "wb_grad": (wb_grad, wb_ms),
        "wb_attn": (wb_attn, wb_ms),
        "wb_pool": (wb_pool, wb_ms),
        "wb_combined": (wb_comb, wb_ms),
    }

    out: Dict[str, Any] = {}
    for name, (sc, t_ms) in scorers.items():
        m = compute_ranking_metrics(sc, s_cruel, max_enum_cap=max_enum_cap, recovery_budget=recovery_budget)
        m["wall_time_ms"] = float(t_ms)
        m["speedup_vs_bb"] = float(bb_ms / max(t_ms, 1e-6))
        m["scores"] = sc.tolist()
        out[name] = m
    return out


def _circular_interpolate_empty_bins(M: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Fill any empty angular bins (count == 0) via circular linear interpolation along dim 0."""
    B = M.shape[0]
    valid = torch.where(counts > 0)[0]
    if valid.numel() == B or valid.numel() == 0:
        return M
    M_out = M.clone()
    valid_list = valid.tolist()
    for b in range(B):
        if counts[b] > 0:
            continue
        # Find nearest previous and next valid bins circularly
        prev_b = max((v for v in valid_list if v < b), default=valid_list[-1])
        next_b = min((v for v in valid_list if v > b), default=valid_list[0])
        d_prev = (b - prev_b) % B
        d_next = (next_b - b) % B
        tot = max(d_prev + d_next, 1)
        w_next = float(d_prev) / float(tot)
        M_out[b] = (1.0 - w_next) * M[prev_b] + w_next * M[next_b]
    return M_out


@torch.no_grad()
def compute_m4_partial_sum_dft(
    model: LWETransformerEncoder,
    a_eval: torch.Tensor,
    q: int,
    c_cruel: int,
    support_idx: Sequence[int],
    n_bins: int = 64,
    harmonics: Sequence[int] = (1, 2, 3),
    batch_size: int = 512,
    max_subsets_per_size: int = 5,
) -> Dict[str, Any]:
    """M4: 64-bin Partial-Sum Harmonic DFT across layers 1..L + output xy (Clock vs. Pizza probe)."""
    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    N = a_eval.shape[0]
    L = model.n_layers
    supp = sorted(int(i) for i in support_idx)
    h = len(supp)
    if h == 0:
        return {"by_layer_size": {}, "harmonics": list(harmonics)}

    # Collect pooled layer activations (L layers) and final xy across D_val
    layer_reps: List[List[torch.Tensor]] = [[] for _ in range(L)]
    xy_list: List[torch.Tensor] = []

    for st in range(0, N, batch_size):
        en = min(st + batch_size, N)
        ab = a_eval[st:en].to(dev)
        xy, internals = model(ab, q=q, c_cruel=c_cruel, return_internals=True)
        xy_list.append(xy.detach().cpu())
        # hidden_states[1..L] correspond to post-block representations of layers 1..L
        for l_idx in range(L):
            h_l = internals["hidden_states"][l_idx + 1]  # (bs, n, d)
            u_l = h_l.max(dim=1).values.detach().cpu()  # (bs, d)
            layer_reps[l_idx].append(u_l)

    if was_training:
        model.train()

    reps: Dict[str, torch.Tensor] = {f"layer_{l_idx + 1}": torch.cat(layer_reps[l_idx], dim=0) for l_idx in range(L)}
    reps["output_xy"] = torch.cat(xy_list, dim=0)

    a_cpu = a_eval.detach().cpu().to(torch.int64)
    # Build subsets S' by size 1..h
    subsets_by_size: Dict[int, List[Tuple[int, ...]]] = {}
    for sz in range(1, h + 1):
        all_subs = list(itertools.combinations(supp, sz))
        if h <= 4 or len(all_subs) <= max_subsets_per_size:
            subsets_by_size[sz] = all_subs
        else:
            # Deterministic evenly spaced selection up to max_subsets_per_size
            idxs = np.linspace(0, len(all_subs) - 1, max_subsets_per_size, dtype=int)
            subsets_by_size[sz] = [all_subs[i] for i in idxs]

    by_layer_size: Dict[str, Dict[str, Dict[str, float]]] = {}
    for rep_name, U in reps.items():
        U_f64 = U.to(torch.float64)
        d = U_f64.shape[1]
        by_layer_size[rep_name] = {}
        for sz, subs in subsets_by_size.items():
            acc_k = {int(k): [] for k in harmonics}
            for sub in subs:
                # Partial sum mod q mapped to [0, 2*pi)
                psum = a_cpu[:, list(sub)].sum(dim=1) % q  # [0, q-1]
                bin_id = torch.floor(psum.to(torch.float64) * (float(n_bins) / float(q))).to(torch.long)
                bin_id = bin_id.clamp(0, n_bins - 1)

                M = torch.zeros((n_bins, d), dtype=torch.float64)
                counts = torch.zeros(n_bins, dtype=torch.float64)
                M.index_add_(0, bin_id, U_f64)
                counts.index_add_(0, bin_id, torch.ones(N, dtype=torch.float64))
                M = M / counts.clamp_min(1.0).unsqueeze(1)
                M = _circular_interpolate_empty_bins(M, counts)

                M_centered = M - M.mean(dim=0, keepdim=True)
                F_spec = torch.fft.rfft(M_centered, dim=0)  # (n_bins//2 + 1, d)
                power = (F_spec.real ** 2 + F_spec.imag ** 2).sum(dim=1)  # (n_bins//2 + 1,)
                total_p = float(power[1:].sum().item()) + 1e-12
                for k in harmonics:
                    acc_k[int(k)].append(float(power[k].item()) / total_p)

            by_layer_size[rep_name][f"size_{sz}"] = {
                f"k{k}": float(np.mean(vals)) for k, vals in acc_k.items()
            }

    return {
        "n_bins": n_bins,
        "h_support": h,
        "harmonics": [int(k) for k in harmonics],
        "by_layer_size": by_layer_size,
    }


@torch.no_grad()
def compute_m5_causal_ablation(
    model: LWETransformerEncoder,
    a_eval: torch.Tensor,
    b_eval: torch.Tensor,
    q: int,
    c_cruel: int,
    support_idx: Sequence[int],
    alpha: float = 0.1,
    beta: float = 0.1,
    batch_size: int = 512,
) -> Dict[str, Any]:
    """M5: Causal Restricted, Excluded-Pos, Control-NonSupport, and Excluded-Head ablations."""
    n = a_eval.shape[1]
    L = model.n_layers
    H = model.n_heads
    supp = sorted(int(i) for i in support_idx)
    supp_set = set(supp)

    base = evaluate_m1_m2(
        model, a_eval, b_eval, q=q, c_cruel=c_cruel, support_idx=supp, alpha=alpha, beta=beta, batch_size=batch_size
    )
    base_coh = base["coherence"]
    base_loss = base["loss"]

    # 1. Restricted: mask ALL non-support positions (keep ONLY support S)
    mask_non_supp = torch.ones(n, dtype=torch.bool)
    if supp:
        mask_non_supp[supp] = False
    restr = evaluate_m1_m2(
        model,
        a_eval,
        b_eval,
        q=q,
        c_cruel=c_cruel,
        support_idx=supp,
        alpha=alpha,
        beta=beta,
        batch_size=batch_size,
        mask_positions=mask_non_supp,
    )

    # 2. Excluded-Pos: mask each single support position j in S
    excl_drops: List[float] = []
    excl_cohs: Dict[int, float] = {}
    for j in supp:
        mp = torch.zeros(n, dtype=torch.bool)
        mp[j] = True
        r_j = evaluate_m1_m2(
            model, a_eval, b_eval, q=q, c_cruel=c_cruel, support_idx=supp, alpha=alpha, beta=beta, batch_size=batch_size, mask_positions=mp
        )
        excl_cohs[j] = r_j["coherence"]
        excl_drops.append(base_coh - r_j["coherence"])

    # 3. Control-NonSupport: mask 4 non-support positions individually
    non_supp = [j for j in range(n) if j not in supp_set][:4]
    ctrl_drops: List[float] = []
    for j in non_supp:
        mp = torch.zeros(n, dtype=torch.bool)
        mp[j] = True
        r_j = evaluate_m1_m2(
            model, a_eval, b_eval, q=q, c_cruel=c_cruel, support_idx=supp, alpha=alpha, beta=beta, batch_size=batch_size, mask_positions=mp
        )
        ctrl_drops.append(base_coh - r_j["coherence"])

    # 4. Excluded-Head: ablate each (l, h) individually
    head_drop = np.zeros((L, H), dtype=np.float64)
    for l_idx in range(L):
        for h_idx in range(H):
            r_lh = evaluate_m1_m2(
                model,
                a_eval,
                b_eval,
                q=q,
                c_cruel=c_cruel,
                support_idx=supp,
                alpha=alpha,
                beta=beta,
                batch_size=batch_size,
                ablate_heads={l_idx: [h_idx]},
            )
            head_drop[l_idx, h_idx] = base_coh - r_lh["coherence"]

    return {
        "base_coherence": float(base_coh),
        "base_loss": float(base_loss),
        "restricted_coherence": float(restr["coherence"]),
        "restricted_loss": float(restr["loss"]),
        "restricted_retention": float(restr["coherence"] / max(base_coh, 1e-6)),
        "excluded_pos_mean_drop": float(np.mean(excl_drops)) if excl_drops else 0.0,
        "excluded_pos_coherences": excl_cohs,
        "control_nonsupport_mean_drop": float(np.mean(ctrl_drops)) if ctrl_drops else 0.0,
        "head_ablation_drop": head_drop.tolist(),
        "max_head_drop": float(head_drop.max()) if head_drop.size else 0.0,
    }
