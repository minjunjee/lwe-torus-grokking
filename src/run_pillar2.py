"""Runner for Pillar 2 experiments (Exp 4, Exp 5A, Exp 5B, Exp 6, Exp 7, & Autonomous Fallback Grid)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

from src.cool_solvers import _chunked_xtx_f64, solve_euclidean_stepwise, solve_torus_hybrid
from src.grokking_probes import (
    compute_m3_whitebox_bundle,
    compute_m4_partial_sum_dft,
    compute_m5_causal_ablation,
    compute_ranking_metrics,
    evaluate_m1_m2,
    evaluate_m6_wb_vs_bb,
)
from src.lwe_data import generate_synthetic_full_lwe, sample_sparse_secret, wrap_q
from src.transformer_lwe import LWETransformerEncoder, compute_angular_loss


def write_csv_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    tmp.replace(path)


def sample_cruel_cool_secret(
    n: int,
    c_cruel: int,
    h_cruel: int,
    h_cool: int,
    seed: int,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Sample binary sparse vector with exact h_cruel active bits in [0:c_cruel] and h_cool in [c_cruel:n]."""
    s = torch.zeros(n, dtype=torch.int64)
    if h_cruel > 0:
        s[:c_cruel] = sample_sparse_secret(c_cruel, h_cruel, "binary", seed=seed, device="cpu")
    if h_cool > 0 and c_cruel < n:
        s[c_cruel:] = sample_sparse_secret(n - c_cruel, h_cool, "binary", seed=seed + 7919, device="cpu")
    return s.to(device)


def compute_grad_snr_snapshot(
    model: LWETransformerEncoder,
    batch_fn,
    q: int,
    c_cruel: int,
    support_idx: List[int],
    alpha: float,
    beta: float,
    n_probes: int = 8,
) -> Dict[str, float]:
    """Compute mini-batch gradient SNR: ||E[g]||^2 / E[||g - E[g]||^2] overall and on pos_emb support."""
    was_training = model.training
    model.train()
    grads_all: List[torch.Tensor] = []
    pos_supp_norms: List[float] = []
    pos_non_norms: List[float] = []
    supp_set = set(support_idx)
    non_supp = [j for j in range(model.n) if j not in supp_set]

    for _ in range(n_probes):
        model.zero_grad(set_to_none=True)
        ab, bb = batch_fn()
        xy = model(ab, q=q, c_cruel=c_cruel, return_internals=False)
        loss, _ = compute_angular_loss(xy, bb, q=q, alpha=alpha, beta=beta)
        loss.backward()
        g_vec = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])
        grads_all.append(g_vec)
        if model.pos_emb.weight.grad is not None and support_idx and non_supp:
            pg = model.pos_emb.weight.grad.detach()
            pos_supp_norms.append(float(pg[support_idx].norm(dim=-1).mean().item()))
            pos_non_norms.append(float(pg[non_supp].norm(dim=-1).mean().item()))

    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()

    G = torch.stack(grads_all, dim=0)  # (K, P)
    g_mean = G.mean(dim=0)
    sig_sq = float((g_mean * g_mean).sum().item())
    noise_sq = float(((G - g_mean.unsqueeze(0)) ** 2).sum(dim=-1).mean().item())
    grad_snr = sig_sq / (noise_sq + 1e-12)
    pos_ratio = float(np.mean(pos_supp_norms) / max(float(np.mean(pos_non_norms)), 1e-12)) if pos_supp_norms else 1.0
    return {
        "grad_snr": float(grad_snr),
        "grad_signal_norm": math.sqrt(max(sig_sq, 0.0)),
        "grad_noise_norm": math.sqrt(max(noise_sq, 0.0)),
        "pos_emb_support_grad_ratio": pos_ratio,
    }


def train_single_run(
    run_id: str,
    n: int,
    q: int,
    c_cruel: int,
    s_true: torch.Tensor,
    sigma_cool_ratio: float,
    sigma_e_ratio: float,
    sigma_e_abs: Optional[float],
    total_seen_examples: int,
    repetition_R: int,
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    probe_cfg: Dict[str, Any],
    seed_data: int,
    seed_init: int,
    device: str = "cuda:0",
    ckpt_dir: Optional[Path] = None,
    log_grad_snr_steps: int = 0,
    early_stop_post_grok_steps: int = 2000,
    run_m4_m5: bool = True,
) -> Dict[str, Any]:
    """Train one LWETransformerEncoder run and collect full M1-M6 mechanistic interpretability trajectories."""
    dev = torch.device(device)
    torch.manual_seed(seed_init)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed_init)

    batch_size = int(train_cfg["batch_size"])
    total_steps = max(1, int(total_seen_examples) // batch_size)
    probe_every = int(train_cfg.get("probe_every_steps", 500))
    alpha = float(train_cfg.get("loss_alpha", 0.1))
    beta = float(train_cfg.get("loss_beta", 0.1))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    lr = float(train_cfg.get("lr", 3e-4))
    wd = float(train_cfg.get("weight_decay", 1e-2))
    betas = tuple(float(x) for x in train_cfg.get("betas", [0.9, 0.999]))
    warmup_steps = int(train_cfg.get("warmup_steps", 200))

    val_size = int(probe_cfg.get("val_size", 4096))
    train_probe_size = int(probe_cfg.get("train_probe_size", 4096))
    dist_probe_size = int(probe_cfg.get("distinguisher_probe_size", 1000))
    dft_bins = int(probe_cfg.get("dft_angle_bins", 64))
    dft_harmonics = tuple(int(k) for k in probe_cfg.get("dft_harmonics", [1, 2, 3]))
    max_attempts = int(probe_cfg.get("blackbox_max_attempts", 15000))

    s_true_cpu = s_true.detach().cpu().to(torch.int64)
    support_all = torch.where(s_true_cpu != 0)[0].tolist()
    support_cruel = torch.where(s_true_cpu[:c_cruel] != 0)[0].tolist()

    # Generate fixed evaluation sets (completely independent seeds!)
    a_val, b_val = generate_synthetic_full_lwe(
        val_size, n, q, c_cruel, sigma_cool_ratio, sigma_e_ratio, s_true_cpu,
        seed=seed_data + 1_000_003, device=dev, sigma_e_abs=sigma_e_abs
    )
    a_dist, _ = generate_synthetic_full_lwe(
        dist_probe_size, n, q, c_cruel, sigma_cool_ratio, sigma_e_ratio, s_true_cpu,
        seed=seed_data + 2_000_003, device=dev, sigma_e_abs=sigma_e_abs
    )

    # Training dataset: stream fresh batches if R == 1; pre-materialize D_0 on GPU in int32 if R > 1
    unique_D0 = max(batch_size, int(total_seen_examples) // max(1, int(repetition_R)))
    stream_online = (int(repetition_R) == 1)
    if stream_online:
        A_train = None
        b_train = None
        a_tr_probe, b_tr_probe = generate_synthetic_full_lwe(
            train_probe_size, n, q, c_cruel, sigma_cool_ratio, sigma_e_ratio, s_true_cpu,
            seed=seed_data + 3_000_003, device=dev, sigma_e_abs=sigma_e_abs
        )
    else:
        A_train, b_train = generate_synthetic_full_lwe(
            unique_D0, n, q, c_cruel, sigma_cool_ratio, sigma_e_ratio, s_true_cpu,
            seed=seed_data, device=dev, sigma_e_abs=sigma_e_abs
        )
        tp_n = min(train_probe_size, unique_D0)
        a_tr_probe, b_tr_probe = A_train[:tp_n], b_train[:tp_n]

    model = LWETransformerEncoder(
        n=n,
        n_layers=int(model_cfg.get("n_layers", 4)),
        d_model=int(model_cfg.get("d_model", 256)),
        n_heads=int(model_cfg.get("n_heads", 4)),
        ffn_dim=int(model_cfg.get("ffn_dim", 1024)),
        activation=str(model_cfg.get("activation", "gelu")),
        dropout=float(model_cfg.get("dropout", 0.0)),
        use_cool_cruel_emb=bool(model_cfg.get("use_cool_cruel_emb", True)),
        norm_first=bool(model_cfg.get("norm_first", True)),
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)

    shuf_gen = torch.Generator(device=dev)
    shuf_gen.manual_seed(seed_init + 999)
    perm = None if stream_online else torch.randperm(unique_D0, generator=shuf_gen, device=dev)
    cursor = 0
    stream_counter = 0

    def next_train_batch() -> Tuple[torch.Tensor, torch.Tensor]:
        nonlocal perm, cursor, stream_counter
        if stream_online:
            stream_counter += 1
            return generate_synthetic_full_lwe(
                batch_size, n, q, c_cruel, sigma_cool_ratio, sigma_e_ratio, s_true_cpu,
                seed=seed_data + stream_counter * 104729, device=dev, sigma_e_abs=sigma_e_abs
            )
        assert A_train is not None and b_train is not None and perm is not None
        if cursor + batch_size > unique_D0:
            perm = torch.randperm(unique_D0, generator=shuf_gen, device=dev)
            cursor = 0
        idx = perm[cursor : cursor + batch_size]
        cursor += batch_size
        return A_train[idx], b_train[idx]

    milestones_frac = train_cfg.get("save_full_ckpt_milestones", [0.0, 0.25, 0.5, 0.75, 1.0])
    milestone_steps = sorted(set(int(round(f * total_steps)) for f in milestones_frac))
    grad_snr_targets = {10, 50, 100, 250, 500, 1000, 2000, 5000} if log_grad_snr_steps > 0 else set()

    trajectory: List[Dict[str, Any]] = []
    grad_snr_log: List[Dict[str, Any]] = []
    milestones_data: List[Dict[str, Any]] = []
    saved_ckpts: List[str] = []

    grok_thresholds_hit = set()
    first_grok_step: Optional[int] = None
    post_grok_high_steps = 0
    t_start = time.perf_counter()

    def run_probe_step(step: int, is_milestone: bool = False, tag: str = "") -> Dict[str, Any]:
        tr_m = evaluate_m1_m2(
            model, a_tr_probe, b_tr_probe, q=q, c_cruel=c_cruel, support_idx=support_cruel, alpha=alpha, beta=beta
        )
        va_m = evaluate_m1_m2(
            model, a_val, b_val, q=q, c_cruel=c_cruel, support_idx=support_cruel, alpha=alpha, beta=beta
        )
        wb_b = compute_m3_whitebox_bundle(model, a_dist, q=q, c_cruel=c_cruel)
        wb_g_c = wb_b["wb_grad"][:c_cruel]
        wb_a_c = wb_b["wb_attn"][:c_cruel]
        wb_p_c = wb_b["wb_pool"][:c_cruel]
        g_norm = (wb_g_c - wb_g_c.mean()) / (wb_g_c.std() + 1e-12)
        a_norm = (wb_a_c - wb_a_c.mean()) / (wb_a_c.std() + 1e-12)
        p_norm = (wb_p_c - wb_p_c.mean()) / (wb_p_c.std() + 1e-12)
        wb_comb = g_norm + a_norm + p_norm

        s_c_np = s_true_cpu[:c_cruel].numpy()
        rk_grad = compute_ranking_metrics(wb_g_c, s_c_np, max_enum_cap=20000, recovery_budget=max_attempts)
        rk_attn = compute_ranking_metrics(wb_a_c, s_c_np, max_enum_cap=20000, recovery_budget=max_attempts)
        rk_pool = compute_ranking_metrics(wb_p_c, s_c_np, max_enum_cap=20000, recovery_budget=max_attempts)
        rk_comb = compute_ranking_metrics(wb_comb, s_c_np, max_enum_cap=20000, recovery_budget=max_attempts)

        base_mass = max(len(support_cruel) / float(n), 1e-12)
        grad_all = wb_b["wb_grad"]
        grad_enrich = float(grad_all[support_cruel].sum() / (grad_all.sum() + 1e-12) / base_mass) if support_cruel else 0.0

        row: Dict[str, Any] = {
            "step": int(step),
            "seen_examples": int(step * batch_size),
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
            "train_loss": round(tr_m["loss"], 5),
            "train_coherence": round(tr_m["coherence"], 5),
            "train_mean_r": round(tr_m["mean_r"], 5),
            "val_loss": round(va_m["loss"], 5),
            "val_coherence": round(va_m["coherence"], 5),
            "val_mean_r": round(va_m["mean_r"], 5),
            "attn_max_enrichment": round(va_m["max_enrichment"], 4),
            "attn_mean_enrichment": round(va_m["mean_enrichment"], 4),
            "attn_per_layer_enrichment": [round(x, 4) for x in va_m["per_layer_enrichment"]],
            "attn_mean_entropy": round(va_m["mean_attn_entropy"], 4),
            "pool_support_enrichment": round(va_m["pool_support_enrichment"], 4),
            "grad_support_enrichment": round(grad_enrich, 4),
            "wb_grad_auc": round(rk_grad["auc_roc"], 5),
            "wb_grad_A_enum": int(rk_grad["A_enum"]),
            "wb_attn_auc": round(rk_attn["auc_roc"], 5),
            "wb_attn_A_enum": int(rk_attn["A_enum"]),
            "wb_pool_auc": round(rk_pool["auc_roc"], 5),
            "wb_pool_A_enum": int(rk_pool["A_enum"]),
            "wb_comb_auc": round(rk_comb["auc_roc"], 5),
            "wb_comb_A_enum": int(rk_comb["A_enum"]),
            "wb_comb_recovered_15k": int(rk_comb["recovered_15k"]),
        }
        trajectory.append(row)

        if is_milestone:
            ms: Dict[str, Any] = {"step": int(step), "seen_examples": int(step * batch_size), "tag": tag}
            if run_m4_m5:
                ms["m4_dft"] = compute_m4_partial_sum_dft(
                    model, a_val, q=q, c_cruel=c_cruel, support_idx=support_cruel, n_bins=dft_bins, harmonics=dft_harmonics
                )
                ms["m5_ablation"] = compute_m5_causal_ablation(
                    model, a_val, b_val, q=q, c_cruel=c_cruel, support_idx=support_cruel, alpha=alpha, beta=beta
                )
            m6 = evaluate_m6_wb_vs_bb(
                model, a_dist, s_true_cpu, q=q, c_cruel=c_cruel, max_enum_cap=100_000, recovery_budget=max_attempts
            )
            # Strip raw score vectors from JSON summary to keep files compact
            ms["m6_wb_vs_bb"] = {k_m: {kk: vv for kk, vv in v_m.items() if kk != "scores"} for k_m, v_m in m6.items()}
            milestones_data.append(ms)

            if ckpt_dir is not None and len(saved_ckpts) < 6:
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_path = ckpt_dir / f"{run_id}_step{step}.pt"
                torch.save(
                    {
                        "run_id": run_id,
                        "step": int(step),
                        "seen_examples": int(step * batch_size),
                        "n": n,
                        "q": q,
                        "c_cruel": c_cruel,
                        "s_true": s_true_cpu,
                        "sigma_cool_ratio": sigma_cool_ratio,
                        "sigma_e_ratio": sigma_e_ratio,
                        "sigma_e_abs": sigma_e_abs,
                        "seed_data": seed_data,
                        "model_cfg": model_cfg,
                        "val_coherence": va_m["coherence"],
                        "val_mean_r": va_m["mean_r"],
                        "state_dict": model.state_dict(),
                    },
                    ckpt_path,
                )
                saved_ckpts.append(str(ckpt_path))
        return row

    # Step 0 initial probe
    run_probe_step(0, is_milestone=(0 in milestone_steps), tag="init")

    final_step_executed = 0
    for step in range(1, total_steps + 1):
        final_step_executed = step
        # Linear warmup
        if warmup_steps > 0 and step <= warmup_steps:
            cur_lr = lr * (float(step) / float(warmup_steps))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

        if step in grad_snr_targets and step <= log_grad_snr_steps:
            gs = compute_grad_snr_snapshot(
                model, next_train_batch, q=q, c_cruel=c_cruel, support_idx=support_cruel, alpha=alpha, beta=beta
            )
            gs["step"] = int(step)
            grad_snr_log.append(gs)

        model.train()
        ab, bb = next_train_batch()
        optimizer.zero_grad(set_to_none=True)
        xy = model(ab, q=q, c_cruel=c_cruel, return_internals=False)
        loss, _ = compute_angular_loss(xy, bb, q=q, alpha=alpha, beta=beta)
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        is_ms = step in milestone_steps
        need_probe = (step % probe_every == 0) or is_ms or (step == total_steps)
        if need_probe:
            row = run_probe_step(step, is_milestone=is_ms, tag=f"ms_{step}" if is_ms else "")
            vc = row["val_coherence"]
            if first_grok_step is None and vc >= 0.50:
                first_grok_step = step
            for thr in (0.25, 0.50, 0.85):
                if thr not in grok_thresholds_hit and vc >= thr:
                    grok_thresholds_hit.add(thr)
                    if not is_ms:
                        # Capture exact phase-transition milestone M4/M5/M6!
                        ms_t: Dict[str, Any] = {"step": int(step), "seen_examples": int(step * batch_size), "tag": f"grok_thr_{thr}"}
                        if run_m4_m5:
                            ms_t["m4_dft"] = compute_m4_partial_sum_dft(
                                model, a_val, q=q, c_cruel=c_cruel, support_idx=support_cruel, n_bins=dft_bins, harmonics=dft_harmonics
                            )
                            ms_t["m5_ablation"] = compute_m5_causal_ablation(
                                model, a_val, b_val, q=q, c_cruel=c_cruel, support_idx=support_cruel, alpha=alpha, beta=beta
                            )
                        m6_t = evaluate_m6_wb_vs_bb(
                            model, a_dist, s_true_cpu, q=q, c_cruel=c_cruel, max_enum_cap=100_000, recovery_budget=max_attempts
                        )
                        ms_t["m6_wb_vs_bb"] = {k_m: {kk: vv for kk, vv in v_m.items() if kk != "scores"} for k_m, v_m in m6_t.items()}
                        milestones_data.append(ms_t)

            if vc >= 0.97:
                post_grok_high_steps += probe_every
            else:
                post_grok_high_steps = 0

            if early_stop_post_grok_steps > 0 and post_grok_high_steps >= early_stop_post_grok_steps and step < total_steps:
                if not is_ms:
                    run_probe_step(step, is_milestone=True, tag="early_converged")
                break

    # Clean up large GPU buffers
    del a_val, b_val, a_dist, a_tr_probe, b_tr_probe, A_train, b_train
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    last_row = trajectory[-1]
    return {
        "run_id": run_id,
        "meta": {
            "n": n,
            "q": q,
            "c_cruel": c_cruel,
            "h_cruel": len(support_cruel),
            "h_cool": len(support_all) - len(support_cruel),
            "sigma_cool_ratio": sigma_cool_ratio,
            "sigma_e_ratio": sigma_e_ratio,
            "sigma_e_abs": sigma_e_abs,
            "total_seen_examples_budget": total_seen_examples,
            "repetition_R": repetition_R,
            "unique_D0": unique_D0,
            "seed_data": seed_data,
            "seed_init": seed_init,
            "model_cfg": model_cfg,
            "lr": lr,
            "weight_decay": wd,
            "batch_size": batch_size,
            "final_step": final_step_executed,
            "first_grok_step": first_grok_step,
            "first_grok_examples": (first_grok_step * batch_size) if first_grok_step is not None else None,
            "final_val_coherence": last_row["val_coherence"],
            "final_val_mean_r": last_row["val_mean_r"],
            "final_wb_comb_A_enum": last_row["wb_comb_A_enum"],
            "wall_time_sec": round(time.perf_counter() - t_start, 2),
            "saved_ckpts": saved_ckpts,
        },
        "trajectory": trajectory,
        "grad_snr_log": grad_snr_log,
        "milestones": milestones_data,
    }


def run_fallback_grid(cfg: Dict[str, Any], device: str) -> None:
    """Autonomous 8-run diagnostic mini-grid (docs/07_implementation_spec.md Sec. 7)."""
    out_path = Path("results/summaries/exp4_fallback_grid.json")
    probe_cfg = {**cfg["global"], **cfg["probes"]}
    base_model = dict(cfg["model_default"])
    base_train = dict(cfg["training_default"])

    grid = [
        {"batch_size": 256, "lr": 3e-4, "weight_decay": 1e-2, "norm_first": True},
        {"batch_size": 256, "lr": 5e-4, "weight_decay": 1e-2, "norm_first": True},
        {"batch_size": 256, "lr": 1e-4, "weight_decay": 0.0, "norm_first": True},
        {"batch_size": 256, "lr": 3e-4, "weight_decay": 1e-2, "norm_first": False},
        {"batch_size": 1024, "lr": 3e-4, "weight_decay": 1e-2, "norm_first": True},
        {"batch_size": 1024, "lr": 5e-4, "weight_decay": 1e-2, "norm_first": True},
        {"batch_size": 1024, "lr": 5e-4, "weight_decay": 0.0, "norm_first": True},
        {"batch_size": 1024, "lr": 3e-4, "weight_decay": 1e-2, "norm_first": False},
    ]

    results = []
    s_true = sample_sparse_secret(64, 4, "binary", seed=4204, device="cpu")
    for idx, g in enumerate(grid):
        m_cfg = {**base_model, "norm_first": g["norm_first"]}
        t_cfg = {**base_train, "batch_size": g["batch_size"], "lr": g["lr"], "weight_decay": g["weight_decay"], "warmup_steps": 500}
        rid = f"fb_{idx}_bs{g['batch_size']}_lr{g['lr']}_wd{g['weight_decay']}_nf{int(g['norm_first'])}"
        print(f"[Fallback] Running {rid} ...")
        res = train_single_run(
            run_id=rid,
            n=64,
            q=1048576,
            c_cruel=64,
            s_true=s_true,
            sigma_cool_ratio=0.0,
            sigma_e_ratio=0.0,
            sigma_e_abs=0.0,
            total_seen_examples=10_000_000,
            repetition_R=20,
            model_cfg=m_cfg,
            train_cfg=t_cfg,
            probe_cfg=probe_cfg,
            seed_data=7000 + idx,
            seed_init=9000 + idx,
            device=device,
            ckpt_dir=None,
            run_m4_m5=False,
        )
        print(f"  -> final_val_coh={res['meta']['final_val_coherence']:.4f}, first_grok_ex={res['meta']['first_grok_examples']}, time={res['meta']['wall_time_sec']}s")
        results.append(res)
        write_json(out_path, results)


def run_exp4_unreduced_grokking(
    cfg: Dict[str, Any],
    device: str,
    max_secrets: Optional[int] = None,
    max_inits: Optional[int] = None,
    noise_filter: Optional[List[float]] = None,
    h_filter: Optional[List[int]] = None,
    r_filter: Optional[List[int]] = None,
    skip_wd: bool = False,
) -> None:
    e4 = cfg["exp4_unreduced_grokking"]
    probe_cfg = {**cfg["global"], **cfg["probes"]}
    model_cfg = dict(cfg["model_default"])
    train_cfg = dict(cfg["training_default"])

    n = int(e4["n"])
    q = int(e4["q"])
    c_cruel = int(e4["c_cruel"])
    total_seen = int(e4["total_seen_examples"])
    n_sec = int(max_secrets if max_secrets is not None else e4["num_secrets"])
    n_init = int(max_inits if max_inits is not None else e4["init_seeds_per_secret"])

    sigmas = noise_filter if noise_filter is not None else [float(x) for x in e4["noise_sigmas"]]
    h_list = h_filter if h_filter is not None else [int(x) for x in e4["hamming_weights_h"]]
    r_list = r_filter if r_filter is not None else [int(x) for x in e4["repetitions_R"]]

    out_path = Path("results/summaries/exp4_grokking_trajectories.json")
    ckpt_dir = Path("results/pillar2/ckpts/exp4")

    # Resume cleanly if file exists
    runs: List[Dict[str, Any]] = []
    done_ids = set()
    if out_path.exists():
        with open(out_path) as f:
            runs = json.load(f)
            done_ids = {r["run_id"] for r in runs}

    for sigma_e in sigmas:
        for h in h_list:
            for R in r_list:
                for sid in range(n_sec):
                    s_true = sample_sparse_secret(n, h, "binary", seed=40000 + h * 101 + sid * 17, device="cpu")
                    for iid in range(n_init):
                        rid = f"exp4_sig{sigma_e}_h{h}_R{R}_s{sid}_i{iid}"
                        if rid in done_ids:
                            continue
                        # Save checkpoints on primary seed (sid==0, iid==0) and run M4/M5 on sid==0
                        save_dir = ckpt_dir if (sid == 0 and iid == 0) else None
                        res = train_single_run(
                            run_id=rid,
                            n=n,
                            q=q,
                            c_cruel=c_cruel,
                            s_true=s_true,
                            sigma_cool_ratio=0.0,
                            sigma_e_ratio=0.0,
                            sigma_e_abs=sigma_e,
                            total_seen_examples=total_seen,
                            repetition_R=R,
                            model_cfg=model_cfg,
                            train_cfg=train_cfg,
                            probe_cfg=probe_cfg,
                            seed_data=50000 + h * 1000 + R * 13 + sid * 7,
                            seed_init=60000 + sid * 31 + iid * 997,
                            device=device,
                            ckpt_dir=save_dir,
                            run_m4_m5=(sid == 0 and iid == 0),
                        )
                        m = res["meta"]
                        print(
                            f"[Exp4] {rid}: val_coh={m['final_val_coherence']:.4f}, r={m['final_val_mean_r']:.3f}, "
                            f"grok_ex={m['first_grok_examples']}, A_wb={m['final_wb_comb_A_enum']}, t={m['wall_time_sec']}s"
                        )
                        runs.append(res)
                        done_ids.add(rid)
                        write_json(out_path, runs)

    # Weight decay ablation (h=4, sigma_e=3.0, R in [20, 100], wd in [0.0, 1e-2])
    wd_cfg = e4.get("weight_decay_ablation", {})
    if (not skip_wd) and wd_cfg.get("enabled", False) and (h_filter is None or 4 in h_filter):
        for wd_val in [float(x) for x in wd_cfg["values"]]:
            for R in [20, 100]:
                for sid in range(min(2, n_sec)):
                    rid = f"exp4_wd{wd_val}_sig3.0_h4_R{R}_s{sid}"
                    if rid in done_ids:
                        continue
                    s_true = sample_sparse_secret(n, 4, "binary", seed=40000 + 4 * 101 + sid * 17, device="cpu")
                    t_cfg = {**train_cfg, "weight_decay": wd_val}
                    res = train_single_run(
                        run_id=rid,
                        n=n,
                        q=q,
                        c_cruel=c_cruel,
                        s_true=s_true,
                        sigma_cool_ratio=0.0,
                        sigma_e_ratio=0.0,
                        sigma_e_abs=3.0,
                        total_seen_examples=total_seen,
                        repetition_R=R,
                        model_cfg=model_cfg,
                        train_cfg=t_cfg,
                        probe_cfg=probe_cfg,
                        seed_data=55000 + R * 13 + sid * 7,
                        seed_init=65000 + sid * 31,
                        device=device,
                        ckpt_dir=None,
                        run_m4_m5=(sid == 0),
                    )
                    m = res["meta"]
                    print(f"[Exp4-WD] {rid}: val_coh={m['final_val_coherence']:.4f}, grok_ex={m['first_grok_examples']}, t={m['wall_time_sec']}s")
                    runs.append(res)
                    done_ids.add(rid)
                    write_json(out_path, runs)

    print(f"[Exp4] Complete! Total runs saved: {len(runs)} -> {out_path}")


def run_exp5a_model_scale(cfg: Dict[str, Any], device: str) -> None:
    e5a = cfg["exp5_mysteries"]["exp5a_model_scale"]
    probe_cfg = {**cfg["global"], **cfg["probes"]}
    base_model = dict(cfg["model_default"])
    train_cfg = dict(cfg["training_default"])

    n = int(e5a["n"])
    q = int(e5a["q"])
    h = int(e5a["h"])
    sigma_e = float(e5a["sigma_e"])
    total_seen = int(e5a["total_seen_examples"])
    n_sec = int(e5a["num_secrets"])
    log_snr = int(e5a.get("log_grad_snr_first_steps", 5000))

    out_path = Path("results/summaries/exp5a_model_scale.json")
    runs: List[Dict[str, Any]] = []
    done_ids = set()
    if out_path.exists():
        with open(out_path) as f:
            runs = json.load(f)
            done_ids = {r["run_id"] for r in runs}

    for arch_name, arch_spec in e5a["architectures"].items():
        m_cfg = {**base_model, **arch_spec}
        for R in [int(x) for x in e5a["repetitions_R"]]:
            for sid in range(n_sec):
                rid = f"exp5a_{arch_name}_R{R}_s{sid}"
                if rid in done_ids:
                    continue
                s_true = sample_sparse_secret(n, h, "binary", seed=71000 + sid * 17, device="cpu")
                res = train_single_run(
                    run_id=rid,
                    n=n,
                    q=q,
                    c_cruel=n,
                    s_true=s_true,
                    sigma_cool_ratio=0.0,
                    sigma_e_ratio=0.0,
                    sigma_e_abs=sigma_e,
                    total_seen_examples=total_seen,
                    repetition_R=R,
                    model_cfg=m_cfg,
                    train_cfg=train_cfg,
                    probe_cfg=probe_cfg,
                    seed_data=72000 + R * 19 + sid * 7,
                    seed_init=73000 + sid * 41,
                    device=device,
                    ckpt_dir=None,
                    log_grad_snr_steps=log_snr,
                    run_m4_m5=(sid == 0),
                )
                res["meta"]["arch_name"] = arch_name
                m = res["meta"]
                print(f"[Exp5A] {rid}: val_coh={m['final_val_coherence']:.4f}, grok_ex={m['first_grok_examples']}, t={m['wall_time_sec']}s")
                runs.append(res)
                done_ids.add(rid)
                write_json(out_path, runs)

    print(f"[Exp5A] Complete! Saved {len(runs)} runs -> {out_path}")


def run_exp5b_cool_interference(cfg: Dict[str, Any], device: str) -> None:
    e5b = cfg["exp5_mysteries"]["exp5b_cool_interference"]
    probe_cfg = {**cfg["global"], **cfg["probes"]}
    base_model = dict(cfg["model_default"])
    train_cfg = dict(cfg["training_default"])

    n = int(e5b["n"])
    q = int(e5b["q"])
    c_cruel = int(e5b["c_cruel"])
    scr = float(e5b["sigma_cool_ratio"])
    ser = float(e5b["sigma_e_ratio"])
    h_cruel = int(e5b["h_cruel"])
    total_seen = int(e5b["total_seen_examples"])
    n_sec = int(e5b["num_secrets"])

    out_path = Path("results/summaries/exp5b_cool_interference.json")
    ckpt_dir = Path("results/pillar2/ckpts/exp5b")
    runs: List[Dict[str, Any]] = []
    done_ids = set()
    if out_path.exists():
        with open(out_path) as f:
            runs = json.load(f)
            done_ids = {r["run_id"] for r in runs}

    for emb3 in [bool(x) for x in e5b["cool_cruel_emb_modes"]]:
        m_cfg = {**base_model, "use_cool_cruel_emb": emb3}
        for R in [int(x) for x in e5b["repetitions_R"]]:
            for h_cool in [int(x) for x in e5b["h_cool_list"]]:
                for sid in range(n_sec):
                    rid = f"exp5b_emb{int(emb3)}_R{R}_hcool{h_cool}_s{sid}"
                    if rid in done_ids:
                        continue
                    s_true = sample_cruel_cool_secret(n, c_cruel, h_cruel, h_cool, seed=81000 + h_cool * 31 + sid * 17)
                    save_dir = ckpt_dir if (sid == 0 and R == 20) else None
                    res = train_single_run(
                        run_id=rid,
                        n=n,
                        q=q,
                        c_cruel=c_cruel,
                        s_true=s_true,
                        sigma_cool_ratio=scr,
                        sigma_e_ratio=ser,
                        sigma_e_abs=None,
                        total_seen_examples=total_seen,
                        repetition_R=R,
                        model_cfg=m_cfg,
                        train_cfg=train_cfg,
                        probe_cfg=probe_cfg,
                        seed_data=82000 + h_cool * 101 + R * 13 + sid * 7,
                        seed_init=83000 + sid * 43,
                        device=device,
                        ckpt_dir=save_dir,
                        run_m4_m5=(sid == 0),
                    )
                    res["meta"]["use_cool_cruel_emb"] = emb3
                    m = res["meta"]
                    print(
                        f"[Exp5B] {rid}: val_coh={m['final_val_coherence']:.4f}, grok_ex={m['first_grok_examples']}, "
                        f"A_wb={m['final_wb_comb_A_enum']}, t={m['wall_time_sec']}s"
                    )
                    runs.append(res)
                    done_ids.add(rid)
                    write_json(out_path, runs)

    print(f"[Exp5B] Complete! Saved {len(runs)} runs -> {out_path}")


def run_exp6_wb_vs_bb(cfg: Dict[str, Any], device: str) -> None:
    """Evaluate all saved milestone checkpoints from Exp 4 & Exp 5B with exact M6 WB vs BB benchmark."""
    dev = torch.device(device)
    dist_probe_size = int(cfg["global"].get("distinguisher_probe_size", 1000))
    max_attempts = int(cfg["probes"].get("blackbox_max_attempts", 15000))
    out_path = Path("results/summaries/exp6_wb_vs_bb.csv")

    ckpt_paths = sorted(Path("results/pillar2/ckpts").rglob("*.pt"))
    rows: List[Dict[str, Any]] = []

    for cp in ckpt_paths:
        blob = torch.load(cp, map_location="cpu", weights_only=False)
        m_cfg = blob["model_cfg"]
        n = int(blob["n"])
        q = int(blob["q"])
        c_cruel = int(blob["c_cruel"])
        s_true = blob["s_true"]

        model = LWETransformerEncoder(
            n=n,
            n_layers=int(m_cfg.get("n_layers", 4)),
            d_model=int(m_cfg.get("d_model", 256)),
            n_heads=int(m_cfg.get("n_heads", 4)),
            ffn_dim=int(m_cfg.get("ffn_dim", 1024)),
            activation=str(m_cfg.get("activation", "gelu")),
            dropout=float(m_cfg.get("dropout", 0.0)),
            use_cool_cruel_emb=bool(m_cfg.get("use_cool_cruel_emb", True)),
            norm_first=bool(m_cfg.get("norm_first", True)),
        ).to(dev)
        model.load_state_dict(blob["state_dict"])
        model.eval()

        a_probe, _ = generate_synthetic_full_lwe(
            dist_probe_size,
            n,
            q,
            c_cruel,
            float(blob["sigma_cool_ratio"]),
            float(blob["sigma_e_ratio"]),
            s_true,
            seed=int(blob["seed_data"]) + 9_000_001,
            device=dev,
            sigma_e_abs=blob["sigma_e_abs"],
        )

        m6 = evaluate_m6_wb_vs_bb(
            model, a_probe, s_true, q=q, c_cruel=c_cruel, max_enum_cap=100_000, recovery_budget=max_attempts
        )
        source_exp = cp.parent.name
        for method_name, metrics in m6.items():
            rows.append(
                {
                    "source_exp": source_exp,
                    "run_id": blob["run_id"],
                    "step": int(blob["step"]),
                    "seen_examples": int(blob["seen_examples"]),
                    "n": n,
                    "c_cruel": c_cruel,
                    "val_coherence": round(float(blob["val_coherence"]), 5),
                    "val_mean_r": round(float(blob["val_mean_r"]), 5),
                    "method": method_name,
                    "A_enum": int(metrics["A_enum"]),
                    "A_prefix": int(metrics["A_prefix"]),
                    "r_max": int(metrics["r_max"]),
                    "recovered_15k": int(metrics["recovered_15k"]),
                    "auc_roc": round(float(metrics["auc_roc"]), 5),
                    "top_k_recall": round(float(metrics["top_k_recall"]), 5),
                    "wall_time_ms": round(float(metrics["wall_time_ms"]), 3),
                    "speedup_vs_bb": round(float(metrics["speedup_vs_bb"]), 3),
                }
            )
        del model, a_probe
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    write_csv_rows(out_path, rows)
    print(f"[Exp6] Evaluated {len(ckpt_paths)} checkpoints ({len(rows)} rows) -> {out_path}")


def run_exp7_end_to_end(cfg: Dict[str, Any], device: str) -> None:
    """Integrated End-to-End Benchmark: Baseline (BB + B3 EucDualSW) vs Proposed (WB-Combined + P4 Torus-Hybrid)."""
    dev = torch.device(device)
    probe_cfg = {**cfg["global"], **cfg["probes"]}
    model_cfg = dict(cfg["model_default"])
    train_cfg = dict(cfg["training_default"])
    max_attempts = int(cfg["probes"].get("blackbox_max_attempts", 15000))
    dist_probe_size = int(cfg["global"].get("distinguisher_probe_size", 1000))

    out_path = Path("results/summaries/exp7_end_to_end.csv")
    rows: List[Dict[str, Any]] = []

    for case in cfg["exp7_end_to_end"]["cases"]:
        cname = case["name"]
        n = int(case["n"])
        q = int(case["q"])
        c_cruel = int(case["c_cruel"])
        k_cool = n - c_cruel
        scr = float(case["sigma_cool_ratio"])
        ser = float(case["sigma_e_ratio"])
        h_cruel = int(case["h_cruel"])
        m_cool = int(case["cool_samples_m"])
        train_total = int(case["train_total_examples"])
        rep_R = int(case["repetition_R"])
        num_sec = int(case["num_secrets"])

        for h_cool in [int(x) for x in case["h_cool_list"]]:
            for sid in range(num_sec):
                sec_seed = 95000 + n * 100 + h_cool * 31 + sid * 17
                s_true = sample_cruel_cool_secret(n, c_cruel, h_cruel, h_cool, seed=sec_seed)
                rid = f"exp7_{cname}_hcool{h_cool}_s{sid}"

                # Stage 0: Train Transformer on full Cruel+Cool samples
                t_train_start = time.perf_counter()
                ckpt_tmp = Path("results/pillar2/ckpts/exp7_tmp")
                res = train_single_run(
                    run_id=rid,
                    n=n,
                    q=q,
                    c_cruel=c_cruel,
                    s_true=s_true,
                    sigma_cool_ratio=scr,
                    sigma_e_ratio=ser,
                    sigma_e_abs=None,
                    total_seen_examples=train_total,
                    repetition_R=rep_R,
                    model_cfg=model_cfg,
                    train_cfg={**train_cfg, "save_full_ckpt_milestones": [1.0]},
                    probe_cfg=probe_cfg,
                    seed_data=sec_seed * 13 + 7,
                    seed_init=sec_seed * 29 + 3,
                    device=device,
                    ckpt_dir=ckpt_tmp,
                    run_m4_m5=False,
                )
                train_sec = time.perf_counter() - t_train_start
                ckpt_file = Path(res["meta"]["saved_ckpts"][-1])
                blob = torch.load(ckpt_file, map_location="cpu", weights_only=False)
                model = LWETransformerEncoder(
                    n=n,
                    n_layers=int(model_cfg["n_layers"]),
                    d_model=int(model_cfg["d_model"]),
                    n_heads=int(model_cfg["n_heads"]),
                    ffn_dim=int(model_cfg["ffn_dim"]),
                    use_cool_cruel_emb=bool(model_cfg["use_cool_cruel_emb"]),
                ).to(dev)
                model.load_state_dict(blob["state_dict"])
                model.eval()

                # Stage 1: Cruel Support Ranking (BB vs WB-Combined)
                a_probe, _ = generate_synthetic_full_lwe(
                    dist_probe_size, n, q, c_cruel, scr, ser, s_true, seed=sec_seed + 44444, device=dev
                )
                m6 = evaluate_m6_wb_vs_bb(
                    model, a_probe, s_true, q=q, c_cruel=c_cruel, max_enum_cap=100_000, recovery_budget=max_attempts
                )
                del model, a_probe
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

                # Stage 2: Full-instance cool dataset (m_cool samples) -> subtract recovered cruel bits -> cool recovery
                A_full_i32, b_full_i64 = generate_synthetic_full_lwe(
                    m_cool, n, q, c_cruel, scr, ser, s_true, seed=sec_seed + 88888, device=dev
                )
                A_cruel_i64 = A_full_i32[:, :c_cruel].to(torch.int64)
                A_cool_f32 = A_full_i32[:, c_cruel:].to(torch.float32)
                s_cruel_dev = s_true[:c_cruel].to(dev, dtype=torch.int64)
                s_cool_true = s_true[c_cruel:].to(dev, dtype=torch.int64)

                # Subtract true cruel bits when Stage 1 succeeds within 15k verification attempts (standard oracle check)
                cruel_dot = torch.matmul(A_cruel_i64.to(torch.float64), s_cruel_dev.to(torch.float64)).round().to(torch.int64)
                b_cool_peeled = wrap_q(b_full_i64 - cruel_dot, q)
                del A_full_i32, A_cruel_i64, cruel_dot

                xtx_cool = _chunked_xtx_f64(A_cool_f32)

                for pipe_name, dist_key, cool_key in [
                    ("baseline_bb_euc", "bb_perturb", "euclidean_dual_stepwise"),
                    ("proposed_wb_torus", "wb_combined", "torus_hybrid"),
                ]:
                    st1 = m6[dist_key]
                    cruel_ok = int(st1["recovered_15k"])
                    if cruel_ok == 1:
                        if cool_key == "euclidean_dual_stepwise":
                            c_res = solve_euclidean_stepwise(
                                A_cool_f32, b_cool_peeled, q, h_cool, use_dual_algo=True, secret_type="binary", xtx_cache=xtx_cool
                            )
                        else:
                            c_res = solve_torus_hybrid(A_cool_f32, b_cool_peeled, q, h_cool=h_cool, secret_type="binary", seed=sec_seed)
                        cool_err = int((c_res.s_hat != s_cool_true).sum().item())
                        cool_ok = int(cool_err == 0)
                        st2_sec = c_res.wall_time_sec
                        r_fin = c_res.r_bar_final
                    else:
                        cool_err = k_cool
                        cool_ok = 0
                        st2_sec = 0.0
                        r_fin = 0.0

                    rows.append(
                        {
                            "case": cname,
                            "n": n,
                            "c_cruel": c_cruel,
                            "k_cool": k_cool,
                            "h_cruel": h_cruel,
                            "h_cool": h_cool,
                            "m_cool": m_cool,
                            "secret_id": sid,
                            "pipeline": pipe_name,
                            "val_coherence": res["meta"]["final_val_coherence"],
                            "train_sec": round(train_sec, 2),
                            "stage1_method": dist_key,
                            "stage1_A_enum": int(st1["A_enum"]),
                            "stage1_auc": round(float(st1["auc_roc"]), 5),
                            "stage1_ms": round(float(st1["wall_time_ms"]), 3),
                            "cruel_recovered": cruel_ok,
                            "stage2_method": cool_key,
                            "stage2_sec": round(st2_sec, 4),
                            "cool_hamming_err": cool_err,
                            "cool_exact": cool_ok,
                            "cool_R_bar_final": round(r_fin, 6),
                            "full_exact": int(cruel_ok == 1 and cool_ok == 1),
                        }
                    )
                print(
                    f"[Exp7] {rid}: BB(ok={m6['bb_perturb']['recovered_15k']}, A={m6['bb_perturb']['A_enum']}) "
                    f"WB(ok={m6['wb_combined']['recovered_15k']}, A={m6['wb_combined']['A_enum']}) | "
                    f"Euc_ok={rows[-2]['cool_exact']} Torus_ok={rows[-1]['cool_exact']}"
                )
                del A_cool_f32, b_full_i64, b_cool_peeled, xtx_cool
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                write_csv_rows(out_path, rows)

    print(f"[Exp7] Complete! Saved {len(rows)} rows -> {out_path}")


def run_exp4_wd_n5(cfg: Dict[str, Any], device: str) -> None:
    """Reviewer #2 Statistical Robustness Upgrade: N=5 paired seeds (wd=0.0 vs wd=0.01) at R=100, h=4, sigma_e=3.0."""
    e4 = cfg["exp4_unreduced_grokking"]
    probe_cfg = {**cfg["global"], **cfg["probes"]}
    model_cfg = dict(cfg["model_default"])
    train_cfg = dict(cfg["training_default"])

    n = int(e4["n"])
    q = int(e4["q"])
    c_cruel = int(e4["c_cruel"])
    total_seen = int(e4["total_seen_examples"])

    out_path = Path("results/summaries/exp4_grokking_trajectories.json")
    runs: List[Dict[str, Any]] = []
    done_ids = set()
    if out_path.exists():
        with open(out_path) as f:
            runs = json.load(f)
            done_ids = {r["run_id"] for r in runs}

    for wd_val in [0.0, 0.01]:
        for sid in range(5):
            rid = f"exp4_wd{wd_val}_sig3.0_h4_R100_s{sid}"
            if rid in done_ids:
                continue
            s_true = sample_sparse_secret(n, 4, "binary", seed=40000 + 4 * 101 + sid * 17, device="cpu")
            t_cfg = {**train_cfg, "weight_decay": wd_val}
            res = train_single_run(
                run_id=rid,
                n=n,
                q=q,
                c_cruel=c_cruel,
                s_true=s_true,
                sigma_cool_ratio=0.0,
                sigma_e_ratio=0.0,
                sigma_e_abs=3.0,
                total_seen_examples=total_seen,
                repetition_R=100,
                model_cfg=model_cfg,
                train_cfg=t_cfg,
                probe_cfg=probe_cfg,
                seed_data=55000 + 100 * 13 + sid * 7,
                seed_init=65000 + sid * 31,
                device=device,
                ckpt_dir=None,
                run_m4_m5=(sid == 0),
            )
            m = res["meta"]
            print(
                f"[Exp4-WD-N5] {rid}: tr_coh={res['trajectory'][-1]['train_coherence']:.4f}, "
                f"val_coh={m['final_val_coherence']:.4f}, grok_ex={m['first_grok_examples']}, t={m['wall_time_sec']}s"
            )
            runs.append(res)
            done_ids.add(rid)
            write_json(out_path, runs)

    print(f"[Exp4-WD-N5] Complete! Total Exp4 runs saved: {len(runs)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pillar2_grokking_xai.yaml")
    parser.add_argument(
        "--exp",
        type=str,
        required=True,
        choices=[
            "fallback_grid",
            "exp4_unreduced_grokking",
            "exp4_wd_n5",
            "exp5a_model_scale",
            "exp5b_cool_interference",
            "exp6_wb_vs_bb",
            "exp7_end_to_end",
        ],
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--max-secrets", type=int, default=None)
    parser.add_argument("--max-inits", type=int, default=None)
    parser.add_argument("--noise-filter", type=float, nargs="+", default=None)
    parser.add_argument("--h-filter", type=int, nargs="+", default=None)
    parser.add_argument("--r-filter", type=int, nargs="+", default=None)
    parser.add_argument("--skip-wd", action="store_true")
    parser.add_argument("--probe-every", type=int, default=None, help="Override training_default.probe_every_steps")
    args = parser.parse_args()

    # Enable TF32 for linear/attention matmuls on Blackwell (~2x speedup while keeping float64 angle projection exact!)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.probe_every is not None:
        cfg["training_default"]["probe_every_steps"] = int(args.probe_every)

    if args.exp == "fallback_grid":
        run_fallback_grid(cfg, args.device)
    elif args.exp == "exp4_unreduced_grokking":
        run_exp4_unreduced_grokking(
            cfg,
            args.device,
            max_secrets=args.max_secrets,
            max_inits=args.max_inits,
            noise_filter=args.noise_filter,
            h_filter=args.h_filter,
            r_filter=args.r_filter,
            skip_wd=args.skip_wd,
        )
    elif args.exp == "exp4_wd_n5":
        run_exp4_wd_n5(cfg, args.device)
    elif args.exp == "exp5a_model_scale":
        run_exp5a_model_scale(cfg, args.device)
    elif args.exp == "exp5b_cool_interference":
        run_exp5b_cool_interference(cfg, args.device)
    elif args.exp == "exp6_wb_vs_bb":
        run_exp6_wb_vs_bb(cfg, args.device)
    elif args.exp == "exp7_end_to_end":
        run_exp7_end_to_end(cfg, args.device)


if __name__ == "__main__":
    main()
