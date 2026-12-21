"""T3: 2x2 Ablation of Weight Decay x Origin-Collapse Penalty alpha (10 paired seeds = 40 runs).

Conditions match Exp4-WD-N5 identically (n=64, h=4, sigma_e=3.0, R=100, D_0=200K, 20M seen examples),
sweeping:
    weight_decay in {0.0, 0.01}  x  loss_alpha in {0.0, 0.1}  (loss_beta = 0.1 fixed)
across 10 paired seeds (seed_pair_id 0..9; pairs 0..4 match Exp4-WD-N5 seeds identically).

Note: When loss_alpha = 0.0, the clueless equilibrium radius is r* = beta^(1/4) ~ 0.5623
      (vs. (beta/(1+alpha))^(1/4) ~ 0.5491 when alpha = 0.1).

Outputs:
    results/summaries/exp4_alpha_ablation.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml

from src.lwe_data import sample_sparse_secret
from src.run_pillar2 import train_single_run, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pillar2_grokking_xai.yaml")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--n-pairs", type=int, default=10)
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    e4 = cfg["exp4_unreduced_grokking"]
    probe_cfg = {**cfg["global"], **cfg["probes"]}
    model_cfg = dict(cfg["model_default"])
    base_train = dict(cfg["training_default"])

    n = int(e4["n"])
    q = int(e4["q"])
    c_cruel = int(e4["c_cruel"])
    total_seen = int(e4["total_seen_examples"])

    out_path = Path("results/summaries/exp4_alpha_ablation.json")
    runs: List[Dict[str, Any]] = []
    done_ids = set()
    if out_path.exists():
        with open(out_path) as f:
            runs = json.load(f)
            done_ids = {r["run_id"] for r in runs}

    grid = [
        (wd, alpha)
        for wd in [0.0, 0.01]
        for alpha in [0.0, 0.1]
    ]

    for sid in range(args.n_pairs):
        s_true = sample_sparse_secret(n, 4, "binary", seed=40000 + 4 * 101 + sid * 17, device="cpu")
        for wd_val, alpha_val in grid:
            rid = f"t3_wd{wd_val}_a{alpha_val}_s{sid}"
            if rid in done_ids:
                continue
            beta_val = 0.1
            r_star = (beta_val / (1.0 + alpha_val)) ** 0.25
            t_cfg = {
                **base_train,
                "weight_decay": wd_val,
                "loss_alpha": alpha_val,
                "loss_beta": beta_val,
                "probe_every_steps": 1000,
                "save_full_ckpt_milestones": [],
            }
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
                device=args.device,
                ckpt_dir=None,
                early_stop_post_grok_steps=2000,
                run_m4_m5=False,
            )
            res["weight_decay"] = wd_val
            res["loss_alpha"] = alpha_val
            res["loss_beta"] = beta_val
            res["seed_pair_id"] = sid
            res["meta"]["r_star_clueless"] = round(r_star, 5)
            end_tr = res["trajectory"][-1]["train_coherence"]
            end_va = res["meta"]["final_val_coherence"]
            print(
                f"[T3] {rid}: end_tr={end_tr:.4f}, end_val={end_va:.4f}, "
                f"r={res['meta']['final_val_mean_r']:.3f} (r*={r_star:.3f}), "
                f"grok_ex={res['meta']['first_grok_examples']}, t={res['meta']['wall_time_sec']}s"
            )
            runs.append(res)
            done_ids.add(rid)
            write_json(out_path, runs)

    print(f"[T3] COMPLETE! Saved {len(runs)} runs -> {out_path}")


if __name__ == "__main__":
    main()
