"""Exp 5B-Clean: Calibrated Cool-Bit Interference & Emb3 (Cool/Cruel Indicator) Phase Transition.

Uses h_cruel = 3 and moderate noise sigma_e_ratio = 0.20 (n = 128, c_cruel = 32, R = 20, 10M budget)
so that h_cool = 0 groks cleanly (~100% in 2-4M examples), allowing exact measurement of:
  1. Grokking onset delay & coherence collapse as cool-bit weight h_cool increases (0 -> 8 -> 16 -> 24 -> 32)
  2. Causal benefit of Emb3 (use_cool_cruel_emb = True vs. False, arXiv:2604.03903 Appendix C Table 15)
  3. Exact oracle coherence upper bound e^{-gamma_{cool+e}} vs. achieved model coherence.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml

from src.run_pillar2 import sample_cruel_cool_secret, train_single_run, write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pillar2_grokking_xai.yaml")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    probe_cfg = {**cfg["global"], **cfg["probes"]}
    base_model = dict(cfg["model_default"])
    train_cfg = {**cfg["training_default"], "probe_every_steps": 500}

    n = 128
    q = 1048576
    c_cruel = 32
    scr = 0.23
    ser = 0.20
    h_cruel = 3
    h_cool_list = [0, 8, 16, 24, 32]
    total_seen = 10_000_000
    rep_R = 20
    n_sec = 2

    out_path = Path("results/summaries/exp5b_cool_interference_clean.json")
    runs: List[Dict[str, Any]] = []
    done_ids = set()
    if out_path.exists():
        with open(out_path) as f:
            runs = json.load(f)
            done_ids = {r["run_id"] for r in runs}

    for emb3 in [True, False]:
        m_cfg = {**base_model, "use_cool_cruel_emb": emb3}
        for h_cool in h_cool_list:
            # Theoretical oracle circular coherence upper bound when only cruel bits are known
            sig_sq = h_cool * (scr ** 2 / 12.0) + (ser ** 2 / 12.0)
            oracle_coh = math.exp(-2.0 * (math.pi ** 2) * sig_sq)
            for sid in range(n_sec):
                rid = f"exp5bc_emb{int(emb3)}_R{rep_R}_hcool{h_cool}_s{sid}"
                if rid in done_ids:
                    continue
                s_true = sample_cruel_cool_secret(n, c_cruel, h_cruel, h_cool, seed=91000 + h_cool * 31 + sid * 17)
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
                    repetition_R=rep_R,
                    model_cfg=m_cfg,
                    train_cfg=train_cfg,
                    probe_cfg=probe_cfg,
                    seed_data=92000 + h_cool * 101 + sid * 7,
                    seed_init=93000 + sid * 43,
                    device=args.device,
                    ckpt_dir=None,
                    early_stop_post_grok_steps=1500,
                    run_m4_m5=False,
                )
                res["meta"]["use_cool_cruel_emb"] = emb3
                res["meta"]["oracle_cruel_coherence"] = round(oracle_coh, 5)
                m = res["meta"]
                print(
                    f"[Exp5B-Clean] {rid}: val_coh={m['final_val_coherence']:.4f} (oracle={oracle_coh:.4f}), "
                    f"grok_ex={m['first_grok_examples']}, wbAUC={res['trajectory'][-1]['wb_comb_auc']:.4f}, "
                    f"A_wb={m['final_wb_comb_A_enum']}, t={m['wall_time_sec']}s"
                )
                runs.append(res)
                done_ids.add(rid)
                write_json(out_path, runs)

    print(f"[Exp5B-Clean] COMPLETE! Saved {len(runs)} runs -> {out_path}")


if __name__ == "__main__":
    main()
