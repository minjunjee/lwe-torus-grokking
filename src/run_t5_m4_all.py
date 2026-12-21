"""T5: Layer-wise M4 Partial-Sum DFT Spectrum (k=1, 2) across ALL 17 grokked h=4 runs.

For runs whose final checkpoint exists on disk, loads and runs M4 directly.
For runs whose final checkpoint was not previously saved, reuses the exact m4_dft milestone
if present in exp4_grokking_trajectories.json; otherwise retrains with the exact same
hyperparameters & seeds (saving final checkpoint locally without committing) and runs M4.

Outputs:
    results/summaries/exp4_m4_layerwise_all.csv
    docs/10_m4_layerwise_16runs.md
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List

import torch
import yaml

from src.grokking_probes import compute_m4_partial_sum_dft
from src.lwe_data import generate_synthetic_full_lwe, sample_sparse_secret
from src.run_pillar2 import train_single_run
from src.transformer_lwe import LWETransformerEncoder


def _extract_rows_from_m4(run_id: str, step: int, m4_obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    by_ls = m4_obj["by_layer_size"]
    for layer_name, sz_dict in by_ls.items():
        for sz_name, k_dict in sz_dict.items():
            sz_int = int(sz_name.replace("size_", ""))
            for k in (1, 2):
                k_key = f"k{k}"
                if k_key in k_dict:
                    rows.append(
                        {
                            "run_id": run_id,
                            "step": int(step),
                            "layer": layer_name,
                            "subset_size": sz_int,
                            "k": k,
                            "energy": round(float(k_dict[k_key]), 6),
                        }
                    )
    return rows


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
    val_size = int(probe_cfg.get("val_size", 4096))
    dft_bins = int(probe_cfg.get("dft_angle_bins", 64))
    out_csv = Path("results/summaries/exp4_m4_layerwise_all.csv")
    out_md = Path("docs/10_m4_layerwise_16runs.md")
    ckpt_tmp_dir = Path("results/pillar2/ckpts/t5_retrain")

    with open("results/summaries/exp4_grokking_trajectories.json") as f:
        runs = json.load(f)

    h4_grok = [r for r in runs if r["meta"]["h_cruel"] == 4 and r["meta"]["first_grok_step"] is not None]
    print(f"[T5] Target grokked h=4 runs: {len(h4_grok)}")

    all_rows: List[Dict[str, Any]] = []
    status_notes: List[str] = []

    for r in h4_grok:
        rid = r["run_id"]
        m = r["meta"]
        # 1. Check if already has m4_dft milestone in JSON (take latest converged milestone)
        ms_m4 = [ms for ms in r.get("milestones", []) if "m4_dft" in ms]
        if ms_m4:
            last_ms = ms_m4[-1]
            all_rows.extend(_extract_rows_from_m4(rid, last_ms["step"], last_ms["m4_dft"]))
            status_notes.append(f"- `{rid}`: reused existing JSON `m4_dft` milestone at step `{last_ms['step']}` (val_coh=`{m['final_val_coherence']:.4f}`)")
            print(f"[T5] {rid}: reused JSON m4_dft @ step {last_ms['step']}")
            continue

        # 2. Check if a final checkpoint already exists on disk
        ck_paths = [Path(p) for p in m.get("saved_ckpts", []) if Path(p).exists()]
        if not ck_paths:
            # 3. Retrain exact same run & save final checkpoint
            print(f"[T5] {rid}: retraining with exact seeds (data={m['seed_data']}, init={m['seed_init']}, wd={m['weight_decay']}) ...")
            s_true = sample_sparse_secret(m["n"], 4, "binary", seed=40000 + 4 * 101 + int(rid.split("_s")[-1].split("_")[0]) * 17, device="cpu")
            t_cfg = {
                **cfg["training_default"],
                "weight_decay": float(m["weight_decay"]),
                "lr": float(m["lr"]),
                "batch_size": int(m["batch_size"]),
                "probe_every_steps": 1000,
                "save_full_ckpt_milestones": [1.0],
            }
            re_res = train_single_run(
                run_id=f"t5_{rid}",
                n=int(m["n"]),
                q=int(m["q"]),
                c_cruel=int(m["c_cruel"]),
                s_true=s_true,
                sigma_cool_ratio=float(m["sigma_cool_ratio"]),
                sigma_e_ratio=float(m["sigma_e_ratio"]),
                sigma_e_abs=m["sigma_e_abs"],
                total_seen_examples=int(m["total_seen_examples_budget"]),
                repetition_R=int(m["repetition_R"]),
                model_cfg=m["model_cfg"],
                train_cfg=t_cfg,
                probe_cfg=probe_cfg,
                seed_data=int(m["seed_data"]),
                seed_init=int(m["seed_init"]),
                device=args.device,
                ckpt_dir=ckpt_tmp_dir,
                early_stop_post_grok_steps=1500,
                run_m4_m5=False,
            )
            re_vc = re_res["meta"]["final_val_coherence"]
            if re_vc < 0.50:
                status_notes.append(f"- `{rid}`: retrained under TF32, did NOT grok (val_coh=`{re_vc:.4f}`, excluded from converged mean)")
                print(f"[T5] {rid}: retrain did NOT grok (val_coh={re_vc:.4f})")
                continue
            ck_paths = [Path(re_res["meta"]["saved_ckpts"][-1])]
            status_notes.append(f"- `{rid}`: retrained & grokked (val_coh=`{re_vc:.4f}` at step `{re_res['meta']['final_step']}`)")

        ck_path = ck_paths[-1]
        blob = torch.load(ck_path, map_location="cpu", weights_only=False)
        m_cfg = blob["model_cfg"]
        n, q, c_cruel = int(blob["n"]), int(blob["q"]), int(blob["c_cruel"])
        s_true = blob["s_true"]
        supp = torch.where(s_true[:c_cruel] != 0)[0].tolist()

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
        ).to(args.device)
        model.load_state_dict(blob["state_dict"])
        model.eval()

        a_val, _ = generate_synthetic_full_lwe(
            val_size, n, q, c_cruel,
            float(blob["sigma_cool_ratio"]), float(blob["sigma_e_ratio"]),
            s_true, seed=int(blob["seed_data"]) + 1_000_003,
            device=args.device, sigma_e_abs=blob["sigma_e_abs"],
        )
        m4 = compute_m4_partial_sum_dft(model, a_val, q=q, c_cruel=c_cruel, support_idx=supp, n_bins=dft_bins, harmonics=(1, 2, 3))
        all_rows.extend(_extract_rows_from_m4(rid, int(blob["step"]), m4))
        del model, a_val
        torch.cuda.empty_cache()

        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        print(f"[T5] {rid}: computed M4 DFT (total rows={len(all_rows)})")

    if all_rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

        # Build markdown summary tables (mean ± std across all converged runs)
        layers = ["layer_1", "layer_2", "layer_3", "layer_4", "output_xy"]
        sizes = [1, 2, 3, 4]
        n_ok = len(set(r["run_id"] for r in all_rows))

        md_lines = [
            f"# T5: Layer-wise M4 Partial-Sum DFT Spectrum (`N = {n_ok}` Grokked `h=4` Runs)",
            "",
            "## `k = 1` (Fundamental Harmonic Energy, Mean ± SD)",
            "",
            "| Layer | `|S'| = 1` | `|S'| = 2` | `|S'| = 3` | `|S'| = 4` |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for ly in layers:
            cells = []
            for sz in sizes:
                vals = [r["energy"] for r in all_rows if r["layer"] == ly and r["subset_size"] == sz and r["k"] == 1]
                cells.append(f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals) if len(vals)>1 else 0.0:.3f}")
            md_lines.append(f"| `{ly}` | " + " | ".join(cells) + " |")

        md_lines += [
            "",
            "## `k = 2` (Second Harmonic Energy, Mean ± SD)",
            "",
            "| Layer | `|S'| = 1` | `|S'| = 2` | `|S'| = 3` | `|S'| = 4` |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for ly in layers:
            cells = []
            for sz in sizes:
                vals = [r["energy"] for r in all_rows if r["layer"] == ly and r["subset_size"] == sz and r["k"] == 2]
                cells.append(f"{statistics.mean(vals):.3f} ± {statistics.stdev(vals) if len(vals)>1 else 0.0:.3f}")
            md_lines.append(f"| `{ly}` | " + " | ".join(cells) + " |")

        md_lines += ["", "## Run Status Log", ""] + status_notes
        out_md.write_text("\n".join(md_lines) + "\n")
        print(f"[T5] COMPLETE! N={n_ok} runs -> {out_csv} & {out_md}")


if __name__ == "__main__":
    main()
