#!/usr/bin/env bash
# Master overnight runner for Pillar 1 (remaining) + Pillar 2 (full) + Figures on GPU 7 ONLY.
# Designed to run safely inside a detached tmux session (`lwe_research`) on cs103-gpu.
set -euo pipefail

cd /home/minjun_dev/lwe-torus-grokking
mkdir -p logs results/summaries results/figures

export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

LOG="logs/overnight_master.log"
PY=".venv/bin/python"

log() {
    echo "=== [$(date '+%Y-%m-%d %H:%M:%S %Z')] $* ===" | tee -a "$LOG"
}

log "START Master Overnight Pipeline (GPU 7 ONLY: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv -i 7 | tee -a "$LOG"

# ---------------------------------------------------------------------------
# PILLAR 1: Resume & Complete Exp2-ORA, Exp3A-RingLWE, Exp1-Main
# ---------------------------------------------------------------------------
log "Stage 1.1: Resuming exp2_ora_audit"
$PY -m src.run_pillar1 --config configs/pillar1_torus_sweep.yaml --exp exp2_ora_audit --device cuda:0 2>&1 | tee -a "$LOG"

log "Stage 1.2: Running exp3_ring_lwe"
$PY -m src.run_pillar1 --config configs/pillar1_torus_sweep.yaml --exp exp3_ring_lwe --device cuda:0 2>&1 | tee -a "$LOG"

log "Stage 1.3: Running exp1_main (Settings A, B, C + 10M Frontier)"
$PY -m src.run_pillar1 --config configs/pillar1_torus_sweep.yaml --exp exp1_main --device cuda:0 2>&1 | tee -a "$LOG"

log "Stage 1.4: Generating Pillar 1 Figures (Fig 1-3)"
$PY -m src.plot_figures --pillar 1 2>&1 | tee -a "$LOG"

# ---------------------------------------------------------------------------
# PILLAR 2: Mandatory 5/5 Sanity Tests -> Priority Core -> Full Suite
# ---------------------------------------------------------------------------
log "Stage 2.0: Running Mandatory 5/5 Sanity Tests on GPU 7"
.venv/bin/pytest -v -s tests/test_sanity.py 2>&1 | tee -a "$LOG"

log "Stage 2.1: Exp 4 Pilot Check (h=4, R=20, sigma_e=0.0) + Autonomous Fallback Guard"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp4_unreduced_grokking \
    --noise-filter 0.0 --h-filter 4 --r-filter 20 --max-secrets 1 --max-inits 1 --skip-wd --device cuda:0 2>&1 | tee -a "$LOG"

PILOT_COH=$($PY -c "
import json
with open('results/summaries/exp4_grokking_trajectories.json') as f:
    runs = json.load(f)
cands = [r for r in runs if r['run_id'] == 'exp4_sig0.0_h4_R20_s0_i0']
print(cands[-1]['meta']['final_val_coherence'] if cands else 0.0)
")
log "Exp 4 Pilot Check val_coherence = $PILOT_COH"

if $PY -c "import sys; sys.exit(0 if float('$PILOT_COH') < 0.50 else 1)"; then
    log "Pilot val_coherence < 0.50 -> Triggering Autonomous Fallback Mini-Grid (docs/07 Sec. 7)!"
    $PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp fallback_grid --device cuda:0 2>&1 | tee -a "$LOG"
fi

log "Stage 2.2: Exp 4 Core Priority Pass (sigma_e=3.0 & 0.0, all h in [3,4,5], all R in [1..100], 3 secrets x 1 init + WD ablation)"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp4_unreduced_grokking \
    --noise-filter 3.0 --max-secrets 3 --max-inits 1 --device cuda:0 2>&1 | tee -a "$LOG"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp4_unreduced_grokking \
    --noise-filter 0.0 --max-secrets 2 --max-inits 1 --device cuda:0 2>&1 | tee -a "$LOG"

log "Stage 2.3: Exp 5A Model Scale & Gradient SNR (small/base/large, R in [1,20])"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp5a_model_scale --device cuda:0 2>&1 | tee -a "$LOG"

log "Stage 2.4: Exp 5B Cool-Bit Interference & Emb3 Ablation (n=128, h_cool in [0..40])"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp5b_cool_interference --device cuda:0 2>&1 | tee -a "$LOG"

log "Stage 2.5: Exp 6 White-Box vs Black-Box Benchmark on All Saved Checkpoints"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp6_wb_vs_bb --device cuda:0 2>&1 | tee -a "$LOG"

log "Stage 2.6: Exp 7 Integrated End-to-End Pipeline Benchmark (n=128 + n=256 showcase)"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp7_end_to_end --device cuda:0 2>&1 | tee -a "$LOG"

log "Stage 2.7: Generating All 6 Publication Figures (Fig 1-6)"
$PY -m src.plot_figures --pillar all 2>&1 | tee -a "$LOG"

log "Stage 2.8: Exp 4 Extended Multi-Init Pass (filling remaining init seeds -> 3 secrets x 2 inits)"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp4_unreduced_grokking \
    --max-secrets 3 --max-inits 2 --device cuda:0 2>&1 | tee -a "$LOG"

log "Stage 2.9: Refreshing Exp 6 & All 6 Figures after Extended Pass"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp6_wb_vs_bb --device cuda:0 2>&1 | tee -a "$LOG"
$PY -m src.plot_figures --pillar all 2>&1 | tee -a "$LOG"

log "ALL OVERNIGHT EXPERIMENTS & FIGURES COMPLETE!"
ls -lh results/summaries/ results/figures/ | tee -a "$LOG"
