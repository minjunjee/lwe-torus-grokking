#!/usr/bin/env bash
# Reviewer-Proof Final Sprint Runner (GPU 7 ONLY, TF32-accelerated for Pillar 2).
# Runs inside detached tmux session `lwe_research` on cs103-gpu (~5-6 hours total).
set -euo pipefail

cd /home/minjun_dev/lwe-torus-grokking
mkdir -p logs results/summaries results/figures

export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

LOG="logs/overnight_sprint2.log"
PY=".venv/bin/python"

log() {
    echo "=== [$(date '+%Y-%m-%d %H:%M:%S %Z')] $* ===" | tee -a "$LOG"
}

log "START Reviewer-Proof Sprint 2 Pipeline (GPU 7 ONLY: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv -i 7 | tee -a "$LOG"

# 1. Reviewer #2 Ablation #1: Binary Mean-Centering vs Pure Torus vs Joint Unwrapping (~2 min)
log "Stage R1: Running exp1_centering_ablation (Setting A Binary, m=2M, 20 seeds/cell)"
$PY -m src.run_exp1_centering_ablation --device cuda:0 --num-secrets 20 --m 2000000 2>&1 | tee -a "$LOG"

# 2. Finish any remaining runs of Exp 4 Core Pass (~20-40 min with TF32)
log "Stage R2: Finishing Exp 4 Core Pass (resuming automatically)"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp4_unreduced_grokking \
    --noise-filter 0.0 --max-secrets 2 --max-inits 1 --probe-every 1000 --device cuda:0 2>&1 | tee -a "$LOG"

# 3. Reviewer #2 Ablation #3: N=5 paired-seed Weight-Decay Causal Ablation (R=100, h=4, ~30 min)
log "Stage R3: Running exp4_wd_n5 (N=5 paired seeds wd=0.0 vs wd=0.01 at R=100, h=4)"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp4_wd_n5 \
    --probe-every 1000 --device cuda:0 2>&1 | tee -a "$LOG"

# 4. Exp 5A: Model Scale & Initial Gradient SNR (~1.0-1.2h)
log "Stage R4: Running exp5a_model_scale (small/base/large, R in [1,20])"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp5a_model_scale \
    --probe-every 1000 --device cuda:0 2>&1 | tee -a "$LOG"

# 5. Exp 5B: Cool-Bit Interference & Emb3 Ablation (~1.5h)
log "Stage R5: Running exp5b_cool_interference (n=128, h_cool in [0..40], Emb3 True/False)"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp5b_cool_interference \
    --probe-every 1000 --device cuda:0 2>&1 | tee -a "$LOG"

# 6. Exp 6: Comprehensive White-Box vs Black-Box Benchmark on All Saved Checkpoints (~2 min)
log "Stage R6: Running exp6_wb_vs_bb across all saved Exp4 & Exp5B checkpoints"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp6_wb_vs_bb \
    --device cuda:0 2>&1 | tee -a "$LOG"

# 7. Exp 7: Integrated End-to-End Cruel+Cool Pipeline Benchmark (~1.5h)
log "Stage R7: Running exp7_end_to_end (n=128 + n=256 showcase)"
$PY -m src.run_pillar2 --config configs/pillar2_grokking_xai.yaml --exp exp7_end_to_end \
    --probe-every 1000 --device cuda:0 2>&1 | tee -a "$LOG"

# 8. Generate ALL 6 Publication Figures
log "Stage R8: Generating All 6 Publication Figures (Fig 1-6)"
$PY -m src.plot_figures --pillar all 2>&1 | tee -a "$LOG"

log "ALL SPRINT 2 REVIEWER-PROOF EXPERIMENTS & FIGURES COMPLETE!"
ls -lh results/summaries/ results/figures/ | tee -a "$LOG"
