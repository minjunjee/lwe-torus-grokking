#!/usr/bin/env bash
# Detached follow-up watcher: waits cleanly for `run_overnight_tmux.sh` (Exp 7) to finish on GPU 7,
# then automatically executes:
#   1. exp1_centering_ablation --mode tight (~5 min)
#   2. exp5b_cool_interference_clean (~45-50 min)
#   3. plot_figures --pillar all (regenerates all 6 publication figures!)
set -euo pipefail

cd /home/minjun_dev/lwe-torus-grokking
mkdir -p logs results/summaries results/figures

export CUDA_VISIBLE_DEVICES=7
export PYTHONPATH=.
export PYTHONUNBUFFERED=1

LOG="logs/followup_optionB.log"
PY=".venv/bin/python"

log() {
    echo "=== [$(date '+%Y-%m-%d %H:%M:%S %Z')] $* ===" | tee -a "$LOG"
}

log "Watcher started. Waiting for active Sprint 2 (Exp 7) to finish before using GPU 7..."
while pgrep -f "[r]un_overnight_tmux.sh" >/dev/null 2>&1 || pgrep -f "[e]xp7_end_to_end" >/dev/null 2>&1; do
    sleep 30
done

log "Exp 7 finished! Starting Option B Follow-up Suite on GPU 7 (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv -i 7 | tee -a "$LOG"

log "Followup 1/3: Running exp1_centering_ablation --mode tight (m=500K dense binary & Setting C)"
$PY -m src.run_exp1_centering_ablation --mode tight --device cuda:0 --num-secrets 20 2>&1 | tee -a "$LOG"

log "Followup 2/3: Running exp5b_cool_interference_clean (h_cruel=3, sigma_e=0.20, Emb3 True/False)"
$PY -m src.run_exp5b_clean --config configs/pillar2_grokking_xai.yaml --device cuda:0 2>&1 | tee -a "$LOG"

log "Followup 3/3: Regenerating ALL 6 Publication Figures (Fig 1-6)"
$PY -m src.plot_figures --pillar all 2>&1 | tee -a "$LOG"

log "ALL OPTION B FOLLOW-UP EXPERIMENTS & FIGURES COMPLETE!"
ls -lh results/summaries/ results/figures/ | tee -a "$LOG"
