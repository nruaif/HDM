#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data /data/hf_cache /data/outputs/hdm_ism_v2

# Pull latest repo changes and ensure scipy is installed (for exact sOT linear_sum_assignment)
git -C /data/HDM pull origin main || true
python3 -c "import scipy" 2>/dev/null || pip install -q scipy

# Optional: Run v2 dataset generation (80 shards: 0120..0199) in the background inside /data
# Uncomment when running on a generation pod:
#(
#    cd /data && \
#    HF_XET_HIGH_PERFORMANCE=1 \
#    HF_HOME=/data/hf_cache \
#    exec python3 -u /data/HDM/scripts/runpod_gen_anima_wds_v2.py \
#        --hf-repo Shio-Koube/Anima-gen \
#        --start-shard 120 \
#        --num-shards 80 \
#        --shard-size 15000 \
#        --steps 8 \
#        --batch-size 64 \
#        --cfg 1.0 \
#        --vae-chunk 16 \
#        --work-dir /data/anima_wds
#) >> /data/gen_anima_v2.log 2>&1 &

# Auto-resume iSM v2 training from latest hourly/epoch checkpoint (restores online + Twin EMA!)
OUT_DIR="/data/outputs/hdm_ism_v2"
RESUME_ARGS=()
if [[ -f "$OUT_DIR/hdm_ism_v2_online_latest.safetensors" ]]; then
    START_EP=1
    START_STEP=0
    if [[ -f "$OUT_DIR/train_state.json" ]]; then
        read -r START_EP START_STEP < <(python3 -c '
import json, sys
s = json.load(open(sys.argv[1]))
ep = int(s.get("epoch", 1) or 1)
st = int(s.get("step", 0) or 0)
tag = str(s.get("tag", ""))
next_ep = ep + 1 if tag.startswith("epoch_") else max(1, ep)
print(next_ep, st)
' "$OUT_DIR/train_state.json")
    fi
    RESUME_ARGS=(
        --resume "$OUT_DIR/hdm_ism_v2_online_latest.safetensors"
        --start_epoch "$START_EP"
        --start_step "$START_STEP"
    )
    echo "Auto-resuming iSM v2 from $OUT_DIR/hdm_ism_v2_online_latest.safetensors (start_epoch=$START_EP, start_step=$START_STEP)"
fi

# Run EQ-SDXL 4ch iSM (2510.21250v1) + Shifted Square Crop v2 training on shards 120..199
(
    cd /data && \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HOME=/data/hf_cache \
    exec python3 -u /data/HDM/scripts/train_hdm_ism_v2.py \
        --hf_repo Shio-Koube/Anima-gen \
        --start_shard 120 \
        --num_shards 80 \
        --init_ckpt_repo Shio-Koube/HDM-xut-340M-anima-poc \
        --init_ckpt_file hdm_epoch_002.safetensors \
        --crop_size 512 \
        --mmdit_layers 4 \
        --mmdit_separate_attn \
        --te_layers 10,19,28 \
        --batch_size 16 \
        --grad_accum 1 \
        --epochs 100 \
        --ot_scale 32 \
        --wavelet_levels 5 \
        --wavelet_diff pseudo_huber \
        --w_max 3.5 \
        --t_interval 0.3 \
        --ema_target_decay 0.95 \
        --ema_infer_decay 0.9999 \
        --warmup_consistency_steps 500 \
        --val_every 0 \
        --val_every_minutes 60 \
        --save_every 1 \
        --save_every_minutes 60 \
        --keep_last_n 3 \
        --save_dtype bf16 \
        --out_dir "$OUT_DIR" \
        --activation_memory_budget 1 \
        --wandb_project hdm-ism-v2 \
        --wandb_run_name eqsdxl-mmdit4-te3-ism-crop-120_199 \
        ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}
) >> /data/train_ism_v2.log 2>&1 &
echo "Started HDM iSM v2 training job (PID $!) logging to /data/train_ism_v2.log"

# Sync /data to HF bucket every 30 minutes in the background
(
    while true; do
        echo "[$(date -Is)] Syncing /data -> hf://buckets/Shio-Koube/Notebook2-storage"
        HF_XET_HIGH_PERFORMANCE=1 hf buckets sync /data/ hf://buckets/Shio-Koube/Notebook2-storage \
            || echo "[$(date -Is)] Sync failed, retrying in 30m"
        sleep 1800
    done
) >> /tmp/hf_sync.log 2>&1 &
echo "Started HF bucket sync loop (PID $!) logging to /tmp/hf_sync.log"

# Launch Jupyter server immediately in the foreground
cd "$HOME/app"
exec ./start_server.sh
