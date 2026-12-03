#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data /data/hf_cache /data/hf_cache/croco /data/outputs/croco_lfq

git -C /data/HDM pull origin main || true
python3 -c "import webdataset" 2>/dev/null || pip install -q webdataset

OUT_DIR="/data/outputs/croco_lfq"
RESUME_ARGS=()
if [[ -f "$OUT_DIR/croco_lfq_latest.safetensors" ]]; then
    START_EP=1
    START_STEP=0
    if [[ -f "$OUT_DIR/train_state.json" ]]; then
        read -r START_EP START_STEP < <(python3 -c '
import json, sys
s = json.load(open(sys.argv[1]))
ep = int(s.get("epoch", 1) or 1)
st = int(s.get("step", 0) or 0)
print(max(1, ep), st)
' "$OUT_DIR/train_state.json")
    fi
    RESUME_ARGS=(
        --resume "$OUT_DIR/croco_lfq_latest.safetensors"
        --start_epoch "$START_EP"
        --start_step "$START_STEP"
    )
    echo "Auto-resuming Stage 1 CroCo-LFQ from $OUT_DIR/croco_lfq_latest.safetensors (ep=$START_EP, step=$START_STEP)"
fi

(
    cd /data && \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HOME=/data/hf_cache \
    exec python3 -u /data/HDM/scripts/train_croco_lfq.py \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --danbooru_start_shard 0 \
        --danbooru_num_shards 80 \
        --local_cache_dir /data/danbooru_cache_80 \
        --cache_short_side 0 \
        --download_workers 8 \
        --croco_preset vit_base \
        --croco_cache_dir /data/hf_cache/croco \
        --img_size 224 \
        --mask_ratio 0.95 \
        --full_mask_prob 0.50 \
        --num_tokens 32 \
        --num_bits 12 \
        --bottleneck_layers 4 \
        --post_q_layers 2 \
        --entropy_loss_weight 0.01 \
        --commitment_loss_weight 0.05 \
        --lfq_aux_warmup 2000 \
        --batch_size 64 \
        --grad_accum 1 \
        --lr 3e-4 \
        --backbone_lr_mult 0.5 \
        --warmup_steps 500 \
        --max_steps 100000 \
        --val_every 1000 \
        --val_every_minutes 30 \
        --save_every_steps 5000 \
        --save_every_minutes 30 \
        --keep_last_n 3 \
        --save_dtype bf16 \
        --out_dir "$OUT_DIR" \
        --wandb_project croco-lfq \
        --wandb_run_name croco-v2-vitb-lfq32x12-danbooru \
        ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}
) >> /data/train_croco_lfq.log 2>&1 &
echo "Started Stage 1 CroCo-LFQ training job (PID $!) logging to /data/train_croco_lfq.log"

# Sync /data to HF bucket every 30 minutes
(
    while true; do
        echo "[$(date -Is)] Syncing /data -> hf://buckets/Shio-Koube/Notebook2-storage"
        HF_XET_HIGH_PERFORMANCE=1 hf buckets sync /data/ hf://buckets/Shio-Koube/Notebook2-storage \
            || echo "[$(date -Is)] Sync failed, retrying in 30m"
        sleep 1800
    done
) >> /tmp/hf_sync.log 2>&1 &
echo "Started HF bucket sync loop (PID $!) logging to /tmp/hf_sync.log"

cd "$HOME/app"
exec ./start_server.sh
