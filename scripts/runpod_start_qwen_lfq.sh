#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data /data/hf_cache /data/outputs/qwen_lfq

git -C /data/HDM pull origin main || true
python3 -c "import pyarrow" 2>/dev/null || pip install -q pyarrow
python3 -c "import webdataset" 2>/dev/null || pip install -q webdataset

CROCO_CKPT="/data/outputs/croco_lfq/croco_lfq_latest.safetensors"
OUT_DIR="/data/outputs/qwen_lfq"
RESUME_ARGS=()
if [[ -f "$OUT_DIR/qwen_lfq_latest.safetensors" ]]; then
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
        --resume "$OUT_DIR/qwen_lfq_latest.safetensors"
        --start_epoch "$START_EP"
        --start_step "$START_STEP"
    )
    echo "Auto-resuming Stage 2 Qwen3-LFQ from $OUT_DIR/qwen_lfq_latest.safetensors (ep=$START_EP, step=$START_STEP)"
fi

(
    cd /data && \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HOME=/data/hf_cache \
    exec python3 -u /data/HDM/scripts/train_qwen_lfq.py \
        --croco_lfq_ckpt "$CROCO_CKPT" \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --local_cache_dir /data/danbooru_cache_80 \
        --danbooru_start_shard 0 \
        --danbooru_num_shards 80 \
        --danbooru_index_dir /tmp/danbooru2026_anima_index \
        --qwen_repo KBlueLeaf/HDM-xut-340M-anime \
        --qwen_subfolder text_encoder \
        --tokenizer_subfolder tokenizer \
        --lora_rank 0 \
        --bit_aux_weight 0.25 \
        --batch_size 32 \
        --grad_accum 2 \
        --lr 1e-4 \
        --vis_lr_mult 3.0 \
        --warmup_steps 1000 \
        --max_steps 50000 \
        --val_every 1000 \
        --val_every_minutes 30 \
        --save_every_steps 5000 \
        --save_every_minutes 30 \
        --keep_last_n 3 \
        --save_dtype bf16 \
        --out_dir "$OUT_DIR" \
        --wandb_project qwen-lfq \
        --wandb_run_name qwen3-0.6b-croco-lfq32x12 \
        ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}
) >> /data/train_qwen_lfq.log 2>&1 &
echo "Started Stage 2 Qwen3-LFQ training job (PID $!) logging to /data/train_qwen_lfq.log"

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
