#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data /data/hf_cache /data/danbooru_reg_wds /data/outputs/hdm_reg

# 1. Clone repo on a brand new Space (or pull latest if already cloned)
if [[ ! -d /data/HDM/.git ]]; then
    git clone --depth 1 https://github.com/nruaif/HDM.git /data/HDM
else
    git -C /data/HDM pull origin main || true
fi

# 2. Ensure required Python packages exist on fresh Space
python3 -c "import pyarrow, webdataset" 2>/dev/null || pip install -q pyarrow webdataset

# (Optional) Restore previous cache/checkpoints from HF bucket on a brand new Space:
# HF_XET_HIGH_PERFORMANCE=1 hf buckets sync hf://buckets/Shio-Koube/Notebook2-storage /data/ || true

WDS_DIR="/data/danbooru_reg_wds"
OUT_DIR="/data/outputs/hdm_reg"
LOCAL_DANBOORU_ARGS=()
if [[ -d "/data/danbooru_cache_80" ]]; then
    LOCAL_DANBOORU_ARGS=(--danbooru_local_dir /data/danbooru_cache_80)
fi

# 3. Pre-cache Danbooru2026 (EQ-SDXL latents + CroCo v2 CLS + captions) -> train HDM-REG in background
(
    cd /data
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export HF_XET_HIGH_PERFORMANCE=1
    export HF_HOME=/data/hf_cache

    # Step A: Resumable WebDataset pre-caching (instant no-op once all 80 shards are cached)
    echo "[$(date -Is)] Step 1/2: Pre-caching Danbooru2026 + CroCo v2 CLS -> $WDS_DIR"
    python3 -u /data/HDM/scripts/precache_danbooru_croco_wds.py \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --start_shard 0 \
        --num_shards 80 \
        --danbooru_index_dir /tmp/danbooru2026_anima_index \
        --croco_cache_dir /data/hf_cache/croco \
        --out_dir "$WDS_DIR" \
        --batch_size 16 \
        --decode_workers 8 \
        ${LOCAL_DANBOORU_ARGS[@]+"${LOCAL_DANBOORU_ARGS[@]}"}

    # Step B: Auto-resume HDM-REG from latest ckpt if present, else start from base HDM-xut-340M
    CKPT_ARGS=()
    if [[ -f "$OUT_DIR/hdm_reg_latest.safetensors" ]]; then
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
        CKPT_ARGS=(
            --resume "$OUT_DIR/hdm_reg_latest.safetensors"
            --start_epoch "$START_EP"
            --start_step "$START_STEP"
        )
        echo "[$(date -Is)] Auto-resuming HDM-REG from $OUT_DIR/hdm_reg_latest.safetensors (start_epoch=$START_EP, start_step=$START_STEP)"
    else
        echo "[$(date -Is)] Initializing HDM-REG from base KBlueLeaf/HDM-xut-340M-anime + MMDiT4 + 3-layer Qwen3 + REG CLS x-pred"
    fi

    # Step C: Train HDM-REG (save + validate every 60 minutes)
    echo "[$(date -Is)] Step 2/2: Starting HDM-REG training"
    exec python3 -u /data/HDM/scripts/train_hdm_reg.py \
        --wds_dir "$WDS_DIR" \
        --hdm_repo KBlueLeaf/HDM-xut-340M-anime \
        --mmdit_layers 4 \
        --mmdit_separate_attn \
        --te_layers 10,19,28 \
        --crop_size 512 \
        --cls_dim 768 \
        --cls_norm stats \
        --cls_loss_weight 0.05 \
        --cls_lr 1e-4 \
        --batch_size 16 \
        --grad_accum 1 \
        --num_workers 4 \
        --epochs 100 \
        --compile \
        --activation_memory_budget 1 \
        --val_every 0 \
        --val_every_minutes 60 \
        --val_num_prompts 12 \
        --save_every 1 \
        --save_every_minutes 60 \
        --keep_last_n 3 \
        --save_dtype bf16 \
        --out_dir "$OUT_DIR" \
        --wandb_project hdm-reg \
        --wandb_run_name eqsdxl-base-mmdit4-te3-croco-reg-xpred \
        ${CKPT_ARGS[@]+"${CKPT_ARGS[@]}"}
) >> /data/train_hdm_reg.log 2>&1 &
echo "Started HDM-REG cache + train pipeline (PID $!) logging to /data/train_hdm_reg.log"

# 4. Sync /data to HF bucket every 30 minutes
(
    while true; do
        echo "[$(date -Is)] Syncing /data -> hf://buckets/Shio-Koube/Notebook2-storage"
        HF_XET_HIGH_PERFORMANCE=1 hf buckets sync /data/ hf://buckets/Shio-Koube/Notebook2-storage \
            || echo "[$(date -Is)] Sync failed, retrying in 30m"
        sleep 1800
    done
) >> /tmp/hf_sync.log 2>&1 &
echo "Started HF bucket sync loop (PID $!) logging to /tmp/hf_sync.log"

# 5. Launch Jupyter server in foreground
cd "$HOME/app"
exec ./start_server.sh
