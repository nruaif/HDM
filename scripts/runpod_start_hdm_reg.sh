#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data /data/hf_cache /data/danbooru_reg_wds /data/outputs/hdm_reg

# Clone or update HDM repo (works on a brand-new space too)
if [[ ! -d /data/HDM/.git ]]; then
    git clone https://github.com/nruaif/HDM.git /data/HDM
else
    git -C /data/HDM pull origin main || true
fi

# Ensure pyarrow (Danbooru2026 parquet index) and webdataset (fast pre-cached WDS loader) are installed
python3 -c "import pyarrow, webdataset" 2>/dev/null || pip install -q pyarrow webdataset

WDS_DIR="/data/danbooru_reg_wds"
OUT_DIR="/data/outputs/hdm_reg"
LOCAL_DANBOORU_ARGS=()
if [[ -d "/data/danbooru_cache_80" ]]; then
    LOCAL_DANBOORU_ARGS=(--danbooru_local_dir /data/danbooru_cache_80)
fi

# Pre-cache Danbooru2026 -> WebDataset (EQ-SDXL latents + CroCo v2 ViT-Base CLS + Anima captions),
# then auto-resume & launch HDM-REG training (base HDM-xut-340M + MMDiT4 + 3-layer Qwen3 + CLS x-pred)
(
    cd /data
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export HF_XET_HIGH_PERFORMANCE=1
    export HF_HOME=/data/hf_cache

    echo "[$(date -Is)] Step 1/2: Pre-caching Danbooru2026 + CroCo v2 CLS into $WDS_DIR (resumable)"
    python3 -u /data/HDM/scripts/precache_danbooru_croco_wds.py \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --start_shard 0 \
        --num_shards 80 \
        --danbooru_index_dir /data/danbooru2026_anima_index \
        --croco_cache_dir /data/hf_cache/croco \
        --out_dir "$WDS_DIR" \
        --batch_size 16 \
        --decode_workers 8 \
        ${LOCAL_DANBOORU_ARGS[@]+"${LOCAL_DANBOORU_ARGS[@]}"}

    RESUME_ARGS=()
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
        RESUME_ARGS=(
            --resume "$OUT_DIR/hdm_reg_latest.safetensors"
            --start_epoch "$START_EP"
            --start_step "$START_STEP"
        )
        echo "[$(date -Is)] Auto-resuming HDM-REG from $OUT_DIR/hdm_reg_latest.safetensors (start_epoch=$START_EP, start_step=$START_STEP)"
    fi

    echo "[$(date -Is)] Step 2/2: Launching HDM-REG training (base HDM + MMDiT4 + 3-layer Qwen3 + CroCo CLS x-pred)"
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
        ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}
) >> /data/train_hdm_reg.log 2>&1 &
echo "Started HDM-REG precache + training pipeline (PID $!) logging to /data/train_hdm_reg.log"

# Sync /data to HF bucket every 30 minutes in the background
HF_BUCKET="${HF_BUCKET:-hf://buckets/Shio-Koube/Notebook2-storage}"
(
    while true; do
        echo "[$(date -Is)] Syncing /data -> $HF_BUCKET"
        HF_XET_HIGH_PERFORMANCE=1 hf buckets sync /data/ "$HF_BUCKET" \
            || echo "[$(date -Is)] Sync failed, retrying in 30m"
        sleep 1800
    done
) >> /tmp/hf_sync.log 2>&1 &
echo "Started HF bucket sync loop (PID $!) logging to /tmp/hf_sync.log"

# Launch Jupyter server immediately in the foreground
if [[ -x "$HOME/app/start_server.sh" ]]; then
    cd "$HOME/app"
    exec ./start_server.sh
fi
