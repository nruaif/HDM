#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data /data/hf_cache /data/outputs/hdm_reg

# 1. Clone repo on a brand new Space (or pull latest if already cloned)
if [[ ! -d /data/HDM/.git ]]; then
    git clone --depth 1 https://github.com/nruaif/HDM.git /data/HDM
else
    git -C /data/HDM pull origin main || true
fi

# 2. Ensure required Python packages exist on fresh Space
python3 -c "import pyarrow, webdataset" 2>/dev/null || pip install -q pyarrow webdataset

# (Optional) Restore previous checkpoints from HF bucket on a brand new Space:
# HF_XET_HIGH_PERFORMANCE=1 hf buckets sync hf://buckets/Shio-Koube/Notebook2-storage /data/ || true

# 3. Auto-resume HDM-REG if latest ckpt exists, otherwise start from base KBlueLeaf/HDM-xut-340M-anime
OUT_DIR="/data/outputs/hdm_reg"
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
    echo "Auto-resuming HDM-REG from $OUT_DIR/hdm_reg_latest.safetensors (start_epoch=$START_EP, start_step=$START_STEP)"
else
    echo "Initializing HDM-REG from base KBlueLeaf/HDM-xut-340M-anime + MMDiT4 + 3-layer Qwen3 + CroCo CLS x-pred"
fi

# 4. Run dual-stream (50% Anima-gen + 50% Danbooru2026) HDM-REG training in background (save + val every 60 mins)
(
    cd /data && \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HOME=/data/hf_cache \
    exec python3 -u /data/HDM/scripts/train_hdm_reg.py \
        --hf_repo Shio-Koube/Anima-gen \
        --start_shard 120 \
        --num_shards 80 \
        --anima_tag anima_generated \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --danbooru_ratio 0.5 \
        --danbooru_min_score 0 \
        --danbooru_index_dir /tmp/danbooru2026_anima_index \
        --croco_cache_dir /data/hf_cache/croco \
        --hdm_repo KBlueLeaf/HDM-xut-340M-anime \
        --mmdit_layers 4 \
        --mmdit_separate_attn \
        --tread_grid_size 4 \
        --te_layers 10,19,28 \
        --crop_size 512 \
        --cls_dim 768 \
        --cls_norm stats \
        --cls_calib_samples 1024 \
        --cls_loss_weight 0.05 \
        --cls_lr 1e-4 \
        --lr 0.1 \
        --batch_size 32 \
        --grad_accum 8 \
        --decode_workers 8 \
        --shuffle_buf 256 \
        --epochs 100 \
        --compile \
        --activation_memory_budget 0.5 \
        --val_every 0 \
        --val_every_minutes 60 \
        --val_num_prompts 12 \
        --save_every 1 \
        --save_every_minutes 60 \
        --keep_last_n 3 \
        --save_dtype bf16 \
        --log_every 1 \
        --out_dir "$OUT_DIR" \
        --wandb_project hdm-reg \
        --wandb_run_name eqsdxl-base-mmdit4-te3-croco-reg-xpred-stream \
        ${CKPT_ARGS[@]+"${CKPT_ARGS[@]}"}
) >> /data/train_hdm_reg.log 2>&1 &
echo "Started HDM-REG streaming training job (PID $!) logging to /data/train_hdm_reg.log"

# 5. Sync /data to HF bucket every 30 minutes
(
    while true; do
        echo "[$(date -Is)] Syncing /data -> hf://buckets/Shio-Koube/Notebook2-storage"
        HF_XET_HIGH_PERFORMANCE=1 hf buckets sync /data/ hf://buckets/Shio-Koube/Notebook2-storage \
            || echo "[$(date -Is)] Sync failed, retrying in 30m"
        sleep 1800
    done
) >> /tmp/hf_sync.log 2>&1 &
echo "Started HF bucket sync loop (PID $!) logging to /tmp/hf_sync.log"

# 6. Launch Jupyter server in foreground
cd "$HOME/app"
exec ./start_server.sh
