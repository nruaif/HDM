#!/usr/bin/env bash
set -euo pipefail

mkdir -p /data /data/hf_cache /data/outputs/hdm_v2

# Pull latest repo changes and ensure pyarrow is installed (for Danbooru2026 parquet index)
git -C /data/HDM pull origin main || true
python3 -c "import pyarrow" 2>/dev/null || pip install -q pyarrow

# v2 dataset generation block (80 disjoint shards: 0120..0199) — uncomment on a gen pod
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

# Auto-resume HDM v2 from latest checkpoint (overrides --init_ckpt_local once saved)
OUT_DIR="/data/outputs/hdm_v2"
RESUME_ARGS=()
if [[ -f "$OUT_DIR/hdm_v2_latest.safetensors" ]]; then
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
        --resume "$OUT_DIR/hdm_v2_latest.safetensors"
        --start_epoch "$START_EP"
        --start_step "$START_STEP"
    )
    echo "Auto-resuming HDM v2 from $OUT_DIR/hdm_v2_latest.safetensors (start_epoch=$START_EP, start_step=$START_STEP)"
fi

# Run EQ-SDXL 4ch Pure Rectified Flow + Shifted Square Crop v2 training
# Dual-stream: 50% Shio-Koube/Anima-gen (shards 120..199, +anima_generated) + 50% nyanko-devs/danbooru2026
(
    cd /data && \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HOME=/data/hf_cache \
    exec python3 -u /data/HDM/scripts/train_hdm_v2.py \
        --hf_repo Shio-Koube/Anima-gen \
        --start_shard 120 \
        --num_shards 80 \
        --anima_tag anima_generated \
        --danbooru_repo nyanko-devs/danbooru2026 \
        --danbooru_ratio 0.5 \
        --danbooru_index_dir /tmp/danbooru2026_anima_index \
        --init_ckpt_local /data/outputs/hdm_eqsdxl_arch_ablation/hdm_eqsdxl_step_274872.safetensors \
        --crop_size 512 \
        --mmdit_layers 4 \
        --mmdit_separate_attn \
        --te_layers 10,19,28 \
        --batch_size 16 \
        --grad_accum 1 \
        --epochs 100 \
        --val_every 0 \
        --val_every_minutes 60 \
        --save_every 1 \
        --save_every_minutes 60 \
        --keep_last_n 3 \
        --save_dtype bf16 \
        --val_num_prompts 12 \
        --out_dir "$OUT_DIR" \
        --activation_memory_budget 1 \
        --wandb_project hdm-v2 \
        --wandb_run_name eqsdxl-mmdit4-te3-crop-dual-anima120_199-danbooru \
        ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"}
) >> /data/train_hdm_v2.log 2>&1 &
echo "Started HDM v2 training job (PID $!) logging to /data/train_hdm_v2.log"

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
