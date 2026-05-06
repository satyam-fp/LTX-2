#!/usr/bin/env bash
# Run any subset of these iters end-to-end. Each LTX shot ≈ 14 min;
# 5 iters × 5 shots ≈ 6 hours total at full sequential cost.
# Stitch wraps each iter's 5 shot mp4s into final.mp4 via PyAV (drop-first-frame on shots 2-5).
# Per-iter timing: LTX wall-clock + stitch wall-clock written to timing.txt.
set -euo pipefail
cd /home/ubuntu/mixar/explore/LTX-2
PATH=/home/ubuntu/.local/bin:$PATH
EXP=experiments/016-fortress-5shot-validators-retries
STITCH=$EXP/stitch_iter.py
LOGDIR=$EXP/logs
TIMING=$EXP/timing.txt
mkdir -p "$LOGDIR"

fmt() {  # seconds → HH:MM:SS
  printf '%02d:%02d:%02d' $(($1 / 3600)) $((($1 % 3600) / 60)) $(($1 % 60))
}

run_iter() {
  local N=$1
  local ITER_START=$SECONDS
  local OUT=$EXP/outputs_iter_${N}
  echo "[$(date +%H:%M:%S)] iter-$N: LTX start" | tee -a "$TIMING"

  # Runner's built-in _stitch() shells out to `ffmpeg` which isn't on uv's PATH,
  # so the runner crashes after writing all per-shot mp4s. Catch that — the
  # per-shot mp4s are what we actually need; we PyAV-stitch ourselves below.
  { uv run ltx-blender-run \
      --manifest renders/fortress_multi_5shot_iter_${N}/shots.json \
      --no-matte --no-camera-lora --no-normals 2>&1 | tee "$LOGDIR/ltx_iter_${N}.log"; } || true
  rm -f "$OUT/final.concat.txt"  # leftover from runner's failed stitch attempt

  local LTX_END=$SECONDS
  local LTX_DUR=$((LTX_END - ITER_START))

  # Verify all 5 shot mp4s exist before stitching
  local missing=0
  for n in 01 02 03 04 05; do
    [ ! -f "$OUT/shot_${n}.mp4" ] && { echo "iter-$N: MISSING shot_${n}.mp4" | tee -a "$TIMING"; missing=1; }
  done
  if [ "$missing" -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] iter-$N: SKIP stitch (missing shots)" | tee -a "$TIMING"
    return 0
  fi

  /home/ubuntu/miniconda3/envs/comfyui/bin/python "$STITCH" "$N"
  local STITCH_DUR=$((SECONDS - LTX_END))
  local TOTAL_DUR=$((SECONDS - ITER_START))

  printf '[%s] iter-%-2s  LTX=%s  stitch=%s  total=%s\n' \
    "$(date +%H:%M:%S)" "$N" "$(fmt $LTX_DUR)" "$(fmt $STITCH_DUR)" "$(fmt $TOTAL_DUR)" \
    | tee -a "$TIMING"
}

OVERALL_START=$SECONDS
echo "===== run_iters.sh begin: $(date) =====" | tee -a "$TIMING"

# ─── iter 2 ──────────────────────────────────────────
run_iter 2

# ─── iter 5 ──────────────────────────────────────────
run_iter 5

# ─── iter 6 ──────────────────────────────────────────
run_iter 6

# ─── iter 7 ──────────────────────────────────────────
run_iter 7

# ─── iter 8 ──────────────────────────────────────────
run_iter 8

OVERALL_DUR=$((SECONDS - OVERALL_START))
echo "===== run_iters.sh done: total=$(fmt $OVERALL_DUR) =====" | tee -a "$TIMING"
