#!/usr/bin/env bash
# Resume run for exp-016: only iters 5, 6, 7, 8 (iter-2 already done).
# Same per-iter timing + ffmpeg-stitch-failure resilience as run_iters.sh.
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

  { uv run ltx-blender-run \
      --manifest renders/fortress_multi_5shot_iter_${N}/shots.json \
      --no-matte --no-camera-lora --no-normals 2>&1 | tee "$LOGDIR/ltx_iter_${N}.log"; } || true
  rm -f "$OUT/final.concat.txt"

  local LTX_END=$SECONDS
  local LTX_DUR=$((LTX_END - ITER_START))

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
echo "===== run_iters_resume.sh begin: $(date) =====" | tee -a "$TIMING"

run_iter 5
run_iter 6
run_iter 7
run_iter 8

OVERALL_DUR=$((SECONDS - OVERALL_START))
echo "===== run_iters_resume.sh done: total=$(fmt $OVERALL_DUR) =====" | tee -a "$TIMING"
