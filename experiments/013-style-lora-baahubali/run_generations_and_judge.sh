#!/usr/bin/env bash
# Runs all 3 generation scenarios for exp 013, then executes the judge.
# Usage:
#   bash experiments/013-style-lora-baahubali/run_generations_and_judge.sh [ckpt_path]
#   - if ckpt_path omitted, resolves the newest lora_weights_step_*.safetensors
set -e
cd /home/satyam/explore/mx-video/LTX-2

EXP=experiments/013-style-lora-baahubali
LOG_DIR=logs/013_gen
mkdir -p "$LOG_DIR"

CKPT_DIR="$EXP/training_output/checkpoints"
if [ -n "${1-}" ]; then
  CKPT="$1"
else
  CKPT=$(ls -t "$CKPT_DIR"/lora_weights_step_*.safetensors 2>/dev/null | head -1)
fi
if [ -z "$CKPT" ] || [ ! -f "$CKPT" ]; then
  echo "ERROR: no LoRA checkpoint found under $CKPT_DIR"
  exit 1
fi
echo "using LoRA: $CKPT"

# Patch the manifest paths to point at the resolved checkpoint.
# (If the resolver picked the "newest" instead of step_01500, we don't
# want to silently use a file that doesn't exist.)
.venv/bin/python - <<PY
import json
from pathlib import Path
exp = Path("$EXP")
ckpt = "$CKPT"
for name in ["gen_with_trigger.json", "gen_without_trigger.json"]:
    path = exp / name
    m = json.loads(path.read_text())
    for s in m["shots"]:
        for lora in s.get("extra_loras", []):
            # Rewrite any path whose stem starts with "lora_weights_step_"
            if "lora_weights_step_" in lora.get("path", "") or lora.get("path", "").endswith(".safetensors"):
                # Only rewrite the style LoRA (not the detailer)
                if "ic-lora-detailer" not in lora["path"]:
                    lora["path"] = ckpt
    path.write_text(json.dumps(m, indent=2) + "\n")
    print(f"updated {path}")
PY

run_gen() {
  local name=$1
  local manifest=$2
  local output_subdir=$3
  echo ">>> generating: $name"
  local t0=$(date +%s.%N)
  .venv/bin/python -m ltx_blender_bridge.runner \
    --manifest "$manifest" \
    --no-matte --no-camera-lora --no-normals \
    > "$LOG_DIR/gen_$name.log" 2>&1 || {
      echo "  ✗ $name FAILED; see $LOG_DIR/gen_$name.log"
      return 1
    }
  local t1=$(date +%s.%N)
  local wall=$(awk -v s="$t0" -v e="$t1" 'BEGIN{printf "%.1f", e-s}')
  echo "  ✓ $name done in ${wall}s"
}

# Run the three conditions. Each writes to experiments/013-.../$output_subdir/
run_gen with_trigger     "$EXP/gen_with_trigger.json"     out_baahubali_trigger
run_gen without_trigger  "$EXP/gen_without_trigger.json"  out_baahubali_no_trigger
run_gen control_no_lora  "$EXP/gen_control_no_lora.json"  out_control_no_lora

echo ""
echo ">>> running judge"
.venv/bin/python "$EXP/judge.py" 2>&1 | tee "$LOG_DIR/judge.log"

echo ""
echo ">>> attaching outputs to experiment 013"
.venv/bin/python - <<PY
import subprocess, av, json, os, shutil
from pathlib import Path
exp = Path("$EXP")
outputs = exp / "outputs"
thumbs = exp / "thumbnails"
outputs.mkdir(exist_ok=True)
thumbs.mkdir(exist_ok=True)
for scen in ["out_baahubali_trigger", "out_baahubali_no_trigger", "out_control_no_lora"]:
    sdir = exp / scen
    mp4s = list(sdir.glob("*.mp4"))
    if not mp4s:
        print(f"  skip {scen}: no mp4")
        continue
    src = mp4s[0].resolve()
    tag = scen.replace("out_", "")
    dst = outputs / f"{tag}.mp4"
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    rel = os.path.relpath(src, dst.parent.resolve())
    dst.symlink_to(rel)
    print(f"  attached {tag}: {dst}")
PY

echo ""
echo "=== Phase 013 complete ==="
ls -la "$EXP/outputs/" 2>&1 | grep -v "^total\|^d"
