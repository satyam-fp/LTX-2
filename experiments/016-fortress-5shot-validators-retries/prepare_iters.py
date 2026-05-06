"""Prepare 5 alternative LTX hero chains from the user's batch-v3 iters.

For each iter (2, 5, 6, 7, 8):

  renders/fortress_multi_5shot_iter_<N>/
    shot_01/
      hero.png       <- iter/wb_0001_textured_*_0.png        (resized to 1536×1024)
      hero_end.png   <- iter/wb_0081_textured_*_0.png
      depth.mp4      -> renders/fortress_multi_5shot/shot_01/depth.mp4   (symlink)
      camera.json    -> renders/fortress_multi_5shot/shot_01/camera.json (symlink)
    shot_02/
      hero.png       <- iter/wb_0081_textured_*_0.png   (= shot_01/hero_end byte-equivalent)
      hero_end.png   <- iter/wb_0161_textured_*_0.png
      depth.mp4 / camera.json (symlinks)
    shot_03/
      hero      = iter/wb_0161
      hero_end  = iter/wb_0241
    shot_04/
      hero      = iter/wb_0241
      hero_end  = iter/wb_0321
    shot_05/
      hero      = iter/wb_0321
      hero_end  = iter/wb_0401

  shots.json -> output_dir = experiments/016-.../outputs_iter_<N>/

Output is a Bash file with one ready-to-run LTX command per iter.
"""
from __future__ import annotations
import json
from pathlib import Path
from PIL import Image

ROOT = Path("/home/ubuntu/mixar/explore/LTX-2")
RENDERS = ROOT / "renders"
EXP = ROOT / "experiments/016-fortress-5shot-validators-retries"
TARGET_W, TARGET_H = 1536, 1024
# Per-iter LTX prompts live in iter_prompts.json — edit there to change aesthetics.
ITER_PROMPTS = json.loads((EXP / "iter_prompts.json").read_text())
DEFAULT_FALLBACK_PROMPT = (
    "Cinematic dolly through an ancient hilltop stone fortress at golden hour, late afternoon. "
    "Aged sandstone walls and weathered wooden palisades in warm honey tones. Smooth steady camera move, "
    "no shake. No people, no text."
)

SHOTS = [
    ("shot_01", "wb_0001", "wb_0081"),
    ("shot_02", "wb_0081", "wb_0161"),
    ("shot_03", "wb_0161", "wb_0241"),
    ("shot_04", "wb_0241", "wb_0321"),
    ("shot_05", "wb_0321", "wb_0401"),
]
ITERS = [2, 5, 6, 7, 8]
V1 = RENDERS / "fortress_multi_5shot"  # source of depth + camera


def find_hero(iter_dir: Path, wb_tag: str) -> Path:
    matches = sorted(p for p in iter_dir.glob(f"{wb_tag}_textured_*_0.png") if "with_prompt" not in p.name)
    if not matches:
        raise FileNotFoundError(f"no {wb_tag} hero in {iter_dir}")
    return matches[0]


def resized_save(src: Path, dst: Path) -> None:
    im = Image.open(src).convert("RGB")
    if im.size != (TARGET_W, TARGET_H):
        im = im.resize((TARGET_W, TARGET_H), Image.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, "PNG")


def prepare_iter(n: int) -> dict:
    iter_src = RENDERS / f"batch-v3-iter-{n}"
    iter_dst = RENDERS / f"fortress_multi_5shot_iter_{n}"
    output_dir = EXP / f"outputs_iter_{n}"
    output_dir.mkdir(parents=True, exist_ok=True)

    for shot_id, wb_start, wb_end in SHOTS:
        sd = iter_dst / shot_id
        sd.mkdir(parents=True, exist_ok=True)
        # Heros — resized copies (chain link is byte-equivalent: shot_N/hero_end and shot_(N+1)/hero
        # are both copies of iter/<wb_end>_textured_*_0.png so they bytewise match)
        resized_save(find_hero(iter_src, wb_start), sd / "hero.png")
        resized_save(find_hero(iter_src, wb_end), sd / "hero_end.png")
        # depth + camera — symlink to v1
        for f in ("depth.mp4", "camera.json"):
            link = sd / f
            target = (V1 / shot_id / f).resolve()
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(target)

    iter_prompt = ITER_PROMPTS.get(f"iter_{n}", {}).get("ltx_prompt", DEFAULT_FALLBACK_PROMPT)
    manifest = {
        "version": 1,
        "output_dir": str(output_dir),
        "defaults": {
            "fps": 16,
            "resolution": [TARGET_W, TARGET_H],
            "seed": 137,
            "depth_strength": 1.0,
            "hero_strength": 1.0,
            "hero_end_strength": 1.0,
            "matte_strength": 1.0,
            "normal_strength": 0.0,
        },
        "shots": [
            {
                "id": shot_id,
                "prompt": iter_prompt,
                "source": str(iter_dst / shot_id),
                "num_frames": 81,
                "camera_lora": "",
                "continuity": None,
            }
            for shot_id, _, _ in SHOTS
        ],
    }
    manifest_path = iter_dst / "shots.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return {"iter": n, "iter_dst": iter_dst, "manifest": manifest_path, "output_dir": output_dir}


def main() -> None:
    summaries = [prepare_iter(n) for n in ITERS]
    print("Prepared:")
    for s in summaries:
        print(f"  iter-{s['iter']:>2}  manifest = {s['manifest']}")
        print(f"           outputs  = {s['output_dir']}")

    # Write a runner script with one LTX command per iter + stitch + per-iter timing
    runner = EXP / "run_iters.sh"
    iter_blocks = "\n".join(
        f"# ─── iter {s['iter']} ──────────────────────────────────────────\nrun_iter {s['iter']}\n"
        for s in summaries
    )
    runner.write_text(f"""\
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

fmt() {{  # seconds → HH:MM:SS
  printf '%02d:%02d:%02d' $(($1 / 3600)) $((($1 % 3600) / 60)) $(($1 % 60))
}}

run_iter() {{
  local N=$1
  local ITER_START=$SECONDS
  local OUT=$EXP/outputs_iter_${{N}}
  echo "[$(date +%H:%M:%S)] iter-$N: LTX start" | tee -a "$TIMING"

  # Runner's built-in _stitch() shells out to `ffmpeg` which isn't on uv's PATH,
  # so the runner crashes after writing all per-shot mp4s. Catch that — the
  # per-shot mp4s are what we actually need; we PyAV-stitch ourselves below.
  {{ uv run ltx-blender-run \\
      --manifest renders/fortress_multi_5shot_iter_${{N}}/shots.json \\
      --no-matte --no-camera-lora --no-normals 2>&1 | tee "$LOGDIR/ltx_iter_${{N}}.log"; }} || true
  rm -f "$OUT/final.concat.txt"  # leftover from runner's failed stitch attempt

  local LTX_END=$SECONDS
  local LTX_DUR=$((LTX_END - ITER_START))

  local missing=0
  for n in 01 02 03 04 05; do
    [ ! -f "$OUT/shot_${{n}}.mp4" ] && {{ echo "iter-$N: MISSING shot_${{n}}.mp4" | tee -a "$TIMING"; missing=1; }}
  done
  if [ "$missing" -ne 0 ]; then
    echo "[$(date +%H:%M:%S)] iter-$N: SKIP stitch (missing shots)" | tee -a "$TIMING"
    return 0
  fi

  /home/ubuntu/miniconda3/envs/comfyui/bin/python "$STITCH" "$N"
  local STITCH_DUR=$((SECONDS - LTX_END))
  local TOTAL_DUR=$((SECONDS - ITER_START))

  printf '[%s] iter-%-2s  LTX=%s  stitch=%s  total=%s\\n' \\
    "$(date +%H:%M:%S)" "$N" "$(fmt $LTX_DUR)" "$(fmt $STITCH_DUR)" "$(fmt $TOTAL_DUR)" \\
    | tee -a "$TIMING"
}}

OVERALL_START=$SECONDS
echo "===== run_iters.sh begin: $(date) =====" | tee -a "$TIMING"

{iter_blocks}
OVERALL_DUR=$((SECONDS - OVERALL_START))
echo "===== run_iters.sh done: total=$(fmt $OVERALL_DUR) =====" | tee -a "$TIMING"
""")
    runner.chmod(0o755)
    print(f"\nRunner: {runner}")
    print("  Run all: bash experiments/016-fortress-5shot-validators-retries/run_iters.sh")
    print("  Or one at a time: edit run_iters.sh to keep only the iters you want, then run.")
    print(f"  Per-iter timing → {EXP / 'timing.txt'}")


if __name__ == "__main__":
    main()
