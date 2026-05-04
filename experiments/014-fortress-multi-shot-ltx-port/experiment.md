---
id: '014'
title: 'Fortress 3-shot LTX port — start+end+depth pinning vs wan22 exp-003'
date: '2026-05-02'
status: completed
parent: 003-wan22
base_recipe: wan22-strict-high
tags: [fortress, multi-shot, ltx-port, start-end-pin, depth, ic-lora-union, apples-to-apples]
scene: fortress_multi_kf
resolution: 1536x1024
seed: 137
rating: 8
promoted_to_baseline: false
---

## Hypothesis

Port wan22-blender-bridge exp-003 (3-shot stitched fortress @ VACE strict-high) to LTX-2's `ICLoraPipeline` to compare the two video-gen stacks on identical inputs. The mechanism we want to validate: **ICLoraPipeline natively supports start frame + end frame + depth map in a single call** by routing `frame_idx=0` images through `VideoConditionByLatentIndex` (hard latent pin) and `frame_idx=N-1` images through `VideoConditionByKeyframeIndex` (soft attention guide), alongside `video_conditioning=[(depth.mp4, 1.0)]` for IC-LoRA-Union-Control.

This means LTX gets a closer mechanism-match to wan22 than we initially expected — wan22 pinned both ends of each shot via VACE's start/end RGB-mask mechanism, and LTX can do something analogous (asymmetric: hard start, soft end, but both anchored).

Expected outcomes:
1. **Endpoint MAE comparable**: shot start MAE should be very low (hard pin); shot end MAE should be similar to wan22's 30-40 (soft pin allows some drift but anchors structurally).
2. **Boundary MAE potentially lower than wan22**: each shot's `hero_start.png` is a literal byte-copy of the previous shot's `hero_end.png`, exactly as in wan22. Plus LTX's hard-pin at frame 0 means the first frame of shot N+1 reproduces the shared hero very tightly.
3. **Visual quality difference**: LTX is a different model architecture; expect different texture rendition + different motion handling. The interesting question is whether LTX at 1536×1024 (higher than wan22's 832×512) produces a more cinematic look at comparable wall-clock.

## Changes vs parent (wan22 exp-003 strict-high)

| Axis | Parent (wan22 strict-high) | This (014 LTX port) | Why |
|---|---|---|---|
| Pipeline | Wan2.2-VACE-Fun-A14B (VideoX-Fun) | LTX-2.3 distilled (`ICLoraPipeline`) | model swap is the core experiment |
| Resolution | 832×512 (1.625:1) | **1536×1024 (3:2)** | LTX's typical resolution for production runs |
| FPS | 16 | 16 | identical |
| `num_frames` per shot | 81 | 81 | identical |
| Depth control | VACE depth at strength=1.0, mask=0.5 | `IC-LoRA-Union-Control` LoRA + `video_conditioning=[(depth.mp4, 1.0)]` | depth is the only control signal in both; wan22 used VACE's explicit depth-control conditioning, LTX uses an IC-LoRA trained on depth+normals+canny |
| Start-frame pin | VACE start-image RGB mask at frame 0 | `ImageConditioningInput(hero.png, frame_idx=0, strength=1.0)` → `VideoConditionByLatentIndex` (latent replace) | hard pin in both |
| End-frame pin | VACE end-image RGB mask at frame N-1 | `ImageConditioningInput(hero_end.png, frame_idx=80, strength=1.0)` → `VideoConditionByKeyframeIndex` (attention guide) | wan22 = symmetric hard pin; LTX = asymmetric (hard start + soft end). This is an architectural difference worth measuring. |
| Heros | 4 distinct, chained: hero_start_1 + 3 hero_ends, with shot N+1 hero_start = byte-copy of shot N hero_end | identical chain, regenerated at 1536×1024 | needed at LTX's higher resolution; same strict-no-add prompt |
| Hero generation | Gemini 3 Pro Image, single-input start + two-input ends, strict prompt v1 | identical recipe, target-size 1536×1024 instead of 832×512 | apples-to-apples |
| Seed | 137 | 137 | identical |
| Other LoRAs | none | none (`--no-camera-lora --no-normals --no-matte`) | wan22 had none, isolate the model swap |

Everything not listed should be unchanged from the parent.

## Inputs

- **Scene**: `scenes/fortress_multi_kf.blend` (symlinked from wan22-blender-bridge), frames 1..250 @ 24 fps. Active camera: `Camera.001` (animated).
- **Shot decomposition** (3 shots × 81 frames at boundaries 1, 81, 161, 241 — boundary frames shared between adjacent shots):
  | shot | source range | num_frames | output @ 16fps |
  |---:|---|---:|---:|
  | 1 | 1..81    | 81 | 5.06 s |
  | 2 | 81..161  | 81 | 5.06 s |
  | 3 | 161..241 | 81 | 5.06 s |
- **Control passes** (per shot):
  - `depth.mp4` — per-frame p2..p85 normalised depth, 16 fps, 1536×1024, 81 frames
  - `hero.png` — Gemini-generated photoreal start frame, 1536×1024
  - `hero_end.png` — Gemini-generated photoreal end frame, 1536×1024
  - `camera.json` — minimal stub (motion_class=static, ignored with `--no-camera-lora`)
- **Hero chain** (4 distinct images, byte-equivalent boundary anchoring):
  ```
  shot_01/hero.png       (single-input Gemini from workbench_0001)
  shot_01/hero_end.png   (two-input Gemini from [workbench_0081, shot_01/hero.png])
  shot_02/hero.png       = literal copy of shot_01/hero_end.png
  shot_02/hero_end.png   (two-input Gemini from [workbench_0161, shot_02/hero.png])
  shot_03/hero.png       = literal copy of shot_02/hero_end.png
  shot_03/hero_end.png   (two-input Gemini from [workbench_0241, shot_03/hero.png])
  ```
- **Prompt** (per shot, identical):
  > Cinematic dolly through an ancient hilltop stone fortress at golden hour, late afternoon. Aged sandstone walls and weathered wooden palisades in warm honey tones. Long soft shadows from a low sun screen-right. Atmospheric haze in distant mountains. 35mm photoreal, fine grain. Smooth steady camera move, no shake. No people, no text.
- **Pipeline**: `ICLoraPipeline` (distilled 22B, IC-LoRA-Union-Control depth conditioning).
- **LoRA stack**: IC-LoRA-Union-Control only. No camera LoRA, no normals, no matte, no detailer.

## Commands

```bash
cd /home/ubuntu/mixar/explore/LTX-2

# 0. setup (one-off): uv sync, download checkpoints
uv sync --frozen
hf download Lightricks/LTX-2.3 ltx-2.3-22b-distilled-1.1.safetensors \
   ltx-2.3-spatial-upscaler-x2-1.1.safetensors --local-dir models/ltx
hf download Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control \
   ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors --local-dir models/loras
hf download google/gemma-3-12b-it-qat-q4_0-unquantized --local-dir models/gemma

# 1. workbench renders @ 1536×1024 for the 4 shot boundaries
for fr in 1 81 161 241; do
  blender --background scenes/fortress_multi_kf.blend \
    --python ../wan22-blender-bridge/scripts/render_hero.py -- \
    --engine workbench --frame $fr --width 1536 --height 1024 \
    --out renders/fortress_multi/workbench/wb_$(printf '%04d' $fr).png
done

# 2. depth render @ 1536×1024 for full range 1..241 (BLENDER_WORKBENCH engine —
#    EEVEE_NEXT in headless mode runs out of memory at this res)
blender --background scenes/fortress_multi_kf.blend \
  --python ../wan22-blender-bridge/scripts/render_depth_sequence.py -- \
  --out-dir renders/fortress_multi/depth_raw_full --raw-exr \
  --engine BLENDER_WORKBENCH \
  --width 1536 --height 1024 --frame-start 1 --frame-end 241

# 3. per-shot depth: symlink EXRs into shot_NN/depth_raw, normalize p2..p85, encode 16 fps mp4
#    (see compute_metrics.py-adjacent loop in process notes)

# 4. 4 chained Gemini calls at 1536×1024, strict prompts (see prompts/{start,end}.txt)
PY=/home/ubuntu/miniconda3/envs/comfyui/bin/python
GEM=../wan22-blender-bridge/scripts/gemini_texture.py
$PY $GEM --in renders/fortress_multi/workbench/wb_0001.png \
    --out renders/fortress_multi/shot_01/hero.png \
    --resolution 2K --aspect-ratio 3:2 --target-size 1536x1024 \
    --prompt "$(cat experiments/014-.../prompts/start.txt)"
# (then 3 two-input end calls, chaining heros — see process notes)

# 5. extend runner.py for hero_end pinning (~10 LOC):
#    - new field hero_end_strength on Shot
#    - _build_images() also pushes ImageConditioningInput(hero_end.png, frame_idx=num_frames-1)
#    - shots.schema.json gains hero_end_strength

# 6. shots.json manifest with 3 shots, all pointing to per-shot dirs

# 7. run LTX
uv run python -m ltx_blender_bridge.runner \
  --manifest renders/fortress_multi/shots.json \
  --no-matte --no-camera-lora --no-normals
```

## Output

| File | Frames | FPS | Duration | Size | Wall-clock |
|---|---:|---:|---:|---:|---:|
| `outputs/shot_01.mp4` | 81 | 16 | 5.06 s | 4.1 MB | ~11.5 min |
| `outputs/shot_02.mp4` | 81 | 16 | 5.06 s | 4.0 MB | ~14.5 min |
| `outputs/shot_03.mp4` | 81 | 16 | 5.06 s | 2.9 MB | ~14.5 min |
| `outputs/final.mp4`   | 241 | 16 | 15.06 s | 16 MB | + ~10 s stitch |

Wall-clock totals: ~40 min for 3 LTX shots. Pipeline-stage compute is ~5 sec per stage; the bulk of wall-clock is **the LTX-22B distilled checkpoint reloading from disk between every component instantiation** (Gemma → image encoder → stage 1 → spatial upsample → stage 2 → VAE decode each load+free 22B weights once). Per-shot disk read is ~50–60 GB; page cache helps marginally because total resident exceeds RAM. This is a known trade-off vs the optional "skip memory cleanup" mode in LTX (not exposed in `runner.py`); promoting that path would 3–5× this runtime.

The runner's hard-coded `subprocess.run(["ffmpeg", ...])` stitch step at `runner.py:341` raised `FileNotFoundError: ffmpeg` because `ffmpeg` is not on `uv run`'s PATH. The 3 per-shot mp4s wrote successfully before the stitch attempt; final stitch was completed manually with PyAV (drop first frame of shots 2 and 3, mirroring wan22's process.md §6 mechanism).

## Observations

### What worked

- **Start+end+depth in a single ICLora call works as advertised**. Runner log confirms `images=2` plus `[IC-LoRA] Added 1 video conditioning(s)` — both heros (frame 0 + frame 80) attached, depth video attached. No new pipeline code needed; only the ~10-line `_build_images` extension + a `hero_end_strength` schema field.
- **Endpoint reproduction is dramatically tighter than wan22/VACE strict-high**, all six endpoints. The hard-pin start (latent replace at `frame_idx=0`) does what it says on the tin (start MAE 3.8–5.4, vs wan22 7.6–8.3). The "soft" end-pin via attention-keyframe (frame_idx=80) turns out to be much firmer than the description suggested (end MAE 6.6–19.4, vs wan22 32.2–37.1).
- **Boundary MAE collapses ~3–5× vs wan22** because shot N's frame 80 and shot N+1's frame 0 both pin to the same Gemini-generated hero (byte-identical chain), and LTX's frame-0 pin is a hard latent replace rather than VACE's mask-attention guide. The "different sampler noise across the cut" effect that wan22 saw is much smaller in LTX.
- **Reused wan22's strict-prompt + 4-call chained Gemini recipe verbatim** at the LTX-typical 1536×1024 / 3:2 resolution. No code changes to `gemini_texture.py`; just `--target-size 1536x1024 --aspect-ratio 3:2 --resolution 2K`. Hero hist-corr drift across the chain (1.00 → 0.58 → 0.45 → 0.49) is comparable to wan22's (1.00 → 0.60 → 0.56 → 0.45) — the chain is the chain, regardless of consumer.
- **LTX coexists with the wan22 ComfyUI server holding ~40 GB GPU**. `gpu_model()` lifecycle freeing each component between stages keeps peak under headroom. First inference is disk-bound (~12 min for shot 1) but subsequent shots are not faster — page cache thrashes because total weights (Gemma 24 GB + LTX 46 GB) exceed available CPU RAM.

### What didn't / surprises

- **Shot 3 end MAE (19.37) is 2–3× higher than shot 1 / shot 2 ends (10.31 / 6.63)**. Same end-pin mechanism, same hero generation, same depth strength, same prompt. The difference is the *depth content* of shot 3 (frames 161..241) — that's the segment of the camera move with the most distinctive geometry change (per wan22 exp-003 process.md §10.4: "shot 2's source frame range traverses a wider camera move giving the depth signal more 'narrative' content"; shot 3 has comparable). When depth pulls hard, the end soft-pin yields a bit. Worth measuring whether `hero_end_strength = 1.5` or `2.0` (over-strength keyframe) tightens this.
- **Stitched-video boundary MAE asymmetry**: cut 1 (frame 80↔81) = 24.55, cut 2 (frame 160↔161) = 10.58. So cut 2 (which was wan22's *worst* boundary at 51.02) is LTX's *cleanest* — and cut 1 is LTX's *worst*. Inverted from wan22. Hypothesis: shot 2's start MAE is the lowest of all three (5.08), so its frame 0 lands very close to hero — but shot 1's end MAE (10.31) is the *first* boundary's other side, which floats further from the same hero. The wan22 strict-high regression at shot 2 (end MAE 37, boundary 2 MAE 31) appears to be *something specific to VACE strict-best/high at that section*, not a structural property of the 3-shot fortress.
- **LTX runner needs `ffmpeg` on PATH for the final stitch**. Trivial bug to file. Not LTX's fault; just `runner.py` assumes PATH inheritance through `uv run`, which is not guaranteed.
- **Shot 1 and shot 2 took 11.5 and 14.5 min wall-clock respectively** — not much speedup from page cache between shots because LTX-22B (46 GB) + Gemma (24 GB) collectively exceed page-cache budget. The model reloads disk-to-GPU every `gpu_model()` rebuild. This dominates wall-clock and is the strongest argument for promoting LTX's "skip memory cleanup" optimization to `runner.py` for production runs.

### Side-by-side vs parent (wan22 exp-003 strict-high)

```
================================================================================
metric                          LTX-014        wan22-003-strict-high   Δ
--------------------------------------------------------------------------------
shot 1 start MAE                   5.41                 8.31           LTX -35 %
shot 1 end MAE                    10.31                32.19           LTX -68 %
shot 2 start MAE                   5.08                 7.58           LTX -33 %
shot 2 end MAE                     6.63                37.13           LTX -82 %
shot 3 start MAE                   3.80                 7.81           LTX -51 %
shot 3 end MAE                    19.37                36.28           LTX -47 %
--------------------------------------------------------------------------------
boundary 1 (raw)                  10.04                34.72           LTX -71 %
boundary 2 (raw)                   6.17                31.77           LTX -81 %
--------------------------------------------------------------------------------
stitched cut 1 (frame 80↔81)      24.55                34.05*          LTX -28 %
stitched cut 2 (frame 160↔161)    10.58                51.02*          LTX -79 %
--------------------------------------------------------------------------------
hero hist corr drift (chain)   1.00→0.58→0.45→0.49  1.00→0.60→0.56→0.45  comparable
--------------------------------------------------------------------------------
output stitched length          15.06 s                15.06 s         identical
output resolution              1536×1024              832×512        LTX 3.7× pixels
wall-clock (3 shots + stitch)   ~40 min                ~13 min        LTX ~3× slower
================================================================================
* wan22 stitched-video boundary numbers are from the v0 baseline run (process.md §7.3);
  strict-high re-run at the same boundary not separately tabulated, but reportedly comparable.
```

Side-by-side panels: `thumbnails/shot_{01,02,03}_compare.png` (LTX top-row, wan22 bottom-row, frames 0/40/80) and `thumbnails/f80_all_shots.png` (frame 80 of all 3 shots, both stacks). Note aspect-ratio differs (LTX 3:2, wan22 1.625:1) — wan22 cells letterboxed in the panels.

## Conclusion

**Promote-candidate.** The start+end+depth mechanism in LTX/`ICLoraPipeline` measurably outperforms wan22/VACE strict-high on every endpoint and boundary metric, often by 3–5×, on byte-equivalent inputs and an identical Gemini hero chain. The hard-start + soft-end asymmetric pinning we worried about up front is a non-issue in practice — the soft end pin is in fact tighter than VACE's hard mask-based end pin on this scene. The boundary regressions wan22 exp-003 flagged (cut 2 at MAE 51, shot 2 end at 77 in strict-best) do not reproduce in LTX.

The remaining cost is wall-clock: ~3× slower than wan22, almost entirely from per-stage 22B-checkpoint reloads. That's a runner-level optimization, not a model-level one — promoting the "skip memory cleanup" path in `runner.py` should close most of the gap.

Recommendation: this is the new multi-shot baseline. Use it for any future fortress-class scene at 1536×1024 with chained Gemini heros. Keep wan22/VACE for cases where wall-clock matters more than endpoint fidelity, or where the start-pin-only ICLora variant is desired.

## Next experiments branching from this

- **015** (highest impact): expose `skip_memory_cleanup` / persistent-pipeline mode in `runner.py`. Expect wall-clock drop from ~40 min → ~10–15 min for 3 shots.
- **016**: `hero_end_strength` sweep at 0.7 / 1.0 / 1.5 / 2.0 — does over-strength end-pinning tighten shot 3's end MAE (the only endpoint above 10) without harming style?
- **017**: 5-shot chain — verify the LTX boundary advantage holds beyond 3 shots, and measure how hero hist-corr drift compounds (does the "third hero" plateau seen here at corr ≈ 0.45–0.49 hold, or collapse at 5+ links?).
- **018**: source-paced version — render depth at 24 fps and run 2 shots that play at native 1× speed; compare vs the 67%-slow-mo this experiment produces.
- **019**: aspect-match variant at 1664×1024 — exact wan22 framing, byte-equivalent hero reuse via 2× upscale, no Blender re-framing. Isolates the effect of the aspect change in 014.
