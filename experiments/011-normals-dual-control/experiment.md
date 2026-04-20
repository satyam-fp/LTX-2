---
id: '011'
title: Normal-map dual control (depth + normals via IC-LoRA-Union)
date: '2026-04-20'
status: completed
parent: '010'
base_recipe: shot_07
tags:
- normals
- dual-control
- ic-lora-union
- superseded-by-012
scene: bedroom
resolution: 1536x1024
seed: 42
rating: 4
promoted_to_baseline: false
---

## Hypothesis

IC-LoRA-Union-Control was trained *jointly* on depth, normals, and canny edges. Right now we only feed it depth. Adding world-space normals as a second `video_conditioning` entry should give the model more information about surface orientation — especially at glancing angles (wall/floor transitions, wardrobe faces, the top-of-bedframe edge). Expected improvements vs shot_07: cleaner surface transitions, less "painted over" feel on flat surfaces, tighter geometric fidelity where depth alone is ambiguous (two surfaces at the same depth but different orientations).

Benefits likely muted until the Blender scene-composition gap is resolved (dollhouse cross-section → interior shot), since the cross-section has lots of unnatural glancing-angle geometry that normals may emphasize in unhelpful ways. Run this experiment *after* the scene rework.

## Changes vs parent (010)

| Axis | Parent (010) | This (011) | Why |
|---|---|---|---|
| video_conditioning | `[(depth.mp4, 1.3)]` | `[(depth.mp4, 1.3), (normal.mp4, 0.8)]` | Stack normals with depth |
| Blender passes | depth, matte | depth, normals, matte | Requires `--render-normals` re-export |
| `--no-normals` flag | on (nothing to stack) | off (default: auto-detect `normal.mp4`) | Enable normals path |
| everything else | — | unchanged | Isolate the normals effect |

## Inputs

- Scene: TBD — ideally after the Blender camera rework into an interior shot
- Control passes: need re-export of `bedroom_shot_07` (or a new shot) with `--render-normals`
- Prompt: same as 007/010
- Seed: 42
- Pipeline: ICLoraPipeline (distilled 22B) + temporal upsampler (from 010)
- LoRA stack: IC-LoRA-Union-Control + IC-LoRA-Detailer@0.7

## Commands

```bash
# Re-export with normals (~11 min at 1536x1024 because we add a fourth pass)
rm -rf renders/bedroom_shot_07
blender --background scenes/bed-room-new-2.blend \
  --python packages/ltx-blender-bridge/src/ltx_blender_bridge/blender_export.py -- \
  --out renders/bedroom_shot_07 \
  --matte-objects Bed,Light_Pendants,Wardrobe,Side_Table_L,Side_Table_R \
  --depth-near 0.3 --depth-far 6.0 \
  --frame-start 1 --frame-end 121 \
  --width 1536 --height 1024 \
  --render-normals
# (Restore shots.json manifest afterward — save a copy before rm -rf.)

# Generate (normals auto-detected from normal.mp4 in the shot dir)
.venv/bin/python -m ltx_blender_bridge.runner \
  --manifest renders/bedroom_shot_07/shots.json \
  --no-matte --no-camera-lora \
  --temporal-upscaler ltx-2.3-temporal-upscaler-x2-1.0.safetensors
```

## Output

- File: `renders/bedroom_shot_07/out_011/bedroom_shot_07.mp4` (attached at `outputs/video.mp4`)
- Resolution: 1536×1024
- Duration: 5.02s (241 frames @ 48fps — temporal upscale on from 010)
- Size: 3.9 MB (vs 5.3 MB for 010 — lower bitrate, h264 found more redundancy possibly because normals reduced invention → more temporal coherence → easier to compress)
- Wall time: ~115s (vs ~95s for 010 — +20s from encoding 2 control videos vs 1)

Pipeline summary line from the run log:
`1536x1024@24fps, 121 frames, seed=42, motion=dolly_out, depth_strength=1.3, normals=on@0.8, matte_mask=off, images=1, temporal_upscale=on → 241f@48fps`

## Observations

### What worked
- [x] Pipeline ran cleanly end-to-end. Normals auto-detected from `normal.mp4` in the shot dir; both signals encoded and stacked as `video_conditioning` entries.
- [x] `ShaderNodeVectorMath` in the compositor correctly remapped world-space normals [-1,1] → [0,1] RGB. `normal.mp4` per-channel means centered near 128 (0.5 in [0,1]) with per-frame variation (12–47 std), indicating the camera rotation produces visibly varying normals as expected.
- [x] Stage-1 denoising was ~20% slower (1.22 s/it vs 1.0 s/it for 010) — expected since 2 control videos get encoded vs 1.
- [x] Output file size dropped from 5.3 MB to 3.9 MB — circumstantial but suggests tighter temporal coherence (less frame-to-frame invention).

### What didn't / surprises
- [x] (Pending user eyeball) Is the surface fidelity visibly better — wall/floor seam, wardrobe face, bed edges?
- [x] **Scene-composition caveat still applies**: the bedroom.blend is a dollhouse cross-section, so any surface-orientation benefit is partly obscured by unnatural glancing-angle geometry. Full payoff expected only after the scene is re-authored into an interior shot.
- [ ] **Format-mismatch unknown**: world-space normals mapped [-1,1] → [0,1] RGB is our first guess. If adherence is *worse* than 010, the normal format is likely wrong (could be screen-space, or different axis convention). Lever to try: switch to camera-space normals via a Blender Normal Map node in the compositor.

### Side-by-side vs parent (010)
- [ ] Open `experiments/011-.../outputs/video.mp4` vs `experiments/010-.../outputs/video.mp4` in a player, scrub side-by-side at the same timestamp. Same seed, same everything *except* normals stacked into the control.
- [ ] Thumbnails for quick at-a-glance: `experiments/011-.../thumbnails/video_f{1,2}.jpg` vs `experiments/010-.../thumbnails/video_f{1,2}.jpg`.

## Conclusion

Pending user rating. Three possible outcomes:
- **Better** (normals help) → keep normals on by default, promote to baseline.
- **Neutral** (no visible change) → normals may be overwhelmed by depth in this scene; keep off until scene composition is fixed.
- **Worse** (artifacts/drift) → normal format may be wrong, try camera-space instead of world-space.

## Next experiments branching from this

- 012: Re-run 011 on the fixed (interior-view) Blender scene — the real test of whether dual control actually helps.
- 013: `normal_strength` sweep (0.4, 0.6, 0.8, 1.0) to find the Pareto point between depth-only and depth+normals.
