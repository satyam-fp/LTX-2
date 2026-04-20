---
id: '010'
title: Temporal upscaler — 24fps → 48fps
date: '2026-04-20'
status: completed
parent: '007'
base_recipe: shot_07
tags:
- temporal-upscaler
- 48fps
- motion
- abandoned
scene: bedroom
resolution: 1536x1024
seed: 42
rating: 3
promoted_to_baseline: false
---

## Hypothesis

LTX-2 generates at 24fps, which has a subtly staircase-y feel for cinematic content. The released `ltx-2.3-temporal-upscaler-x2-1.0.safetensors` is a latent-space 2× temporal upscaler that doubles the frame count in latent space before VAE decode. When paired with a doubled encode fps, the clip stays the same duration but motion becomes buttery-smooth. Expected to be the single biggest visible "pro" upgrade per hour of implementation — and entirely independent of the Blender scene composition, so it's worth validating even while the scene gets fixed.

## Changes vs parent (007)

| Axis | Parent (007) | This (010) | Why |
|---|---|---|---|
| temporal upscaling | none | 2× in latent space via `VideoUpsampler` with temporal weights | Smoother motion |
| output frame count | 121 | 241 (= 2N−1) | Latent upsampler doubles, drops first frame |
| output fps | 24 | 48 | Preserves clip duration |
| everything else | — | unchanged | Isolate the temporal-upscale effect |

## Inputs

- Scene: `scenes/bed-room-new-2.blend` (unchanged — still the dollhouse cross-section scene; see the Blender-scene-composition gap noted in `docs/overview.md`)
- Control passes: `renders/bedroom_shot_07/{depth.mp4, matte.mp4, camera.json, hero.png}` — unchanged from 007
- Prompt: same as 007, from `renders/bedroom_shot_07/shots.json` shot[0].prompt
- Seed: 42
- Pipeline: ICLoraPipeline (distilled 22B) + temporal upsampler wrapping `pipeline.video_decoder`
- LoRA stack: IC-LoRA-Union-Control + IC-LoRA-Detailer@0.7
- New runner flag: `--temporal-upscaler ltx-2.3-temporal-upscaler-x2-1.0.safetensors`

## Commands

```bash
# Download weights (one-time)
hf download Lightricks/LTX-2.3 ltx-2.3-temporal-upscaler-x2-1.0.safetensors --local-dir models/ltx

# Generate
.venv/bin/python -m ltx_blender_bridge.runner \
  --manifest renders/bedroom_shot_07/shots.json \
  --no-matte --no-camera-lora --no-normals \
  --temporal-upscaler ltx-2.3-temporal-upscaler-x2-1.0.safetensors
```

## Output

- File: `renders/bedroom_shot_07/out_v2/bedroom_shot_07.mp4` (attached to `outputs/video.mp4`)
- Resolution: 1536×1024
- Duration: 5.02s (**241 frames @ 48fps**)
- Size: 5.3 MB (vs ~3.2 MB for 121-frame @ 24fps parent — bitrate stays constant, total bits scale with frame count)
- Wall time: ~95s (vs ~80s for parent — stage 1/2 unchanged; added ~15s for temporal upsample + double-sized VAE decode)

## Observations

### What worked
- [x] Temporal upsampler integrated cleanly by wrapping `pipeline.video_decoder` with `_TemporalUpsamplingDecoder`. No changes to `ICLoraPipeline` itself.
- [x] VAE decode produces 6 chunks (vs 3 for parent), confirming frame count doubled correctly: 121 → 241 in pixel space.
- [x] Duration preserved at 5.02s (within rounding).

### What didn't / surprises
- [ ] (Pending user eyeball) Is motion actually visibly smoother?
- [ ] (Pending) Does the temporal upsample introduce any artifacts (ghosting, interpolation errors)?

### Side-by-side vs parent
- [ ] `experiments/010-.../thumbnails/video_f{1,2}.jpg` show keyframes from the 48fps output; compare to the 24fps parent by opening both mp4s in a player and scrubbing slowly frame-by-frame. Smoothness difference is easier to judge during slow playback.

## Conclusion

**Rejected (2026-04-20, rating 3).** The 010 → baseline promotion was premature: we had no clean A-vs-C comparison at the time (only 007 from memory, which uses a different code path). The 012 ablation isolated the effect of the temporal upscaler alone and the user's verdict was clear: C (temporal only) and D (temporal + normals) both look noticeably worse than A (baseline) and B (normals only) at 24fps. The 2× latent-time upsample, when applied after an IC-LoRA-Union + Detailer LoRA stacked latent, produces softer / artifact-prone interpolated frames.

Action: un-promoted from baseline. `--temporal-upscaler` flag stays in the runner (it's still a supported weights path) but is **off by default** and not part of the current baseline recipe. If we want smoother motion later, revisit via RIFE or FILM frame-interpolation *post*-processing, applied to the decoded video rather than the latent.

## Next experiments branching from this

- 011: normal-map dual control — the other improvement we just wired up; awaiting a re-export with `--render-normals` once the Blender scene composition is fixed.
- 012: temporal upscaler + fixed Blender scene (after scene re-authoring) — full stack with the latest baseline.
