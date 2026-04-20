---
id: '012'
title: 'Ablation: temporal × normals (2×2 factorial)'
date: '2026-04-20'
status: completed
parent: '007'
base_recipe: shot_07
tags:
- ablation
- temporal-upscaler
- normals
- factorial
- temporal-rejected
scene: bedroom
resolution: 1536x1024
seed: 42
rating: 7
promoted_to_baseline: false
---

## Hypothesis

Experiments 010 (temporal upscaler) and 011 (temporal + normals) established that each lever seems to help, but we never isolated the individual effect of each vs both-off. Run a clean 2×2 factorial:

|  | normals OFF | normals ON |
|---|---|---|
| **temporal OFF** | A (pure baseline) | B (normals only) |
| **temporal ON** | C (temporal only) | D (both) |

Same shot_07 inputs (post-normal-export bedroom), same seed, same prompt, same LoRA stack, same everything except the two flags. Once we see A/B/C/D side-by-side we can answer:
- Does temporal alone help? → compare C vs A
- Does normals alone help? → compare B vs A
- Are they additive (does D beat both B and C)? → compare D vs B and D vs C

## Changes vs parent (007)

| Scenario | temporal | normals | Flag delta vs 007 |
|---|---|---|---|
| A (baseline)              | off | off | `--no-normals` |
| B (+normals)              | off | on  | (nothing — normals auto-detected from `normal.mp4`) |
| C (+temporal)             | on  | off | `--no-normals --temporal-upscaler ltx-2.3-temporal-upscaler-x2-1.0.safetensors` |
| D (+temporal +normals)    | on  | on  | `--temporal-upscaler ltx-2.3-temporal-upscaler-x2-1.0.safetensors` |

## Inputs

- Scene: `scenes/bed-room-new-2.blend` (same dollhouse cross-section — scene-composition gap still applies)
- Control passes: `renders/bedroom_shot_07/` — re-exported with `--render-normals` for this ablation (4-pass export: depth + normal + matte + beauty)
- Prompt: from `renders/bedroom_shot_07/shots.json` shot[0].prompt (enriched 200-word bedroom/golden-hour description)
- Seed: 42 for all 4 scenarios
- Pipeline: ICLoraPipeline (distilled 22B)
- LoRA stack: IC-LoRA-Union-Control + IC-LoRA-Detailer@0.7

## Commands

```bash
# All 4 scenarios via the included driver:
bash /tmp/ablation_run.sh

# Or individually:
# Scenario A — baseline
.venv/bin/python -m ltx_blender_bridge.runner \
  --manifest renders/bedroom_shot_07/shots.json \
  --no-matte --no-camera-lora --no-normals

# Scenario B — baseline + normals
.venv/bin/python -m ltx_blender_bridge.runner \
  --manifest renders/bedroom_shot_07/shots.json \
  --no-matte --no-camera-lora

# Scenario C — baseline + temporal
.venv/bin/python -m ltx_blender_bridge.runner \
  --manifest renders/bedroom_shot_07/shots.json \
  --no-matte --no-camera-lora --no-normals \
  --temporal-upscaler ltx-2.3-temporal-upscaler-x2-1.0.safetensors

# Scenario D — baseline + temporal + normals
.venv/bin/python -m ltx_blender_bridge.runner \
  --manifest renders/bedroom_shot_07/shots.json \
  --no-matte --no-camera-lora \
  --temporal-upscaler ltx-2.3-temporal-upscaler-x2-1.0.safetensors
```

## Output

All at 1536×1024, seed 42. Files: `outputs/video_{A,B,C,D}.mp4`; thumbnails at `thumbnails/video_{A,B,C,D}_f{1,2,3}.jpg`.

| Scenario | Label | Frames @ fps | Duration | Size | Wall time |
|---|---|---|---|---|---|
| A | baseline                   | 121 @ 24fps | 5.04s | 3.22 MB | 49.5s |
| B | baseline + normals         | 121 @ 24fps | 5.04s | 2.64 MB | 52.0s |
| C | baseline + temporal        | 241 @ 48fps | 5.02s | 5.28 MB | 62.5s |
| D | baseline + temporal + normals | 241 @ 48fps | 5.02s | 3.88 MB | 64.7s |

## Observations

### What worked (from the data alone; user eyeball pending)
- [x] All 4 scenarios ran cleanly with the same inputs.
- [x] **Temporal upscale cost**: +13s wall (A→C, B→D). Consistent with prior 010 result. Produces 241 frames vs 121 at the same duration.
- [x] **Normals cost**: +2.5s wall (A→B, C→D). Consistent with encoding 1 extra control video.
- [x] **Normals REDUCE h264 file size** at the same bitrate settings: A→B loses 18% (3.22 → 2.64 MB), C→D loses 27% (5.28 → 3.88 MB). This is circumstantial evidence for tighter temporal coherence / less frame-to-frame invention — the encoder finds more redundancy when normals guide surface consistency.
- [x] **Temporal ≈ doubles file size** as expected (2× frame count at roughly the same per-frame cost).

### What to judge by eye
- [ ] **C vs A**: motion smoothness only. Geometry/style should be identical frame-by-frame; the difference is interpolated in-between frames. Scrub slowly frame-by-frame to see.
- [ ] **B vs A**: surface orientation — wardrobe face shading, wall/floor seam, bed edges. Look for tighter surface definition vs baseline.
- [ ] **D vs B**: does temporal add motion smoothness on top of normals' surface improvements?
- [ ] **D vs C**: does normals add surface improvement on top of temporal's motion smoothness?
- [ ] **D vs A**: the full stack vs pure baseline — cumulative effect of both levers.

### Side-by-side workflow
- `experiments/012-.../outputs/video_{A,B,C,D}.mp4` — play all four in a video player (VLC, mpv, ffplay).
- Thumbnails at `thumbnails/video_{A,B,C,D}_f{1,2,3}.jpg` — quick at-a-glance frame 1 / middle / last for each scenario.

### Caveats
- [x] **Scene-composition gap still applies**: the Blender scene is a dollhouse cross-section, not an interior bedroom shot. Normals' benefit is expected to be muted here; full payoff after scene rework.
- [x] **Normal format is our first guess** (world-space mapped [-1,1] → [0,1] RGB). If B looks worse than A instead of better, the convention is likely wrong.

## Conclusion

**User verdict (2026-04-20): A and B look good; C and D don't.**

So the **temporal upscaler is degrading quality** on this pipeline, not improving it as we thought from 010. 010's promotion was a false positive (we didn't have a clean A-vs-C comparison at that point; we only had 007 from memory). Ablation shows: the 2× latent-time upsampler, when applied after IC-LoRA-Union + Detailer LoRA stacks, produces softer / artifact-prone interpolated frames.

Outcome:
- **Abandon `--temporal-upscaler`** on this recipe. Revisit only if we try RIFE/FILM post-process (external frame interpolation) as an alternative.
- **A and B both acceptable.** Need the user to pick between them to set the new baseline. Open question: does normals@0.8 help, hurt, or look indistinguishable vs baseline at 24fps?
- 010 un-promoted from baseline; rating 3. 011 rating 4 (superseded by this ablation).

## Next experiments branching from this

- 013: `normal_strength` sweep (0.4, 0.6, 0.8, 1.0, 1.2) if 012 shows normals directionally help.
- 014: Re-run 012 on a re-authored interior Blender scene (the real test of normals).
- 015: Camera-space normals (via Blender Normal Map node) if world-space didn't help.
