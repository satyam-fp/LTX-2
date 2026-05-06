---
id: '016'
title: '5-shot fortress — validator audit, scope pivot, 5-style end-to-end render'
date: '2026-05-04'
status: completed
parent: '015'
base_recipe: ltx-strict-high
tags: [fortress, multi-shot, 5-shot, validator-blind-spot, scope-pivot, 5-style-batch, presentation-grid, ltx, ic-lora-union]
scene: fortress_multi_5shot
resolution: 1536x1024
seed: 137
rating: 8
promoted_to_baseline: false
---

## Hypothesis

End-to-end test of every change made since exp-015. Same blend, same workbenches, same depth, same prompts (first-attempt), same LTX config, same seed — only the **hero generation pipeline differs**:

1. **3-detector validation** (added after exp-015 user observations on shot 1 hero_end palette drift and shot 5 hero_end workbench misalignment): pair_MAE + edge_corr vs workbench + hist_corr/L_drift between consecutive heros. Catches three independent failure modes that the original single-detector validator missed.
2. **Retry escalation** (`--max-retries 3`): on attempts ≥ 2, swap to a more aggressive prompt that explicitly names the failure mode + add a Canny edge map of the workbench as an additional IMAGE input with explicit "do not reproduce line-art" instruction.
3. **Accept + escalate**: any shot that stays BROKEN through all retries gets logged to `WARNINGS.md` with metrics + suggested human action.
4. **Scene-specific retry prompts** (fortress-tuned): the bundled retry prompts in the tool are generic; for this run we wrote `end_retry.txt` and `end_2style_retry.txt` that include fortress-specific palette/lighting language.

**Predictions**:
- Shot 5 hero_end (which had `edge_corr=0.066` in exp-015 — Gemini ignored wb_0401 and reproduced wb_0321 instead) should clear via the Canny escalation. Smoke test against the same boundary lifted edge_corr from 0.066 → 0.157.
- Shot 1 hero_end (which had `hist_corr=0.6275, L_drift=+22.37` in exp-015 — palette jumped abruptly) should produce a more palette-consistent end hero on first try; Gemini's run-to-run variance might also self-correct without escalation.
- Shots 2/3/4 should be stable (already OK in exp-015).
- Downstream LTX shots: shot 5 should now have proper geometric alignment with wb_0401 (the visible "shot 5 doesn't align" issue resolves). Shot 1 may have less palette drift at the cut to shot 2.

This run will tell us whether the validator+escalation pipeline produces *visibly better* output, not just *better metrics*.

## Changes vs parent (015)

| Axis | Parent (015) | This (016) | Why |
|---|---|---|---|
| Scene / blend | fortress_multi_5shot.blend | identical | Reuse for clean comparison |
| Workbenches | renders/fortress_multi_5shot/workbench/* | identical | Reuse |
| Depth | renders/fortress_multi_5shot/shot_NN/depth.mp4 | identical (symlinked into v2 dirs) | Reuse |
| Camera.json | identical | identical | Reuse |
| Prompts (first-attempt) | start.txt + end.txt + end_2style.txt | identical (copied from 015) | Reuse |
| Prompts (retry attempts ≥ 2) | n/a (no retry escalation in 015) | **fortress-specific end_retry.txt + end_2style_retry.txt** | NEW |
| Hero validation | pair_MAE only | **3-detector (pair_MAE + edge_corr + hist_corr/L_drift)** | NEW — see exp-015 user observations |
| Retry behaviour | n/a | **--max-retries 3, with Canny + escalated prompt on attempts ≥ 2** | NEW |
| Persistent-failure handling | none (silently accepted) | **WARNINGS.md written if any shot stays BROKEN** | NEW |
| LTX seed | 137 | 137 | unchanged |
| LTX config | depth=1.0, hero_strength=1.0, hero_end_strength=1.0, no matte/normals/camera-LoRA | identical | unchanged |

Everything else not listed is unchanged from 015.

## Inputs

- **Scene**: `scenes/fortress_multi_5shot.blend` (1.22 GB; same as 015)
- **Workbench renders**: 6 boundary frames at 1, 81, 161, 241, 321, 401 (1536×1024) — re-used from 015
- **Depth video**: 5 per-shot mp4s — re-used from 015 (symlinked into v2 shot dirs)
- **Heros**: regenerated via `ltx-blender-hero-chain --max-retries 3` with scene-specific retry prompts
- **Prompt** (LTX): identical to 015
- **Pipeline**: `ICLoraPipeline` (distilled 22B), IC-LoRA-Union-Control depth conditioning

## Commands

```bash
cd /home/ubuntu/mixar/explore/LTX-2

# 1. Hero chain — new validators + retry escalation enabled
uv run ltx-blender-hero-chain \
  --workbenches renders/fortress_multi_5shot/workbench/wb_0001.png,...,wb_0401.png \
  --output-root renders/fortress_multi_5shot_v2 \
  --target-size 1536x1024 \
  --start-prompt @experiments/016-.../prompts/start.txt \
  --end-prompt @experiments/016-.../prompts/end.txt \
  --end-2style-prompt @experiments/016-.../prompts/end_2style.txt \
  --end-retry-prompt @experiments/016-.../prompts/end_retry.txt \
  --end-2style-retry-prompt @experiments/016-.../prompts/end_2style_retry.txt \
  --max-retries 3

# 2. Symlink depth + camera into v2 shot dirs (Python loop)

# 3. Build shots.json pointing at v2 shot dirs

# 4. Run LTX
uv run ltx-blender-run \
  --manifest renders/fortress_multi_5shot_v2/shots.json \
  --no-matte --no-camera-lora --no-normals

# 5. PyAV stitch (drop first frame of shots 2-5)

# 6. Diagnostics + writeup
```

## Output

(filled in post-run)

## Observations

(filled in post-run)

### Hero chain — retry trace (FINAL)

```
                first-attempt result                       final result (after retries)
shot   attempts pair_MAE  edge_wb  hist_pal  L_drift  →   pair_MAE  edge_wb  hist_pal  L_drift  status
01        2    47.78     0.336    0.2599   +15.58       55.65     0.276    0.6885    -1.65    OK ✓
02        4    ???       ???      ???      ???          51.04     0.187    0.6225    +3.98    BROKEN palette_hist
03        ?    ???       ???      ???      ???          29.06     0.109    0.8987    -0.76    WEAK pair_weak
04        4    (multiple retries; BROKEN_ACCEPTED)        4.87     0.129    0.9972    +0.07    BROKEN pair_mae
05        4    (multiple retries; BROKEN_ACCEPTED)        4.92     0.074    0.9938    -0.11    BROKEN pair_mae,edge_corr
```

**Headline outcome — validators caught everything, escalation fixed shot 1, hit fixed points on shots 4 and 5.**

- **Shot 1 (the user-observed palette drift in exp-015) — FIXED.** First attempt produced exactly the same palette break the user flagged in exp-015 (hist_pal=0.26, L_drift=+15.58). The validator caught it. Retry with Canny + escalated prompt brought it to hist_pal=0.69 / L_drift=-1.65 — fully OK. The shot 1 cut to shot 2 in 016 should be visibly cleaner than 015.
- **Shot 2 — borderline palette continuity.** Pair, edge OK; hist_pal landed at 0.62 (just under the 0.65 threshold). 4 attempts couldn't lift it. May still produce an acceptable LTX shot — borderline-weak palette doesn't typically cause LTX motion artifacts.
- **Shot 3 — WEAK pair_mae** (29.06, just under the 30 healthy threshold). Edge_corr just at threshold (0.109). No retries triggered (WEAK doesn't escalate). LTX will likely produce a clean shot.
- **Shot 4 — pair_mae fixed point.** Across 4 attempts pair_MAE stayed at 4.87, 5.83, 8.18 — Gemini cannot generate a meaningfully different end hero. Edge_wb and palette continuity OK. The downstream LTX shot will have hero_start ≈ hero_end → effectively a near-static frame at both ends, which the soft end-pin will treat as "minimal motion".
- **Shot 5 — edge_corr fixed point.** edge_wb stuck at 0.07-0.06 across 4 attempts (vs 0.157 in the 1-shot smoke test). The 5-shot chain context made escalation harder than the smoke test predicted: when IMAGE 3 = `hero_start_1` is also similar to IMAGE 2 (because the chain looped back), the contrast that breaks the fixed point in a 1-shot test isn't there.

**Validation outcome**: 3 of 5 shots stayed BROKEN through retries. WARNINGS.md correctly written. The user now has explicit, actionable feedback per shot — the system fails *loudly* rather than silently like exp-015's pipeline did.

**Insight worth noting**: the 1-shot smoke test on the same boundary (wb_0321 → wb_0401) lifted edge_corr from 0.066 → 0.157. In a chain the same boundary stayed at 0.066-0.075. The escalation's effectiveness *depends on chain context* — IMAGE 3 = `hero_start_1` becomes a weak disambiguator when the chain has looped back near origin. Future improvement: pick IMAGE 3 dynamically (most-different prior hero by hist_corr or workbench-distance), not a fixed slot.

### Visual audit — validator blind-spot finding

User stopped the LTX run after the v2 hero chain finished and asked for a visual audit. The validators had passed/labeled-WEAK on shots that **visually do not reproduce their workbench framing at all**. Audit findings:

- **shot_01 hero_end** — wb_0081 shows the temple entrance INSIDE an enclosed structure (continuous wall extending past the frame on both sides). Hero opened the right side to mountains/sky → free-standing outdoor temple. Validator passed because edge_corr=0.276 measured "fortress-like edges in similar spatial distributions", missing the architectural-context loss.
- **shot_03 hero_end** — wb_0241 is a close-up looking down at a flat-roofed boxy building cluster on a rocky outcrop. Hero collapsed to the establishing wide overview shot (essentially identical to hero_start_1). Validator labeled WEAK (edge_corr 0.109) — *just at* the BROKEN threshold (0.10), no retry.
- **shot_04 hero_end** — wb_0321 is a side view: cluster left + rocky outcrop right. Hero collapsed to the same establishing overview. Validator BROKEN (pair_MAE=4.87) but 4 retries couldn't break the attractor.
- **shot_05 hero_end** — wb_0401 is a high-angle looking down at the courtyard. Same collapse to establishing overview. BROKEN (pair_MAE=4.92, edge_corr=0.074), 4 retries stuck.

**Root cause**: Gemini has a strong attractor for "ancient hilltop stone fortress at golden hour with mountains" — exactly the LTX-prompt-derived language we put in the hero generation prompts. When the workbench shows something that doesn't match this archetype (close-up, interior, high-angle), Gemini falls back to the archetype. The 3-detector validator measures global statistical proxies (Sobel edge correlation, RGB hist correlation, mean luminance) that **cannot tell viewpoint from style** — two images of "fortress with tower and courtyard and mountains" score similarly regardless of camera position.

**Validators measure proxies. Users judge on actual scene composition. Those don't align on this scene.**

## Scope pivot (mid-experiment)

After the validator-blind-spot finding, the user revised scope:

> "Experiment 016 no longer generates its own textured image using current image generation flow. The current repository is only responsible for per-shot video generation."

The bridge-built hero-chain flow (`ltx-blender-hero-chain` + 3-detector validation + Canny escalation) was demoted to **fallback** status. Hero generation moved fully out of the LTX-2 repo and into the user's external pipeline. The LTX-2 repo's job is now narrowed to: ingest `(heros, depth, camera)` → produce per-shot LTX videos + stitched final.

User then provided 5 alternative hero sets via a separate texturing pipeline (`renders/batch-v3-iter-{2,5,6,7,8}/`), each containing 6 textured heros (one per workbench frame) at a different aesthetic:

| iter | source prompt | aesthetic |
|---|---|---|
| 2 | "animated, painterly, warm sunset golden-hour lighting" | painterly brushwork, warm honey-amber |
| 5 | "cyberpunk, futuristic" | neon teal/magenta, night, holographic |
| 6 | "Procedural Topology & Wireframe" | dark bg, glowing cyan mesh edges |
| 7 | "High Fantasy & Ethereal Marble" | pale blue-silver, ruins, ethereal glow |
| 8 | "Oil Painting" | naturalistic painting, brushwork, soft daylight |

`prepare_iters.py` resizes each iter's heros to 1536×1024, lays them into per-shot dirs (with byte-equivalent boundary chaining), symlinks `depth.mp4` + `camera.json` from the original 5-shot scene, and emits one `shots.json` per iter. `iter_prompts.json` holds the LTX text prompts tuned per aesthetic (sandstone palette stripped for non-warm iters, replaced with iter-appropriate language).

## Output (final, post-pivot)

| iter | LTX wall-clock | stitch | total | final.mp4 |
|---|---:|---:|---:|---:|
| 2 | ~01:07:00 | ~5 s | ~01:07 | 21 MB |
| 5 | 01:06:02 | 9 s | 01:06:11 | 31 MB |
| 6 | 01:06:26 | 9 s | 01:06:35 | 60 MB |
| 7 | 01:06:07 | 9 s | 01:06:16 | 30 MB |
| 8 | 01:06:55 | 9 s | 01:07:04 | 30 MB |
| **all 5** | **~5h32m total** | | | |

Each `final.mp4` = 401 frames @ 16fps = 25.06 s @ 1536×1024.

**Presentation deliverable**: 2×3 grid (`outputs_iter_grid_2x3.mp4`, 2880×1280, 25.06 s, 66 MB) — top-left cell = depth track, remaining 5 cells = each iter's stitched output running in sync, labels per cell. Built via `build_grid.py` (PIL-rendered RGBA label overlay → ffmpeg `xstack` + `overlay`, sidesteps the bundled-ffmpeg `drawtext` filter).

## Observations (post-pivot)

### What worked

- **Iter timing was extremely consistent** (5 iters × ~67 min, σ ≈ 30 s). The runner's per-shot wall-clock is dominated by per-stage 22B-checkpoint reloads from disk; payload variation across styles doesn't affect wall-clock.
- **External hero source decouples the LTX repo's responsibilities cleanly**. The hero generation problem is fundamentally a VLM/prompt-engineering problem; isolating it from the video-gen pipeline lets each system improve independently.
- **`prepare_iters.py` + `stitch_iter.py` make multi-style experiments cheap to set up** — given a directory of styled heros per workbench, a new iter is a 30-line config change away from a complete LTX run.
- **2×3 grid renders in ~30 s** (after depth concat) and reads at-a-glance which styles preserved geometry vs which let LTX drift. Wireframe (iter-6) preserves the depth track most faithfully because the aesthetic *is* depth-edge-driven; oil/painterly preserve well because their hero compositions matched the workbench faithfully; cyberpunk/marble take more creative liberties (LTX's prior pulls harder).

### What didn't / surprises

- **The validator work from earlier this session, while honest engineering, did not catch the actual visual failures of the bridge-built hero chain**. Three statistical detectors with calibrated thresholds passed shots that were visibly broken. Honest post-mortem: optimizing for what we can measure (Sobel edge corr) when the user judges on what we can't measure (scene composition / camera viewpoint) is a structural mistake. Future fix path: VLM-as-judge replaces statistical validators.
- **The runner's `ffmpeg`-on-PATH bug bit again** at the stitch step on iter-2. With `set -euo pipefail`, the failure killed the whole script before iter-5..8 could start. Fix: wrap the LTX call in `{ ... } || true` and verify all 5 shot mp4s exist before stitching with PyAV. Both `run_iters.sh` and the `prepare_iters.py` template now include this resilience pattern.
- **iter-6's final.mp4 is 60 MB** vs ~30 MB for the others. The high-frequency wireframe edges defeat H.264's redundancy assumptions; bitrate spikes to encode the bright-line pattern accurately.

## Conclusion

**Experiment yielded the deliverable** (a 25-second cinematic, 5 styles, automated end-to-end) and a clean scope decision (LTX-2 repo = video-gen only; hero generation external).

**Negative result on the validator work**: the 3-detector + retry-escalation system caught some failures (correctly flagged shots 4-5 BROKEN), but the most important class of failure — Gemini's attractor toward the establishing-shot archetype when the workbench shows something else — slipped through because no proxy metric we used could distinguish viewpoint from style. This is documented in memory for future iterations.

**Net state**: the LTX-2 video-gen path (per-shot ICLora with start+end+depth pinning, byte-equivalent boundary chaining, multi-iter prep, PyAV stitch) is production-ready for any external hero source. 25 LTX shots ran without intervention once the script-resilience fix was in place.

Rated 8/10 for the deliverable and the scope clarity. The validator work yielded learning (not a winning system) but the post-mortem is itself useful — saved as memory.

## Files produced

- `prepare_iters.py` — per-iter ingestion (resize heros 1264×843 → 1536×1024, lay into shot dirs, write `shots.json`)
- `iter_prompts.json` — LTX text prompts per iter (source of truth; re-run `prepare_iters.py` to push edits to manifests)
- `stitch_iter.py` — PyAV stitch (drop first frame of shots 2-5)
- `run_iters.sh` / `run_iters_resume.sh` — end-to-end driver with per-iter timing + ffmpeg-stitch-failure resilience
- `build_grid.py` — concat depth + xstack + label overlay
- `timing.txt` — per-iter wall-clock log
- `logs/ltx_iter_*.log` — full LTX per-shot logs (gitignored, kept locally)
- `thumbnails/grid_2x3_preview.jpg` — single-frame preview of the grid output
- `twitter_caption.md` — caption options for the presentation video

## Next experiments branching from this

- **017** (highest impact): VLM-as-judge replacing the statistical validators. Send `(workbench, hero)` to a VLM with a focused "does the hero reproduce the workbench's camera viewpoint, structures visible, framing?" prompt. Threshold ~7/10. ~$0.01/call. Real semantic check; addresses the exp-016 validator blind-spot directly.
- **018**: Strip the prompt attractor from the hero recipe. The recipe-attached fortress-establishing-shot language ("ancient hilltop stone fortress at golden hour with mountains") biases Gemini toward the establishing shot. Rewrite the hero prompts to be positionally neutral and explicitly enumerate possible viewpoints (close-up / interior / high-angle / etc). Cheaper than VLM-as-judge; partially mitigates the attractor.
- **019**: Switch geometry-locked heros to a depth-conditioned ControlNet/SD pipeline. Trades style continuity for hard geometric reproduction. Bigger lift but addresses the root cause (Gemini's image-to-image is too loose).
- **020**: Generalize `prepare_iters.py` into an `ltx-blender-prep` CLI that takes any external hero directory + frame schedule + depth source. Removes fortress hardcoding; makes the new scope reusable across scenes.
- **021**: Fix the runner's `ffmpeg`-on-PATH bug + bake stitch into the runner so users get `final.mp4` straight out of `ltx-blender-run`.
