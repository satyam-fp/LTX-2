# Improvement roadmap for 3D-guided video generation

Captured after the shot_07 baseline (1536×1024, depth_strength 1.3, detailer@0.7, seed 42, `--no-matte --no-camera-lora`).
Use this as a menu when picking the next experiment.

---

## Current baseline, for reference

- Scene: `scenes/bed-room-new-2.blend`, frames 1–121 (5.04s @ 24fps), camera motion class `dolly_out`.
- Export: `blender_export.py` with `--depth-near 0.3 --depth-far 6.0 --width 1536 --height 1024`.
- Run: `ltx-blender-run --manifest renders/bedroom_shot_07/shots.json --no-matte --no-camera-lora`.
- Weights: distilled 22B checkpoint, x2 spatial upscaler, Gemma-3-12B, IC-LoRA-Union-Control, IC-LoRA-Detailer (19B on 22B base — untested whether it helps).
- Typical wall time on RTX PRO 6000: ~80s per 5s clip at 1536×1024.

---

## Axis 1 — Control-signal fidelity (what Blender feeds LTX-2)

| Lever | Impact | Effort | What it does | How to test it helped |
|---|---|---|---|---|
| Add **normal-map pass** from Blender as a second Union-Control input | HIGH | ~1hr | Union-Control was trained on depth + canny + normals *jointly*. Stacking normals alongside depth gives the model sharper surface orientation info at glancing angles. Expected benefit: cleaner wall/floor transitions, less surface confusion on the wardrobe. | Compare same prompt w/ depth-only vs depth+normals at the same seed. Look at wall-floor seam and wardrobe face. |
| **Raised-floor matte** (background=0.7, subjects=1.0 — not the 0/1 setup we tried) | MED | ~30m | Currently the matte suppresses background to 0 attention, which is why we have to run `--no-matte`. A raised-floor variant applies extra emphasis to subjects while preserving background coherence. Requires a one-liner tweak in `_load_mask_video` or a new `--matte-floor` CLI arg. | A/B the seam between bed and wardrobe — should stay cleaner with raised-floor matte on. |
| Higher-bit-depth depth encode (`yuv420p10le` or ProRes 4444) | LOW-MED | ~15m | Current `yuv420p` 8-bit depth throws away precision in depth gradients; we saw this show up as "staircase" banding in smooth distance falloffs. | Visual compare a gradient region (far wall) between 8-bit and 10-bit depth runs. |
| **Cycles-render the hero.png** at 256 samples (instead of EEVEE 32-sample preview) | MED | ~20m | `hero.png` is the first-frame anchor driving style. EEVEE 32-sample is rough; a Cycles 256-sample render gives a much richer starting anchor. Render only frame 1 so it's cheap (~1-2min for one Cycles frame). | First-frame style fidelity of the output should be noticeably tighter. |
| Extract a **Canny-edge pass** from Blender (freestyle or edge mask) | MED | ~45m | Union-Control accepts canny edges — another stackable control signal that locks silhouettes tightly. | Edge fidelity of wardrobe doors / bed frame against the generated video. |

---

## Axis 2 — Model / pipeline choices

| Lever | Impact | Effort | What it does | Risks |
|---|---|---|---|---|
| ~~**Temporal upscaler** — wire in `ltx-2.3-temporal-upscaler-x2-1.0.safetensors` to go 24fps → 48fps~~ | ~~HIGH~~ REJECTED | done (neg result) | Wired in via `_TemporalUpsamplingDecoder` but exp 012 ablation showed it softens textures / introduces interpolation artifacts when stacked on the IC-LoRA-Union + Detailer latent. Flag stays (`--temporal-upscaler`) but off by default. For smooth motion, pursue RIFE/FILM post-process instead. |
| Drop Detailer LoRA and A/B | LOW-MED | ~5m | We never verified whether the 19B Detailer on 22B base helps or degrades. Need one clean A/B at otherwise identical params. | None — pure diagnostic. |
| `depth_strength` sweep (0.8 / 1.0 / 1.3 / 1.5 / 1.8) | MED | ~10m per point | Finds the Pareto front of geometry fidelity vs texture invention. Too low = drift; too high = can feel "painted over." | None — cheap. |
| Switch to **HQ pipeline** (`TI2VidTwoStagesHQPipeline`, full 22B dev checkpoint, res_2s sampler) | HIGH theoretical | ~1 day | Much higher detail ceiling; fewer inference steps for equivalent quality. | **Loses IC-LoRA-Union-Control** → no depth conditioning. Only viable if a strong style LoRA carries the look. Would gut the 3D-guided core unless we compensate. |
| Explore **FactoryGuidedDenoiser** paths with CFG/STG tuning | MED | ~3hr | Non-distilled pipelines expose CFG/STG knobs; we could tighten prompt adherence at the cost of speed. | Requires switching off distilled + losing IC-LoRA. |

---

## Axis 3 — Prompting & consistency

| Lever | Impact | Effort | What it does |
|---|---|---|---|
| `enhance_prompt=True` flag in the runner manifest | LOW-MED | ~2m | Model rewrites your prompt using its internal embellishment template. Sometimes helps, sometimes over-embellishes. Cheap to A/B. |
| **Seed sweep** (run 4 seeds, pick best) | LOW-MED | ~15m per shot | Same prompt, same depth, different noise → significantly different results. Cheap "quality lottery" for hero shots. |
| **Custom style LoRA** via `ltx-trainer` | VERY HIGH | 1–3 days | THE answer for repeatable aesthetic across shots. Gather 30–100 reference frames of a target look → train → reuse forever. Documented in `packages/ltx-trainer/`. This is the single biggest long-run quality lever. |
| Prompt micro-detail tuning (lens type, f-stop, lighting kelvin, specific material names) | LOW-MED | ongoing | We've already gone deep here in the shot_07 prompt; diminishing returns unless a new scene type benefits. |

---

## Axis 4 — Resolution / detail

| Lever | Impact | Effort |
|---|---|---|
| Bump to **1920×1280** (3:2, 128-div: 15×10) — 2.3× pixels | MED | ~15m export + ~2m gen |
| Bump to **2048×1408** (~3:2, 128-div: 16×11) — 3.5× pixels | MED | ~25m + ~3m |
| Post-process with **RIFE or FILM** (external) to 48/60fps | MED-HIGH | ~1hr one-time setup |

At 1536×1024 we're already within reasonable gen times (<1.5min). Resolution bumps beyond 2048 wide start hitting VAE and attention costs hard.

---

## Axis 5 — Longer-form content

| Lever | Impact | Effort | Status |
|---|---|---|---|
| **Overlap + crossfade** chaining (replace hard cut between chained shots) | HIGH for long-form | ~2hr | Current E1/E2/E3 chain experiments showed quality drop at seams. Crossfade over ~15 frames would blend the transition instead of cutting. |
| **RetakePipeline** to re-gen problematic middle segments of a long single clip | MED | ~2hr | `RetakePipeline` already exists in `ltx-pipelines`. Would mean: run a long single clip, identify weak temporal window, re-gen just that segment, stitch back. |
| Keyframe-interpolation pipeline for scene-beat control | MED | ~3hr | `KeyframeInterpolationPipeline` lets you anchor multiple frames throughout a shot — useful if you have hand-chosen beat frames from Blender. |

---

## Axis 6 — Multi-shot chaining (added May 2026 after exp-014)

| Lever | Impact | Effort | What it does | Status |
|---|---|---|---|---|
| **`hero_end_strength` (start+end+depth pinning via ICLora)** | HIGH | done | ICLora natively supports `frame_idx=0` (hard latent pin via `VideoConditionByLatentIndex`) + `frame_idx=N-1` (soft attention guide via `VideoConditionByKeyframeIndex`) + `video_conditioning=[depth.mp4]` in a single call. `_build_images()` extended to emit hero_end at `frame_idx=num_frames-1` if `<source>/hero_end.png` exists. Schema gained `hero_end_strength` (default 1.0). | **Promoted in exp-014.** Endpoint MAE 3-5× tighter than wan22/VACE strict-high on byte-equivalent inputs. |
| **2-style-ref Gemini hero recipe** for shots ≥ 2 | HIGH | ~30m to fold into the hero pipeline | When two prior heros exist, do a 3-input Gemini call (IMAGE 1 = workbench, IMAGE 2 = immediate prior, IMAGE 3 = earlier prior). The contrast between IMAGE 2 and IMAGE 3 prevents Gemini from echoing IMAGE 2 verbatim when the inter-shot camera move is small. **Required**: 1-input recipe deterministically breaks when `MAE(workbench[N_end], workbench[(N-1)_end]) < ~30` — Gemini reproduces IMAGE 2 instead of grounding in IMAGE 1. | **Validated in exp-014 shot 3** (pair MAE 6.94 → 34.07 fix). Prompt: `experiments/014-.../prompts/end_2style.txt`. Worth promoting to the standard hero pipeline unconditionally. |
| **Skip-memory-cleanup mode in `runner.py`** for multi-shot runs | HIGH | ~1hr | Currently `gpu_model()` lifecycle frees the 22B distilled checkpoint between every component (Gemma → free → image enc → free → stage 1 → free → upsample → ...). At 1536×1024 with 81 frames, each per-shot run reads ~50–60 GB from disk, dominating wall-clock (~12-14 min/shot). Promoting LTX's optional persistent-pipeline mode (keep weights resident across the within-shot stages) would 3–5× wall-clock if peak VRAM stays within the 96 GB budget. | **Queued.** First multi-shot fix to land. Won't change generation quality, just runtime. |
| **`ffmpeg`-on-PATH fix in `_stitch()`** | LOW | ~5m | `runner.py:_stitch()` shells out to `subprocess.run(["ffmpeg", ...])`. Under `uv run`, system PATH doesn't reliably include `/usr/bin/ffmpeg` and the call fails with `FileNotFoundError: ffmpeg` after all per-shot mp4s have already written successfully. Workaround: stitch with PyAV directly (mirrors wan22 recipe — drop first frame of shots 2..N). | **Open bug.** Hard-code `/usr/bin/ffmpeg` or fall back to PyAV. |
| **Plan shot boundaries to avoid putting fast-camera segments at shot ends** | MED | thinking-only | Distilled denoiser (8 stage-1 sigmas) struggles when per-frame depth-delta spikes in the last few frames of a shot — soft end-pin and depth-driven motion fight, producing tail flicker. Mitigation is a shot-decomposition decision, not a code fix. | Documented; apply when laying out new scenes. See `experiments/014-.../experiment.md` § "What didn't / surprises" for the diagnostic. |

---

## Ranked recommendations (April 2026)

1. ~~**Temporal upscaler → 48fps output.**~~ **Tested and rejected (exp 012).** The latent-space 2× upscaler introduces softening/artifacts when stacked on IC-LoRA-Union + Detailer. Try **RIFE or FILM post-process** on the decoded 24fps video instead.
2. **Normal-map dual control.** **Wired + tested, verdict TBD.** User found scenario B (baseline + normals) acceptable in 012 but hasn't picked between A (baseline) and B as preferred. Followup: `normal_strength` sweep if B > A.
3. **Cycles-rendered hero + raised-floor matte (bundled).** Two cheap tweaks: richer style anchor + regional emphasis. Should take ~30min combined; good baseline tightening before any big structural change.
4. **Custom style LoRA.** Longest payback but biggest long-run win. Start gathering reference frames in parallel with any other experiments — training is offline.
5. **Drop Detailer + `depth_strength` sweep** as a quick diagnostic sweep before picking bigger bets, to confirm the current baseline knob values are actually optimal.
6. **Re-author the Blender scene as interior (not dollhouse cross-section).** This is the biggest non-code lever — most improvements above have a muted ceiling until the scene is actually composed as an interior shot.

---

## Notes on what we've tried and rejected

- **Camera-motion LoRA** (`ltx-2-19b-lora-camera-control-dolly-out` on 22B base): degrades quality. Architecture mismatch. Depth already encodes motion implicitly. **Keep `--no-camera-lora`**.
- **Suppressed matte** (subjects=1.0, bg=0): kills background geometric adherence. **Keep `--no-matte`** until we implement the raised-floor variant.
- **Single-clip 10s output** (241 frames): coherence drifts mid-clip. Stay with 5s sweet spot per shot.
- **Hard-cut chained 2×5s**: quality drop at seams. Needs overlap + crossfade before revisiting. Update May 2026: with start+end+depth pinning + chained Gemini heros (exp-014), boundary MAE drops 3-5× vs the prior baseline; hard-cut concat becomes acceptable for ≤ 3 shots without crossfade. Crossfade only needed for 5+ shots or when shot-to-shot camera move is small.
- **Keyframe scaling via my `scale_keyframes.py` at 2.0×**: user judged too slow. User chose unscaled first-121-frames as the "right" speed baseline.
- **Gemini 3 Pro Image hero upgrade** (`tools/upgrade_hero.py`, removed): didn't preserve geometry; Gemini re-interpreted the shot entirely because the Blender hero is a dollhouse cross-section, not a real bedroom interior view.
- **Temporal upscaler `ltx-2.3-temporal-upscaler-x2-1.0`** (exp 010, 012): softens textures and introduces interpolation artifacts when applied to the LoRA-modified latent. Un-promoted. Try RIFE/FILM post-process instead.
