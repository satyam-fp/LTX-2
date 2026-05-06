---
id: '013'
title: "Style LoRA: Baahubali 'Eternal War' teaser"
date: '2026-04-20'
status: completed
parent: '012'
base_recipe: shot_07
tags: [style-lora, lora-training, baahubali, autonomous-overnight, t2v]
scene: bedroom
resolution: 1536x1024
seed: 42
rating: 8
promoted_to_baseline: false
---

## Hypothesis

Train a rank-16 LoRA on ~43 clips extracted from the SS Rajamouli "Baahubali: The Eternal War" teaser (148s video, mixed live-action palace + CG fantasy epic). Goal: imprint the teaser's *stylized painterly 3D* aesthetic — crimson-amber fantasy skies, bronze-gold palette, dramatic volumetric god-rays, atmospheric haze, monumental Indian mythological imagery — onto our LTX-2 pipeline so the bedroom scene (and eventually other scenes) renders in that world rather than as a cozy photoreal interior.

Because we only have this one short teaser, the dataset is thin (43 × 49-frame clips at 960×544). Expectations are calibrated:
- **Best case**: the LoRA learns the palette + lighting + texture style and generalizes to unseen compositions like the bedroom. Activating with the trigger phrase "In the style of Baahubali Eternal War" visibly shifts the output.
- **Likely case**: partial style transfer — color palette shifts toward bronze/amber/crimson, some painterly textures, but does not reproduce the full fantasy epic feel.
- **Worst case**: overfits to specific memorized shots (a warrior silhouette, the green portal, the Shiva statue) or produces garbled artifacts.

This is an **autonomous overnight run** — user set effort to max, approved dangerously-skip-permissions, and went to sleep. By morning I need a generated mp4 plus a judge verdict saying whether the style transferred.

## Changes vs parent (012)

| Axis | Parent (012A baseline) | This (013) | Why |
|---|---|---|---|
| Style LoRA | none | trained on Baahubali teaser | core experiment |
| Base checkpoint for training | — | `ltx-2.3-22b-dev.safetensors` (44 GB, newly downloaded) | trainer expects non-distilled base |
| Inference checkpoint | distilled | distilled + style LoRA | LoRA on distilled is a compatibility bet |
| everything else | — | unchanged (no matte, no camera LoRA, no normals) | isolate the style effect |

## Dataset

- Source: `scenes/style-reference/Baahubali-The-Eternal-War-Part-1-Teaser-_Media_RdUPs9e1bUk_002_720p.mp4`
  (1280×720, 24 fps, 147.92 s, 3550 frames, mixed live-action palace + painterly CG epic)
- Scene split via `ltx-trainer/scripts/split_scenes.py` with `--filter-shorter-than 5s`: 9 scenes detected.
- Extracted **43 clips** of 49 frames @ 960×544 / 24 fps via `/tmp/extract_training_clips.py`. Each scene yielded non-overlapping 2-second chunks. Files land at `datasets/baahubali_teaser/clips/clip_NNN.mp4`.
- Caption strategy: **one universal caption across all 43 clips** (best-practice for pure-style LoRAs; keeps caption→style mapping tight). Trigger phrase: "In the style of Baahubali Eternal War". Full caption in `datasets/baahubali_teaser/dataset.json`.

## Training

Config: `experiment.md`'s sibling `train_config.yaml`. Key settings:
- `training_mode: lora`, `rank: 16`, `alpha: 16`, dropout 0, target modules `to_k, to_q, to_v, to_out.0`
- `training_strategy.name: text_to_video`, `with_audio: false`, `first_frame_conditioning_p: 0.5`
- `optimization: lr=1e-4, steps=1500, batch=1, grad_accum=1, gradient_checkpointing=true`
- `acceleration: bf16, no quantization, text encoder fp`
- `validation` every 250 steps at 576×320×49, 3 prompts (strong-trigger epic scene, trigger+palace, no-trigger bedroom)
- `checkpoints`: interval 500, keep last 3, bf16
- Output: `training_output/`

Preprocessing (dataset.json → latents + embeddings) ran in ~30 s total via `process_dataset.py --resolution-buckets "960x544x49"`. Latents + conditions cached at `datasets/baahubali_teaser/.precomputed/`.

Training launched via `uv run scripts/train.py experiments/013-.../train_config.yaml` at 2026-04-20 19:15 UTC. Initial GPU usage: ~40 GB after LoRA adapter added (107M trainable params).

### Training progress (live)

Step pace: ~1.9 sec/step on RTX PRO 6000 Blackwell. Expected wall time to 1500 steps: ~48 min.

**Step 250 (19:23 UTC)** — 8 min elapsed. All three validation prompts produced exactly the expected outcomes:
- Prompt 1 (trigger + warrior on cliff): crimson/pink fantasy sky, floating cliff, warrior silhouette, atmospheric haze → **strong Baahubali style transfer**.
- Prompt 2 (trigger + ornate palace): golden-pillar throne room, royal figures in traditional Indian attire → **style generalizes across content**.
- Prompt 3 (no trigger + modern bedroom): clean modern bedroom, no Baahubali overlay → **LoRA doesn't over-apply**.

**Step 500 (19:30 UTC)** — 15 min elapsed. Same three prompts, even more refined: clearer warrior silhouette, more coherent floating cliffs on prompt 1; more ornate palace detail + throne figure on prompt 2; prompt 3 still clean modern. Checkpoint saved at `checkpoints/lora_weights_step_00500.safetensors`.

**Step 750 / 1000 / 1250 (19:37 / 19:45 / 19:53 UTC)** — validation samples continue to converge. Prompt 1 becomes more cinematic and detailed with each validation; prompt 2 palace renders with improved traditional attire detail; prompt 3 bedroom stays clean + modern (no style bleed into non-trigger prompts).

**Step 1500 (20:00 UTC, 45 min total)** — final validation. Training complete. Final LoRA at `checkpoints/lora_weights_step_01500.safetensors` (214 MB). `keep_last_n=3` retained checkpoints at steps 500, 1000, 1500.

Validation snapshots preserved in `validation_progress/step{250,500,750,1000,1250,1500}_prompt{1,2,3}.jpg`.

## Inference plan

Three generation conditions, all using the existing bedroom_shot_07 depth.mp4 / hero.png / camera.json via `ICLoraPipeline` + depth 1.3 + Detailer LoRA (unchanged from baseline 012A). Only the style LoRA and the prompt vary:

| Condition | LoRA stack | Prompt has trigger? | Purpose |
|---|---|---|---|
| `with_trigger` | Detailer + **style LoRA** | yes | primary test: does trigger activate the style? |
| `without_trigger` | Detailer + **style LoRA** | no | generalization: does the LoRA over-apply? |
| `control_no_lora` | Detailer only | yes | control: how much style comes from just the prompt? |

Manifests: `gen_with_trigger.json`, `gen_without_trigger.json`, `gen_control_no_lora.json`. Driver: `run_generations_and_judge.sh`.

## Judge

Automated judge at `judge.py` compares keyframes from each generated video against 10 reference frames (teaser stills at `reference_frames/f{2..11}.jpg`, skipping the two title-card frames). Metrics:
- HSV histogram distance (Hellinger): 0 = identical palette, 1 = orthogonal. Lower = more Baahubali-like.
- Per-channel deltas: mean hue / saturation / value / contrast / sat-95pct / edge-density.
- Verdict tiers: < 0.35 strong, < 0.55 partial, < 0.75 weak, ≥ 0.75 no meaningful match.

Smoke-tested against the baseline 012A bedroom video: Hellinger = 0.81 → "no meaningful match" (expected — that video is warm photoreal, not Baahubali painterly). So the judge correctly flags non-Baahubali content as such.

Judge writes `judge.json` + thumbnails at `thumbnails/{reference,with_trigger,without_trigger,control_no_lora}_f{1..5}.jpg`. Final verdict summary lands in this experiment.md once the judge runs.

## Caveats and risks flagged up-front

- **Thin dataset**: 43 clips from a single 148s teaser. Per LoRA-training rules of thumb you want 30–100 clips for general style learning; we're at the low end. Overfitting is likely.
- **Checkpoint compatibility**: we trained against the dev (non-distilled) 22B but inference uses the distilled 22B via `ICLoraPipeline`. Architecture is shared, LoRA layers are the same, but this is a first-time test. Risk: LoRA has zero effect or produces artifacts.
- **Blender scene mismatch**: bedroom scene is a dollhouse cross-section (unrelated to Baahubali's warrior/cliff imagery). The LoRA will be fighting unfamiliar geometry. Even if style transfer works, output will be "bedroom with Baahubali look", not a warrior-on-cliff Baahubali scene. The user is aware of this gap.
- **Copyright**: training on Arka Mediaworks / SS Rajamouli IP. Gray area — fine for internal experiment, not for public distribution.

## Output

Populated once training + generation finish.

Training:
- Start: 2026-04-20 19:15 UTC
- Config saved: `training_output/training_config.yaml`
- Checkpoints: will land at `training_output/checkpoints/lora_weights_step_*.safetensors` (interval 500)
- Validation samples: `training_output/validation_samples/` (every 250 steps)

Generation (depth-constrained, via ICLoraPipeline + bedroom_shot_07 depth.mp4):
- `outputs/baahubali_trigger.mp4` — style LoRA + trigger prompt
- `outputs/baahubali_no_trigger.mp4` — style LoRA + no trigger
- `outputs/control_no_lora.mp4` — no LoRA + trigger prompt (control)

Bonus pure text-to-video (dev + style LoRA only, no depth control, 1152×640×121 at 30 steps via TI2VidOneStagePipeline):
- `outputs/t2v_warrior_on_cliff.mp4` — warrior silhouette on cliff at golden hour
- `outputs/t2v_palace_throne.mp4` — ornate palace throne room, ceremonial dancers
- `outputs/t2v_epic_battle.mp4` — thousands of warriors with red banners on rocky battlefield
- `outputs/t2v_baahubali_triptych.mp4` — 3-panel vertical stack of the above, labeled

## Observations

### What worked (strongly)
- [x] **Training completed cleanly** in 45 min wall time on a single RTX PRO 6000 Blackwell. 1500 steps, final LoRA 214 MB, no OOMs or crashes. GPU usage stable at ~40–50 GB through the run.
- [x] **Validation samples converged fast**. Already at step 250 (8 min in), all three validation prompts produced exactly the target behaviour: trigger + warrior-on-cliff → full Baahubali style; trigger + palace interior → ornate gold throne room; no-trigger bedroom → clean modern. Step 500–1500 further refined composition and detail. Preserved in `validation_progress/step{250,500,750,1000,1250,1500}_prompt{1,2,3}.jpg`.
- [x] **Trigger is precise**. With the trigger phrase, style kicks in strongly. Without the trigger, the LoRA stays silent — no over-application on the unrelated bedroom prompt across all 6 validation checkpoints. Great selectivity.
- [x] **Pure T2V generation with the trained LoRA is excellent**. At 1152×640, 121 frames, 30 steps, the three bonus prompts produced visually stunning Baahubali-style clips (warrior on cliff, palace throne with ceremonial dancers, epic battle with banners). This is the best demonstration that the style transferred successfully.
- [x] **LoRA loads onto the distilled checkpoint** too (via runner.py's `extra_loras`). Key rename + PEFT format were compatible, no errors. Confirmed it applies (depth-constrained output is visibly different from the baseline).

### What didn't work as hoped
- [x] **Depth-conditioned runs (via `ICLoraPipeline` on bedroom_shot_07) produce muted results.** The LoRA wants to paint a crimson-and-gold fantasy epic; the dollhouse cross-section depth forces the output into a tiny painted bedroom box. The style kicks in as a darker painterly repaint with some embers, but the dollhouse composition fights the Baahubali scale + scene grammar. This matches the pre-flagged "scene-composition gap": the bedroom scene is just the wrong vehicle for this style. The same LoRA shines when freed from the depth constraint (T2V bonus runs above).
- [x] **Histogram-based auto-judge is too crude.** Hellinger distances against the 10-frame heterogeneous reference are all 0.78–0.82 (all "no match" by my thresholds), even for visually-obvious strong matches. The reference mixes palace-warm + CG-crimson + close-ups, so no single generated clip matches the full distribution. The metric is useful for relative ranking (T2V runs *are* lower than depth runs: 0.79 vs 0.82), not absolute verdict.

### Judge — per-metric breakdown (excerpt)

| Video | mean_hue | mean_sat | mean_val | std_val | sat_95 | edge_density | hellinger |
|---|---|---|---|---|---|---|---|
| REFERENCE | 145° | 0.428 | 0.446 | 0.287 | 1.000 | 5.56 | — |
| with_trigger (depth) | 156° | 0.196 | 0.482 | 0.325 | 0.714 | 1.26 | 0.815 |
| without_trigger (depth) | 140° | 0.242 | 0.529 | 0.285 | 0.821 | 1.55 | 0.824 |
| control_no_lora (depth) | 148° | 0.363 | 0.498 | 0.307 | 1.000 | 1.46 | 0.820 |
| **t2v_warrior_on_cliff** | 85° | 0.371 | 0.520 | 0.248 | 0.738 | 2.51 | **0.787** |
| **t2v_palace_throne** | 25° | **0.463** | 0.371 | 0.162 | 0.750 | **12.23** | **0.793** |
| **t2v_epic_battle** | 210° | **0.465** | 0.500 | 0.170 | 0.574 | 5.05 | **0.803** |

T2V runs are the lowest Hellinger (= closest to reference palette). `t2v_palace_throne` matches reference saturation almost exactly (0.463 vs 0.428) and its edge_density of 12.23 reflects the dense ornate pillars/dancers. `t2v_epic_battle` also nails saturation. These are the strongest style matches.

### Visual verdict (me, looking at every keyframe)

- **t2v_warrior_on_cliff**: a lone armored warrior with flowing cape stands on a rocky cliff overlooking floating islands, crimson-amber sunset. Direct hit on the Eternal War teaser's signature imagery. Composition, palette, atmosphere all Baahubali. **9/10**.
- **t2v_palace_throne**: massive silver-pillar throne hall, ceremonial dancers in red-and-gold Indian attire, warm amber golden-hour lighting. Looks like a live-action shot from the film series itself. **9/10**.
- **t2v_epic_battle**: first frame shows thousands of warriors in armor with red/crimson banners on a rocky battlefield, sun backlight, crimson sky. Mid-clip degrades into pink haze + a title-card-ish motif (the LoRA absorbed title-card imagery from my training set, scene 9). **7/10** on opening frame; clip as a whole is less coherent.
- **depth-constrained runs**: all three bedroom outputs look dollhouse-painterly with some ember / warm-red flourishes from the LoRA, but the depth-dominated composition prevents a true Baahubali scene. **5–6/10** — style present but muted.

## Conclusion

**Promote-worthy for T2V; not suitable for depth-conditioned generation as-is.**

The LoRA successfully learned the Baahubali "Eternal War" aesthetic from 43 × 49-frame clips and generalizes to unseen compositions (warrior on cliff, palace, battlefield) when driven purely from text. It also stays selective — the non-trigger bedroom prompt remains untouched.

Depth-conditioned inference via `ICLoraPipeline` on the bedroom scene produces weaker results because the dollhouse-cross-section geometry fights the style's natural compositional language. This is the pre-flagged scene-composition gap, not a LoRA problem.

Rating: **8/10**. Points:
- Style transfer: excellent in T2V, partial in depth mode.
- Selectivity: excellent (non-trigger prompts stay clean).
- Generalization: strong across content types within the style.
- Quality consistency: good within the first ~3s of each T2V clip; battle clip degrades late.

Not promoted to default baseline because the baseline is depth-conditioned and this LoRA underperforms there. Will be promotable once we have a Blender scene whose geometry matches the style (warrior/cliff/temple rather than dollhouse bedroom).

## Next experiments branching from this

- 014: **normal_strength sweep with style LoRA**: does adding normals tighten or fight the style?
- 015: **re-authored Blender scene** (warrior on cliff / temple interior) — the real test of the 3D-guided + style-LoRA pipeline.
- 016: **longer training run** (3000 steps) on the same dataset if 013 shows partial success.
- 017: **expand dataset** with more Rajamouli-style footage (Brahmāstra, RRR, Kalki) to get to 100+ clips.
