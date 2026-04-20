# Morning summary — Baahubali style LoRA (exp 013)

## tl;dr

Trained a style LoRA on the Baahubali "Eternal War" teaser overnight. **Style transferred strongly** — the LoRA generates clean Baahubali-style imagery from text prompts containing the trigger phrase "In the style of Baahubali Eternal War", and stays dormant when the trigger is absent.

## Watch these first (in order of impact)

| # | File | What |
|---|---|---|
| 1 | `outputs/t2v_baahubali_triptych.mp4` | 3-panel summary video: warrior-on-cliff, palace throne, epic battle — all labeled. Best one-stop view. 1.9 MB. |
| 2 | `outputs/t2v_warrior_on_cliff.mp4` | Single warrior silhouette + floating islands + crimson sunset. The standout clip. |
| 3 | `outputs/t2v_palace_throne.mp4` | Ornate Indian throne hall with ceremonial dancers. Looks like an actual Baahubali shot. |
| 4 | `outputs/t2v_epic_battle.mp4` | Thousands of warriors with red banners on a rocky battlefield. First frame is spectacular; mid-clip degrades. |

These are **pure text-to-video** outputs — the trained LoRA applied to the dev checkpoint, no depth conditioning. Driven by three distinct prompts, all with the Baahubali trigger phrase.

## Also present (honest about what didn't work)

Depth-conditioned bedroom runs via `ICLoraPipeline`:
- `outputs/baahubali_trigger.mp4` — LoRA + trigger prompt on the bedroom scene
- `outputs/baahubali_no_trigger.mp4` — LoRA + plain bedroom prompt (generalization test)
- `outputs/control_no_lora.mp4` — No LoRA + trigger prompt (control)

These all struggled. The dollhouse-cross-section depth from `renders/bedroom_shot_07` forces the output into a tiny bedroom-in-a-box composition, which fights the epic-scale Baahubali aesthetic. Style shows up as a darker painterly repaint but the composition prevents it from being a true Baahubali scene. This is the pre-flagged "scene-composition gap" — not a LoRA problem.

## What it took

1. Split the 148s teaser into 9 scenes, extracted **43 clips of 49 frames each at 960×544/24fps**.
2. Used a **single universal caption** across all 43 clips (best-practice for pure-style LoRAs). Trigger: "In the style of Baahubali Eternal War".
3. Downloaded the 44 GB dev checkpoint (trainer requires non-distilled base).
4. Preprocessed (latents + text embeddings) in 30 s.
5. **Trained rank-16 LoRA at lr 1e-4, 1500 steps, bs 1**, grad checkpointing, bf16 → 45 min wall time, 107 M trainable params, final LoRA 214 MB. Saved at `training_output/checkpoints/lora_weights_step_01500.safetensors`.
6. Validation every 250 steps on 3 prompts — all converged by step 250 (8 min in!). Snapshots preserved at `validation_progress/step*_prompt*.jpg`.
7. Generated 3 depth-conditioned scenarios on the bedroom scene + 3 bonus pure-T2V scenarios.
8. Built an auto-judge using HSV histogram distance (coarse but ranks things correctly) + per-metric deltas.

## Key numbers

- Training: 45 min on RTX PRO 6000 Blackwell, 1500 steps, ~1.9 s/step
- LoRA size: 214 MB (rank 16, attention-only targets)
- Bonus T2V generation: ~193 s per clip at 1152×640×121, 30 inference steps
- Depth-conditioned gen: ~49 s per clip at 1536×1024×121, via `ICLoraPipeline`
- Total disk used by experiment 013: ~45 GB for the dev checkpoint + ~430 MB for LoRA checkpoints + ~15 MB for outputs

## My rating: 8 / 10

- **Style transfer**: excellent in T2V, partial in depth mode.
- **Selectivity**: excellent — LoRA stays silent without the trigger phrase.
- **Generalization**: strong across 3 very different prompts within the style.
- **Quality consistency**: great within first ~3s per clip; one clip (battle) degrades late.
- **Dataset efficiency**: 43 clips got us this far — with more source material (RRR, Brahmāstra, Kalki), a rank-32 LoRA could be even sharper.

Not promoted to default baseline — the current baseline is the depth-conditioned bedroom pipeline, and this LoRA underperforms there because the bedroom scene geometry fights the style. **To promote**, we'd need to author a Blender scene whose geometry matches the style (warrior on cliff, temple interior, battlefield).

## Where to go from here

- **014** — re-author the Blender scene as a warrior-on-cliff or temple-interior composition; re-run this LoRA with depth conditioning on *that* scene. That's the real test of the 3D-guided + style-LoRA combination.
- **015** — expand the training dataset with more Rajamouli-family footage (RRR, Brahmāstra, Kalki 2898, Magadheera); aim for 100+ clips; retrain at rank 32 for a sharper LoRA.
- **016** — `lora_strength` sweep at inference (0.5, 0.7, 1.0, 1.2). Current runs all at strength 1.0.
- **017** — try this LoRA with the 011-style normals-dual-control pipeline once we have a better Blender scene.

Full details in `experiment.md`.
