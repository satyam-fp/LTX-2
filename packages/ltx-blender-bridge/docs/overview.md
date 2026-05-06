# LTX-2 × Blender: 3D-Guided Video Generation

*A walkthrough of what this system does, how it works, and why the current design landed where it did. Written for team members with a software background but no prior video-diffusion experience.*

---

## 1. What this system does, in plain English

You author a 3D scene in **Blender** — block out rooms, place furniture, animate a camera path. Cheap to iterate on, fully deterministic, the 3D-tooling workflow you already know.

Then you feed the Blender scene's **depth map** (what's near, what's far, per frame) and a **text prompt** (what the shot should look like) to a local **video diffusion model** (LTX-2 from Lightricks, 22B params, open weights). The model generates a photo-realistic video that *follows the 3D geometry you authored* but paints it in whatever style the prompt describes.

The key idea: you get the **deterministic camera/composition control** of 3D tooling combined with the **photorealistic rendering power** of diffusion. Traditional pipelines force you to choose; this gives you both.

Concrete example from our session: one 3D bedroom scene with a dolly-back camera move became five completely different videos — a forest clearing, an ocean shore, a Sahara dune, an alpine snowfield, and a neon Tokyo rooftop — by changing only the text prompt. The bed-shape, side tables, pendant lamps, and wardrobe stayed in the same geometric positions because the depth map locked those down. See `renders/bedroom_shot_07/variants/` and the compiled grid `renders/bedroom_shot_07/grid_viral.mp4`.

---

## 2. The three pieces

```
┌───────────────────────┐      ┌───────────────────────┐      ┌───────────────────────┐
│       Blender         │      │  ltx-blender-bridge   │      │        LTX-2          │
│  (any 3D animatic)    │─────▶│     (this package)    │─────▶│  (distilled 22B +     │
│                       │      │                       │      │    IC-LoRA control)   │
└───────────────────────┘      └───────────────────────┘      └───────────────────────┘
     depth + matte + hero          shot manifest driver             per-shot mp4
       + camera metadata
```

1. **Blender** — scene authoring. You control geometry, camera, timing.
2. **ltx-blender-bridge** — the glue code in this package. Runs inside Blender to extract control passes; runs outside Blender to drive the video model per shot.
3. **LTX-2** — Lightricks' open-weight diffusion video model. We use the distilled 22B variant with an adapter LoRA (IC-LoRA-Union-Control) that makes the output follow a provided depth-video signal.

---

## 3. System requirements

| Component | Requirement | What we use |
|---|---|---|
| OS | Linux | Ubuntu 22.04, kernel 6.8 |
| GPU | NVIDIA, ≥40 GB VRAM | RTX PRO 6000 Blackwell, 96 GB |
| Disk | ~100 GB free | /home on the shared box |
| Python | 3.10+ | 3.13 via miniconda |
| Package mgr | `uv` | 0.11.6 |
| Blender | 5.1+ | 5.1.0 (build 2026-03-17) |
| ffmpeg | any recent | Ubuntu default |
| HuggingFace CLI | for model downloads | `hf` (preferred) or `huggingface-cli` |

Weight download (one-time) is ~50 GB:
- **ltx-2.3-22b-distilled-1.1.safetensors** — 44 GB, the video model itself
- **ltx-2.3-spatial-upscaler-x2-1.1.safetensors** — 1 GB, 2× spatial upscaler used in stage 2
- **google/gemma-3-12b-it-qat-q4_0-unquantized** — 23 GB, text encoder. **Gated**: you must accept the license on the HuggingFace page before `hf download` will succeed.
- **LTX-2.3-22b-IC-LoRA-Union-Control** — 0.65 GB, the adapter that reads depth videos
- **LTX-2-19b-IC-LoRA-Detailer** — 2.6 GB, detail-enhancement adapter (architecture mismatch risk, see §8)
- (Optional) camera-motion LoRAs — we downloaded dolly-out but dropped it after testing (see §8)

---

## 4. One-time setup

```bash
# Clone + enter repo (already done by whoever is reading this)
cd /home/satyam/explore/mx-video/LTX-2

# Install deps into the workspace venv
uv sync --frozen
uv sync --extra xformers   # optional but recommended, speeds attention

# Download model weights
mkdir -p models/{ltx,loras,gemma}
hf download Lightricks/LTX-2.3 ltx-2.3-22b-distilled-1.1.safetensors --local-dir models/ltx
hf download Lightricks/LTX-2.3 ltx-2.3-spatial-upscaler-x2-1.1.safetensors --local-dir models/ltx
hf download google/gemma-3-12b-it-qat-q4_0-unquantized --local-dir models/gemma
hf download Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control \
  ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors --local-dir models/loras
hf download Lightricks/LTX-2-19b-IC-LoRA-Detailer \
  ltx-2-19b-ic-lora-detailer.safetensors --local-dir models/loras

# Verify install by importing the runner
.venv/bin/python -c "from ltx_blender_bridge import runner; print('ok')"
```

If the Gemma download returns "Repository not found", go to <https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized>, log in, and click **Agree and access repository**, then retry the download. The error message is misleading — it's a license check, not a missing repo.

---

## 5. How the pipeline works, end-to-end

### Step A — Author in Blender

Open any .blend. Requirements:
- A camera in the scene (any animation is fine)
- Named objects for the things you want to isolate as "subjects" (we used `Bed`, `Wardrobe`, `Light_Pendants`, `Side_Table_L`, `Side_Table_R`)
- A frame range of at least 121 frames @ 24fps (5.04s — the LTX-2 sweet spot)
- Resolution must be divisible by **128** (see §7). We use 1536×1024 as the current baseline.

The Blender scene does not need to be lit or textured beautifully. It's an animatic — the model synthesizes the final look from the prompt. A rough grey-shaded scene with the right geometry is exactly what the system expects.

### Step B — Export control passes

```bash
blender --background scenes/bed-room-new-2.blend \
  --python packages/ltx-blender-bridge/src/ltx_blender_bridge/blender_export.py -- \
  --out renders/my_shot_01 \
  --matte-objects Bed,Light_Pendants,Wardrobe,Side_Table_L,Side_Table_R \
  --depth-near 0.3 --depth-far 6.0 \
  --frame-start 1 --frame-end 121 \
  --width 1536 --height 1024
```

This runs Blender headlessly and produces four files in `renders/my_shot_01/`:

| File | What | Used for |
|---|---|---|
| `depth.mp4` | Grayscale depth per frame, near=bright (MiDaS-style inverse depth), normalized to `--depth-near`/`--depth-far` | **Primary 3D control signal** fed to IC-LoRA-Union-Control |
| `matte.mp4` | Cryptomatte combining all `--matte-objects` into one black/white mask per frame | Optional attention mask (currently disabled; see §8) |
| `hero.png` | First frame of the Blender beauty render | **Style anchor** — LTX-2 uses it as the generated video's first frame via image conditioning |
| `camera.json` | Per-frame camera transforms + derived `motion_class` (e.g. `dolly_out`) + resolution/fps metadata | Drives the runner's auto-LoRA-pick and is saved for downstream reference |

**Why three separate Blender renders?** Blender 5.x's new compositor architecture (everything is a node group) made it awkward to run multiple passes in a single render. We do three sequential renders, each with a tailored compositor tree: one for depth, one for cryptomatte, one for beauty. Trade-off is simplicity vs render time; we chose simplicity.

### Step C — Write a prompt

Create `renders/my_shot_01/prompt.txt`. Target 150–200 words, cinematographer-style, literal and chronological. LTX-2's own prompt guide recommends:

- Start with the main action in one sentence
- Describe movements and gestures
- Describe appearances precisely
- Include background and environment details
- Specify camera angles and movements
- Describe lighting and colors

Our baseline bedroom prompt is at `renders/bedroom_shot_07/shots.json` (inside the `shots[0].prompt` field). Use it as a template.

### Step D — Generate the video

Single-shot mode (simplest):
```bash
.venv/bin/python -m ltx_blender_bridge.runner \
  --shot-dir renders/my_shot_01 \
  --output-dir renders/my_shot_01_out \
  --seed 42 \
  --no-matte --no-camera-lora
```

Output: `renders/my_shot_01_out/my_shot_01.mp4`. Takes ~60–80s on our GPU at 1536×1024.

Manifest mode (for multi-shot, per-shot LoRAs, continuity chains):
```bash
.venv/bin/python -m ltx_blender_bridge.runner \
  --manifest renders/my_shot_01/shots.json \
  --no-matte --no-camera-lora
```

See `renders/bedroom_shot_07/shots_variants.json` for a full example manifest with 5 shots and per-shot prompts.

### Step E — Compose / share

We typically build a 2×3 grid of variants using ffmpeg. See `renders/bedroom_shot_07/grid_viral.mp4` for the output of a recent compose.

---

## 6. Concepts you need to understand to use the system well

### The depth map *is* the 3D control signal
- IC-LoRA-Union-Control is trained to make the output video follow a provided depth-video sequence.
- What it doesn't do: it doesn't fix colors, materials, or lighting. Those come from the text prompt.
- Format: 8-bit grayscale `yuv420p` h264 mp4. MiDaS convention: near=bright, far=dark.
- The `--depth-near / --depth-far` args are **critical**. Blender's Z-depth is in world units (meters) and the background often includes geometry at camera `clip_end` = 100m, which dominates the per-frame normalization and produces flat grey depth videos. We hand-set `0.3 / 6.0` for the bedroom to only use the useful 3–6m range.

### The hero.png is your style anchor
- The first frame of the generated video is conditioned on this image via the model's image-conditioning path.
- Style/identity propagates forward in time from frame 1. Get the hero right and the rest usually follows.
- Currently it's a fast EEVEE preview render. Upgrading it to a Cycles 256-sample render of frame 1 only would give a richer anchor — noted as an improvement in `improvements.md`.

### Motion comes from the depth video, not from camera LoRAs
- The depth video encodes frame-to-frame camera motion implicitly (each frame has the scene from the current camera position).
- Camera LoRAs are *motion priors* — they bias the model toward specific learned camera motions (dolly, jib). **The only ones we have are for LTX-2 19B, not 22B**. Stacking a 19B LoRA on the 22B base degrades quality. We disable camera LoRAs (`--no-camera-lora`) and let the depth video carry motion, which works.

### The matte is an attention mask, not geometry
- In IC-LoRA terms, the matte video multiplies the **attention weight** for the depth-conditioning signal per pixel.
- Subject pixels (bright in matte) = full depth attention → tight geometric adherence.
- Background pixels (dark in matte) = zero depth attention → model generates freely, ignoring depth.
- That's why our initial runs with matte ON had the room shell floating randomly — the walls weren't getting depth guidance. **We currently disable matte** (`--no-matte`) so depth applies to the whole frame. A "raised-floor" matte (background=0.7 instead of 0) is on the roadmap — it would preserve background coherence while still emphasizing subjects.

### Resolution must be divisible by 128
- **Not** just 64. IC-LoRA-Union-Control has a 0.5× reference downscale, and that plus the VAE spatial stride (32×) plus the patchifier (2×) means output dimensions must divide cleanly by 128 to avoid a shape mismatch.
- Valid sizes in 3:2 aspect: **1152×768, 1536×1024, 1920×1280, 2304×1536**
- Other OK sizes: 1280×896, 1408×896, 1408×1024, 1792×1024, 2048×1408
- **Not valid**: 1344×896 (1344/128 = 10.5 → einops error at the patchifier). We hit this once and had to re-export.

### Frame count must be 4n+1
- The VAE's temporal stride is 4, so the pipeline expects `num_frames - 1` to be divisible by 4.
- Valid: 121, 125, 129, ..., 241, 245, ..., 501
- LTX-2's sweet spot is **121 frames** (5.04s @ 24fps). Coherence visibly drifts past ~181 frames in a single clip.

### Single-shot vs chained-shot trade-off
- One 121-frame clip is the quality sweet spot. Stay here when you can.
- For longer content, chain multiple 121-frame shots. But the seam between shots is where consistency fights you. We've tried last-frame-anchor chaining (ok-ish), hero-anchor chaining (visible cut), and full tight-anchor chaining (quality degrades). A crossfade-overlap approach is on the roadmap.

---

## 7. How the code is organized

```
packages/ltx-blender-bridge/
├── docs/
│   ├── bedroom_quickstart.md   — Fast-start for the bedroom demo
│   ├── improvements.md         — Ranked roadmap of next improvements
│   └── overview.md             — THIS file
├── pyproject.toml              — Workspace deps + `ltx-blender-run` console script
├── README.md                   — Short pitch
└── src/ltx_blender_bridge/
    ├── __init__.py
    ├── blender_export.py       — Runs INSIDE Blender; exports passes
    ├── runner.py               — Runs OUTSIDE Blender; drives LTX-2 per shot
    ├── schemas/
    │   └── shots.schema.json   — JSON Schema for the shot manifest
    └── tools/
        ├── __init__.py
        └── scale_keyframes.py  — Helper: scale camera keyframes N× in a .blend
```

Two things to note:

1. `blender_export.py` is run via `blender --background --python <path>`, **not** as a regular Python module. It uses `bpy` which is only available inside Blender.
2. `runner.py` is run via the workspace venv (`.venv/bin/python -m ltx_blender_bridge.runner`). It imports from `ltx-core` and `ltx-pipelines` — the other two packages in this monorepo.

---

## 8. The journey — why the current design landed where it did

This section captures the key decisions and dead-ends from the iteration journey so nobody has to re-learn these the hard way.

### v1: baseline with matte + camera LoRA → geometry drift
Initial run: all-on (matte, camera LoRA dolly-out). The output was unstable — the room's walls floated, the bedroom felt "painted from scratch". Root cause diagnosed:
- The matte was suppressing depth attention on everything except the named subjects. The walls and floor got *zero* depth guidance, so the model invented them.
- The camera LoRA (`ltx-2-19b-lora-camera-control-dolly-out`) is trained on LTX-2 19B. We're on 22B. Architecture mismatch stacked noise on the base model.

### v2: `--no-matte --no-camera-lora` → big improvement
Removing both produced dramatically tighter geometric adherence. Confirmed the above hypothesis.

### v3, v4, v5: camera-speed tuning
The camera was moving too fast in the original .blend. User re-positioned the camera but didn't slow it. We wrote `tools/scale_keyframes.py` to scale all keyframes 2× around frame 1 (user's GUI scale attempt had failed because Blender 5.x changed the action structure — see tool comment for details). 2× was too slow; unscaled was still too fast in some runs but judged "right enough" for the bedroom baseline.

### Single 10s clip (shot_05): coherence drift mid-clip
Tried 241 frames in one shot. Mid-clip the style drifted noticeably. Confirmed LTX-2's 121-frame sweet spot.

### Chained 2×5s (shots E1/E2/E3): seam issues
Tried three chaining strategies:
- **E1** — tight anchor: shot B's first frame hard-locked to shot A's last frame. Seam vanished but quality degraded (shot A's imperfections amplified into shot B).
- **E2** — hero-anchored B: shot B ignores shot A, starts from its own hero.png. Quality matched shot A, but visible cut at the seam.
- **E3** — standalone B (diagnostic, no continuity at all). Confirmed anchor-based chaining is the quality bottleneck — without it, shot B matches shot A's quality.

Open: a crossfade-overlap chain (blend shot A's last 15 frames with shot B's first 15 frames) — noted in `improvements.md`.

### shot_06: 1152×768 + cleaner prompt → **new baseline**
First result the user confirmed as a new baseline. Bump from 768×512 to 1152×768 (2.25× pixels), and the prompt rewritten to follow LTX-2's cinematographer guidance (lead with action, literal, chronological, specify lens and grade).

### shot_07: 1536×1024 + depth_strength 1.3 + detailer + enriched prompt
Stacked four changes into one run:
- Resolution bump to 1536×1024
- `depth_strength: 1.3` (clamps harder to Blender geometry)
- Added IC-LoRA-Detailer at strength 0.7 (19B-on-22B, risk accepted)
- Enriched prompt with material-level specifics (Belgian linen weave, aged brass patina, Arri 65mm prime f/2.8, film grain)

Confirmed "better" by the user.

First try at 1344×896 crashed: `einops.EinopsError: Shape mismatch, can't divide axis of length 21 in chunks of 2`. Root cause: 1344/128 = 10.5 (not integer) — see §6 resolution note. Worked at 1536×1024.

### 5 scene-swap variants
Same depth + hero + params. Five different prompts: forest clearing, ocean shore, Sahara dune, alpine snow, neon Tokyo rooftop. All generated cleanly. The depth map held the geometry; the prompt drove everything else. Compelling demonstration of the core idea.

### The grid
2×3 grid composition for social sharing (X). Depth map in slot 1, five variants in slots 2–6, title bar + footer caption. Built with ffmpeg `filter_complex` (`hstack` + `vstack` + `drawtext`).

**Gotcha caught during grid build**: ffmpeg `color=` filter defaults to ~60fps when no `rate=` is specified. That mismatched our 24fps video streams and caused ffmpeg to duplicate frames 12800×, producing a 1.7 GB file for a 5s clip. Fix: `color=...:rate=24`. File dropped to 3.5 MB. Noted in case anyone hits this.

---

## 9. Current baseline — how to reproduce it

This is the recipe the user has confirmed as "the best so far" after 7+ iterations:

```bash
# Export (~6 min on RTX PRO 6000)
blender --background scenes/bed-room-new-2.blend \
  --python packages/ltx-blender-bridge/src/ltx_blender_bridge/blender_export.py -- \
  --out renders/bedroom_shot_07 \
  --matte-objects Bed,Light_Pendants,Wardrobe,Side_Table_L,Side_Table_R \
  --depth-near 0.3 --depth-far 6.0 \
  --frame-start 1 --frame-end 121 \
  --width 1536 --height 1024

# Generate (~80s)
.venv/bin/python -m ltx_blender_bridge.runner \
  --manifest renders/bedroom_shot_07/shots.json \
  --no-matte --no-camera-lora
```

Output: `renders/bedroom_shot_07/out/bedroom_shot_07.mp4` (5.04s, 1536×1024, ~2.6 MB)

The manifest `shots.json` lives in `renders/bedroom_shot_07/` and contains the locked recipe: seed 42, depth_strength 1.3, Detailer LoRA at 0.7, the enriched prompt. Edit per-shot fields there to iterate, or duplicate the manifest for different prompt families.

---

## 10. Known gotchas — saved for posterity

Every one of these cost at least 30 minutes to figure out. Don't repeat them.

1. **Gemma "Repository not found"** really means "license not accepted". Accept on huggingface.co, retry.
2. **Blender 5.1 uses `scene.compositing_node_group`**, not `scene.node_tree`. The 4.x API was renamed.
3. **Blender 5.1 Actions have `layers / strips / channelbags`**, not `fcurves` directly. New animation system. See `tools/scale_keyframes.py` for the traversal pattern.
4. **Blender 5.1 image-output enum dropped `FFMPEG`.** You can't set `scene.render.image_settings.file_format = "FFMPEG"` anymore — write PNGs and post-encode with ffmpeg.
5. **Blender 5.1 File Output compositor node is locked to `OPEN_EXR_MULTILAYER`** — can't write PNGs through a File Output node. We use `scene.render.filepath` + three sequential renders instead.
6. **Depth near/far clamp matters.** If any pixel in the scene is at camera `clip_end` (often 100m), it will dominate the per-frame depth normalization and wash everything else to flat grey. Always pass `--depth-near / --depth-far` to bound the useful range.
7. **Resolution must be divisible by 128** when IC-LoRA-Union-Control-ref0.5 is in the LoRA stack. 64 is not enough.
8. **Frame count must be 4n+1.** The runner's `_snap_frames()` enforces this, but if you write your own tooling, remember.
9. **ffmpeg `color=` filter needs explicit `rate=24`** to match 24fps video streams. Otherwise you get millions of duplicated frames in the output.
10. **`ltx-2-19b-*` LoRAs do not stack cleanly on the 22B distilled base.** ComfyUI renaming maps get the weights applied but the result is noisy. Avoid unless verified via A/B.
11. **ICLoraPipeline requires the distilled checkpoint.** You can't use it with the full 22B dev checkpoint. If you need the full model, switch pipelines (and lose depth conditioning — see `improvements.md` for the tradeoff).

---

## 11. What's next

See `improvements.md` for the ranked roadmap. Top items:

1. Wire in the LTX-2 temporal upscaler → 48fps output (biggest visible win).
2. Add a normal-map pass from Blender as a second Union-Control signal → tighter surface orientation.
3. Cycles-render the hero.png + add a raised-floor matte → bundled baseline tightening.
4. Train a custom style LoRA via `ltx-trainer` on a reference set → the long-run aesthetic-consistency lever.

---

## 12. Glossary

- **Control pass**: a video rendered from Blender that carries structural information (depth, matte, normals). Feeds the IC-LoRA.
- **IC-LoRA**: "In-Context" LoRA. An adapter for the LTX-2 base model that lets it condition on an additional video signal (depth / pose / edges / motion).
- **Distilled checkpoint**: a smaller-step version of the full model (8 stage-1 + 3 stage-2 steps instead of 30+). Faster, and required by `ICLoraPipeline`.
- **Hero frame / hero.png**: the first frame of a shot, rendered cheaply from Blender and used to anchor style.
- **Matte**: in this project, a binary (or raised-floor grayscale) mask video isolating named subjects. Applied as an attention-mask multiplier on depth conditioning.
- **Motion class**: one of `dolly_in`, `dolly_out`, `dolly_left`, `dolly_right`, `jib_up`, `jib_down`, `static`. Derived from camera displacement between first and last frame. Used to auto-pick a camera LoRA (currently disabled).
- **Shot manifest / shots.json**: JSON file defining a batch of shots with per-shot prompts, LoRA stacks, continuity links. Schema at `src/ltx_blender_bridge/schemas/shots.schema.json`.
- **Continuity chaining**: passing shot N's last frame as the first-frame anchor of shot N+1, to carry composition/style forward. Works ok but has quality cost — improvement on the roadmap.
