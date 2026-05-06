# ltx-blender-bridge

Bridges Blender 3D scenes to LTX-2 video generation. Exports control passes (depth, cryptomatte, pose, camera) from a `.blend` file and feeds them to `ltx-pipelines` (primarily `ICLoraPipeline`) for 3D-guided video synthesis.

## Layout

- `src/ltx_blender_bridge/blender_export.py` — runs **inside Blender** via `blender --background file.blend --python`. Sets up compositor, renders passes, emits `shots.json` + per-shot pass videos.
- `src/ltx_blender_bridge/runner.py` *(planned)* — consumes `shots.json` outside Blender, drives `ICLoraPipeline`, chains shots, stitches final output.

## Quickstart (export passes from a scene)

```bash
blender --background bedroom.blend \
    --python packages/ltx-blender-bridge/src/ltx_blender_bridge/blender_export.py \
    -- --out ./renders/shot_01 --matte-objects Bed,Wardrobe
```

Outputs in `./renders/shot_01/`:
- `depth.mp4` — MiDaS-style inverse depth (near = bright), normalized per-scene
- `matte.mp4` — cryptomatte combined mask for the specified objects
- `hero.png` — beauty-render of frame 1 (used as first-frame image conditioning)
- `camera.json` — per-frame camera transform + heuristic motion class

Pose export is not implemented yet (needs an armature in the scene; separate script).

## Requirements

- Blender 4.2+ LTS (stable Compositor + CryptomatteV2 API)
- `ffmpeg` on `PATH`

## New to Blender?

See [`docs/bedroom_quickstart.md`](docs/bedroom_quickstart.md) — click-by-click walkthrough from opening Blender to a finished export (render engine setup, enabling Z + Cryptomatte, finding object names, animating a camera dolly, troubleshooting).



