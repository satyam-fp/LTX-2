"""
LTX Blender Bridge — shot runner.

Consumes control passes produced by ``blender_export.py`` (depth.mp4, matte.mp4,
hero.png, camera.json) and drives ``ICLoraPipeline`` to generate video. Supports
single-shot and multi-shot (manifest) modes. Multi-shot mode chains the last
frame of shot N as a keyframe for shot N+1 to carry style/composition forward.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from collections.abc import Iterator
from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number

from ltx_pipelines.ic_lora import ICLoraPipeline, _load_mask_video
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.blocks import VideoDecoder, VideoUpsampler
from ltx_pipelines.utils.media_io import encode_video
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps


LOG = logging.getLogger("ltx_blender_bridge.runner")

# Filename stems of camera LoRAs we expect under <models_root>/loras.
# Keys match the `motion_class` values emitted by blender_export.classify_camera_motion.
CAMERA_LORA_BY_MOTION_CLASS: dict[str, str] = {
    "dolly_in": "ltx-2-19b-lora-camera-control-dolly-in.safetensors",
    "dolly_out": "ltx-2-19b-lora-camera-control-dolly-out.safetensors",
    "dolly_left": "ltx-2-19b-lora-camera-control-dolly-left.safetensors",
    "dolly_right": "ltx-2-19b-lora-camera-control-dolly-right.safetensors",
    "jib_up": "ltx-2-19b-lora-camera-control-jib-up.safetensors",
    "jib_down": "ltx-2-19b-lora-camera-control-jib-down.safetensors",
    "static": "ltx-2-19b-lora-camera-control-static.safetensors",
}

DEFAULT_DEPTH_STRENGTH = 1.0
DEFAULT_MATTE_STRENGTH = 1.0
DEFAULT_HERO_STRENGTH = 1.0
DEFAULT_HERO_END_STRENGTH = 1.0
DEFAULT_PREV_LAST_FRAME_STRENGTH = 0.6
DEFAULT_CAMERA_LORA_STRENGTH = 0.8
DEFAULT_IC_LORA_STRENGTH = 1.0
DEFAULT_NORMAL_STRENGTH = 0.8
DEFAULT_SEED = 42


class _TemporalUpsamplingDecoder:
    """Wraps the pipeline's VideoDecoder with a 2× latent-temporal upsample.

    Inserted between stage-2 denoising and VAE decode when ``--temporal-upscaler``
    is enabled: the video latent is upsampled 2× along the time axis (latent space),
    then decoded. Pixel-frame count becomes ``2 * num_frames - 1`` and the encode
    fps is doubled by the caller, preserving clip duration while doubling motion
    smoothness.
    """

    def __init__(self, base_decoder: VideoDecoder, temporal_upsampler: VideoUpsampler) -> None:
        self._dec = base_decoder
        self._ups = temporal_upsampler

    def __call__(
        self,
        latent: torch.Tensor,
        tiling_config: TilingConfig | None = None,
        generator: torch.Generator | None = None,
    ) -> Iterator[torch.Tensor]:
        upsampled = self._ups(latent)
        return self._dec(upsampled, tiling_config, generator)


@dataclass
class Shot:
    id: str
    prompt: str
    source: Path
    fps: int
    resolution: tuple[int, int]  # (width, height)
    num_frames: int
    seed: int
    depth_strength: float
    matte_strength: float
    hero_strength: float
    hero_end_strength: float
    prev_last_frame_strength: float
    normal_strength: float
    camera_lora: str | None  # explicit filename or None to auto-pick
    extra_loras: list[tuple[str, float]] = field(default_factory=list)
    continuity: str | None = None
    enhance_prompt: bool = False
    skip_stage_2: bool = False
    motion_class: str = "static"


def _snap_dims(w: int, h: int) -> tuple[int, int]:
    """Snap to divisible-by-64. LTX-2 spatial upscaler requires this."""
    return ((w // 64) * 64 or 64), ((h // 64) * 64 or 64)


def _snap_frames(n: int) -> int:
    """Snap to 4n+1 (LTX-2 temporal constraint)."""
    if n < 1:
        return 1
    return ((n - 1) // 4) * 4 + 1


def _load_camera_json(shot_dir: Path) -> dict[str, Any]:
    with (shot_dir / "camera.json").open() as f:
        return json.load(f)


def _load_shot_prompt(shot_dir: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    ptxt = shot_dir / "prompt.txt"
    if ptxt.exists():
        return ptxt.read_text().strip()
    raise ValueError(
        f"No prompt: pass --prompt or create {ptxt}"
    )


def _resolve_shot(
    shot_dict: dict[str, Any],
    defaults: dict[str, Any],
    manifest_root: Path,
) -> Shot:
    source = (manifest_root / shot_dict["source"]).resolve()
    cam = _load_camera_json(source)
    w_cam, h_cam = cam["resolution"]
    fps_cam = cam["fps"]
    frames_cam = cam["frame_end"] - cam["frame_start"] + 1

    w, h = shot_dict.get("resolution") or defaults.get("resolution") or (w_cam, h_cam)
    w, h = _snap_dims(int(w), int(h))
    fps = int(shot_dict.get("fps") or defaults.get("fps") or fps_cam)
    num_frames = _snap_frames(int(shot_dict.get("num_frames") or frames_cam))

    prompt = shot_dict["prompt"]
    if not prompt.strip():
        raise ValueError(f"Shot {shot_dict['id']}: prompt is empty")

    return Shot(
        id=shot_dict["id"],
        prompt=prompt,
        source=source,
        fps=fps,
        resolution=(w, h),
        num_frames=num_frames,
        seed=int(shot_dict.get("seed") or defaults.get("seed") or DEFAULT_SEED),
        depth_strength=float(
            shot_dict.get("depth_strength") or defaults.get("depth_strength") or DEFAULT_DEPTH_STRENGTH
        ),
        matte_strength=float(
            shot_dict.get("matte_strength") or defaults.get("matte_strength") or DEFAULT_MATTE_STRENGTH
        ),
        hero_strength=float(
            shot_dict.get("hero_strength") or defaults.get("hero_strength") or DEFAULT_HERO_STRENGTH
        ),
        hero_end_strength=float(
            shot_dict.get("hero_end_strength") or defaults.get("hero_end_strength") or DEFAULT_HERO_END_STRENGTH
        ),
        prev_last_frame_strength=float(
            shot_dict.get("prev_last_frame_strength")
            or defaults.get("prev_last_frame_strength")
            or DEFAULT_PREV_LAST_FRAME_STRENGTH
        ),
        normal_strength=float(
            shot_dict.get("normal_strength")
            or defaults.get("normal_strength")
            or DEFAULT_NORMAL_STRENGTH
        ),
        camera_lora=shot_dict.get("camera_lora"),
        extra_loras=[(e["path"], float(e["strength"])) for e in shot_dict.get("extra_loras", [])],
        continuity=shot_dict.get("continuity"),
        enhance_prompt=bool(shot_dict.get("enhance_prompt") or defaults.get("enhance_prompt") or False),
        skip_stage_2=bool(shot_dict.get("skip_stage_2") or defaults.get("skip_stage_2") or False),
        motion_class=str(cam.get("motion_class", "static")),
    )


def _pick_camera_lora(shot: Shot, loras_dir: Path) -> Path | None:
    if shot.camera_lora is not None:
        if shot.camera_lora == "":
            return None
        p = loras_dir / shot.camera_lora
        if not p.exists():
            LOG.warning(f"[{shot.id}] Camera LoRA {p} not found — skipping")
            return None
        return p
    # Auto-pick by motion class
    name = CAMERA_LORA_BY_MOTION_CLASS.get(shot.motion_class)
    if name is None:
        LOG.info(f"[{shot.id}] Unknown motion_class '{shot.motion_class}' — no camera LoRA")
        return None
    p = loras_dir / name
    if not p.exists():
        LOG.info(f"[{shot.id}] Camera LoRA for '{shot.motion_class}' not downloaded ({p.name}) — skipping")
        return None
    return p


def _build_loras(
    shot: Shot,
    ic_union_lora: Path,
    loras_dir: Path,
) -> list[LoraPathStrengthAndSDOps]:
    loras: list[LoraPathStrengthAndSDOps] = [
        LoraPathStrengthAndSDOps(str(ic_union_lora), DEFAULT_IC_LORA_STRENGTH, LTXV_LORA_COMFY_RENAMING_MAP),
    ]
    cam = _pick_camera_lora(shot, loras_dir)
    if cam is not None:
        loras.append(
            LoraPathStrengthAndSDOps(str(cam), DEFAULT_CAMERA_LORA_STRENGTH, LTXV_LORA_COMFY_RENAMING_MAP)
        )
    for path, strength in shot.extra_loras:
        resolved = path if Path(path).is_absolute() else str(loras_dir / path)
        loras.append(LoraPathStrengthAndSDOps(resolved, strength, LTXV_LORA_COMFY_RENAMING_MAP))
    return loras


def _extract_last_frame(video_path: Path, out_png: Path) -> None:
    """Pull the last frame of a mp4 as a PNG using ffmpeg. Used for shot-to-shot continuity."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-sseof", "-0.5", "-i", str(video_path),
            "-vframes", "1", "-update", "1",
            str(out_png),
        ],
        check=True,
    )


def _build_images(
    shot: Shot,
    prev_last_frame_png: Path | None,
) -> list[ImageConditioningInput]:
    """Frame-0 anchor (hero or prev-shot last frame) + optional frame-(N-1) anchor (hero_end)."""
    images: list[ImageConditioningInput] = []
    hero = shot.source / "hero.png"
    if hero.exists():
        images.append(ImageConditioningInput(path=str(hero), frame_idx=0, strength=shot.hero_strength))
    if prev_last_frame_png is not None and prev_last_frame_png.exists():
        # Continuity: prefer prev-shot last frame at frame_idx=0 over hero.png.
        images = [ImageConditioningInput(path=str(prev_last_frame_png), frame_idx=0, strength=shot.prev_last_frame_strength)]
    # End-frame keyframe pin: ICLora's combined_image_conditionings routes frame_idx>0 as
    # VideoConditionByKeyframeIndex (soft attention guide, not a hard latent replace).
    hero_end = shot.source / "hero_end.png"
    if hero_end.exists():
        images.append(
            ImageConditioningInput(path=str(hero_end), frame_idx=shot.num_frames - 1, strength=shot.hero_end_strength)
        )
    return images


@torch.inference_mode()
def run_shot(
    shot: Shot,
    pipeline: ICLoraPipeline,
    output_dir: Path,
    prev_last_frame_png: Path | None,
    use_matte: bool = True,
    use_normals: bool = True,
    temporal_upscale: bool = False,
) -> Path:
    w, h = shot.resolution
    depth = shot.source / "depth.mp4"
    matte = shot.source / "matte.mp4"
    normal = shot.source / "normal.mp4"
    if not depth.exists():
        raise FileNotFoundError(f"{shot.id}: depth.mp4 not found at {depth}")

    mask_tensor: torch.Tensor | None = None
    mask_strength = 1.0
    if use_matte and matte.exists():
        mask_strength = shot.matte_strength
        mask_tensor = _load_mask_video(str(matte), height=h // 2, width=w // 2, num_frames=shot.num_frames)

    images = _build_images(shot, prev_last_frame_png)

    # Stack video-conditioning signals: depth first, then normals if present.
    # IC-LoRA-Union-Control was trained jointly on depth + normals + canny,
    # so both contribute to the geometric reference latent.
    video_conditioning: list[tuple[str, float]] = [(str(depth), shot.depth_strength)]
    normals_attached = False
    if use_normals and normal.exists() and shot.normal_strength > 0:
        video_conditioning.append((str(normal), shot.normal_strength))
        normals_attached = True

    # Temporal upscale doubles pixel-frame count (2N-1) and requires doubled fps.
    effective_frames = 2 * shot.num_frames - 1 if temporal_upscale else shot.num_frames
    effective_fps = shot.fps * 2 if temporal_upscale else shot.fps

    LOG.info(
        f"[{shot.id}] Generating {w}x{h}@{shot.fps}fps, {shot.num_frames} frames, "
        f"seed={shot.seed}, motion={shot.motion_class}, depth_strength={shot.depth_strength}, "
        f"normals={'on@' + str(shot.normal_strength) if normals_attached else 'off'}, "
        f"matte_mask={'on' if mask_tensor is not None else 'off'}, "
        f"images={len(images)}, "
        f"temporal_upscale={'on → ' + str(effective_frames) + 'f@' + str(effective_fps) + 'fps' if temporal_upscale else 'off'}"
    )

    tiling_config = TilingConfig.default()
    video_chunks_number = get_video_chunks_number(effective_frames, tiling_config)

    video, audio = pipeline(
        prompt=shot.prompt,
        seed=shot.seed,
        height=h,
        width=w,
        num_frames=shot.num_frames,
        frame_rate=shot.fps,
        images=images,
        video_conditioning=video_conditioning,
        enhance_prompt=shot.enhance_prompt,
        tiling_config=tiling_config,
        conditioning_attention_strength=mask_strength,
        skip_stage_2=shot.skip_stage_2,
        conditioning_attention_mask=mask_tensor,
    )

    out_path = output_dir / f"{shot.id}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encode_video(
        video=video,
        fps=effective_fps,
        audio=audio,
        output_path=str(out_path),
        video_chunks_number=video_chunks_number,
    )
    LOG.info(f"[{shot.id}] Wrote {out_path}")
    return out_path


def _stitch(shot_outputs: list[Path], final_path: Path) -> None:
    if len(shot_outputs) == 1:
        shutil.copy(shot_outputs[0], final_path)
        return
    concat_list = final_path.with_suffix(".concat.txt")
    concat_list.write_text("".join(f"file '{p.resolve()}'\n" for p in shot_outputs))
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_list),
            "-c", "copy", str(final_path),
        ],
        check=True,
    )
    concat_list.unlink()
    LOG.info(f"Stitched {len(shot_outputs)} shots → {final_path}")


def _load_manifest(manifest_path: Path) -> tuple[list[Shot], Path, dict[str, Any]]:
    with manifest_path.open() as f:
        data = json.load(f)
    manifest_root = manifest_path.parent
    output_dir = (manifest_root / data["output_dir"]).resolve()
    defaults = data.get("defaults", {})
    shots = [_resolve_shot(s, defaults, manifest_root) for s in data["shots"]]
    return shots, output_dir, defaults


def _synthesize_single_shot_manifest(
    shot_dir: Path,
    prompt: str,
    output_dir: Path,
    seed: int,
) -> tuple[list[Shot], Path]:
    """Build a one-shot manifest in-memory from a shot directory + prompt."""
    shot_dir = shot_dir.resolve()
    shot_dict = {
        "id": shot_dir.name,
        "prompt": prompt,
        "source": str(shot_dir),
        "seed": seed,
    }
    # Pass shot_dir.parent as manifest_root; since source is absolute, the join yields the absolute path unchanged.
    shot = _resolve_shot(shot_dict, defaults={}, manifest_root=shot_dir.parent)
    return [shot], output_dir.resolve()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")

    parser = argparse.ArgumentParser(description="Run LTX-2 on Blender-exported shots.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--manifest", type=Path, help="Path to a shots.json manifest.")
    mode.add_argument("--shot-dir", type=Path, help="Single-shot mode: a directory with depth.mp4/hero.png/camera.json.")

    parser.add_argument("--prompt", type=str, help="(single-shot) Prompt text. If omitted, reads <shot-dir>/prompt.txt.")
    parser.add_argument("--output-dir", type=Path, help="(single-shot) Where to write the mp4. Default: renders/<id>_out.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)

    parser.add_argument("--models-root", type=Path, default=Path("models"),
                        help="Directory containing ltx/ and loras/ (default: ./models).")
    parser.add_argument("--gemma-root", type=Path, default=None,
                        help="Gemma text-encoder root (default: <models-root>/gemma).")
    parser.add_argument(
        "--distilled-checkpoint", type=str,
        default="ltx-2.3-22b-distilled-1.1.safetensors",
        help="Distilled checkpoint filename under <models-root>/ltx",
    )
    parser.add_argument(
        "--spatial-upsampler", type=str,
        default="ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
        help="Spatial upsampler filename under <models-root>/ltx",
    )
    parser.add_argument(
        "--ic-union-lora", type=str,
        default="ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors",
        help="IC-LoRA-Union-Control filename under <models-root>/loras",
    )
    parser.add_argument(
        "--no-matte", action="store_true",
        help="Ignore matte.mp4 even when present (full-frame depth attention).",
    )
    parser.add_argument(
        "--no-camera-lora", action="store_true",
        help="Skip the motion-class camera LoRA. Useful when LoRA architecture doesn't match base checkpoint.",
    )
    parser.add_argument(
        "--no-normals", action="store_true",
        help="Ignore normal.mp4 even when present. Default is to stack normals with depth "
             "via IC-LoRA-Union-Control's joint depth+normal conditioning.",
    )
    parser.add_argument(
        "--temporal-upscaler", type=str, default=None,
        help="Filename (under <models-root>/ltx) of the temporal upscaler weights. When set, "
             "the video latent is 2× upsampled along time before VAE decode, yielding "
             "2N-1 pixel frames at 2× fps (same clip duration, smoother motion). "
             "Example: ltx-2.3-temporal-upscaler-x2-1.0.safetensors",
    )

    args = parser.parse_args()
    models_root = args.models_root.resolve()
    ltx_dir = models_root / "ltx"
    loras_dir = models_root / "loras"
    gemma_root = (args.gemma_root or (models_root / "gemma")).resolve()
    distilled_ckpt = ltx_dir / args.distilled_checkpoint
    upscaler = ltx_dir / args.spatial_upsampler
    ic_union_lora = loras_dir / args.ic_union_lora
    temporal_upsampler_path: Path | None = None
    if args.temporal_upscaler:
        temporal_upsampler_path = ltx_dir / args.temporal_upscaler

    for p in [distilled_ckpt, upscaler, ic_union_lora, gemma_root]:
        if not p.exists():
            raise FileNotFoundError(f"Required model not found: {p}")
    if temporal_upsampler_path is not None and not temporal_upsampler_path.exists():
        raise FileNotFoundError(f"Temporal upsampler not found: {temporal_upsampler_path}")

    if args.manifest:
        shots, output_dir, _ = _load_manifest(args.manifest)
    else:
        prompt = _load_shot_prompt(args.shot_dir, args.prompt)
        out_dir = args.output_dir or (args.shot_dir.parent / f"{args.shot_dir.name}_out")
        shots, output_dir = _synthesize_single_shot_manifest(args.shot_dir, prompt, out_dir, args.seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    shots_by_id: dict[str, Shot] = {s.id: s for s in shots}
    outputs_by_id: dict[str, Path] = {}
    shot_outputs: list[Path] = []

    for shot in shots:
        # Continuity: auto-default to previous shot id if not specified
        prev_last_frame_png: Path | None = None
        if shot.continuity is not None and shot.continuity in outputs_by_id:
            prev_out = outputs_by_id[shot.continuity]
            prev_last_frame_png = output_dir / f"_{shot.continuity}_last.png"
            _extract_last_frame(prev_out, prev_last_frame_png)

        if args.no_camera_lora:
            shot.camera_lora = ""
        loras = _build_loras(shot, ic_union_lora, loras_dir)
        # Fresh pipeline per shot so per-shot LoRA stacks are honored
        pipeline = ICLoraPipeline(
            distilled_checkpoint_path=str(distilled_ckpt),
            spatial_upsampler_path=str(upscaler),
            gemma_root=str(gemma_root),
            loras=loras,
        )
        # Optional temporal upscaler: wrap the video decoder so the latent is
        # 2× upsampled along time before VAE decode.
        if temporal_upsampler_path is not None:
            temporal_ups = VideoUpsampler(
                checkpoint_path=str(distilled_ckpt),
                upsampler_path=str(temporal_upsampler_path),
                dtype=pipeline.dtype,
                device=pipeline.device,
            )
            pipeline.video_decoder = _TemporalUpsamplingDecoder(pipeline.video_decoder, temporal_ups)

        out = run_shot(
            shot,
            pipeline,
            output_dir,
            prev_last_frame_png,
            use_matte=not args.no_matte,
            use_normals=not args.no_normals,
            temporal_upscale=temporal_upsampler_path is not None,
        )
        outputs_by_id[shot.id] = out
        shot_outputs.append(out)
        del pipeline
        torch.cuda.empty_cache()

    if len(shot_outputs) > 1:
        final = output_dir / "final.mp4"
        _stitch(shot_outputs, final)


if __name__ == "__main__":
    main()
