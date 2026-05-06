"""LTX-2 FastAPI — single-shot video generation over multipart/form-data.

Mirrors the shape of `wan22-blender-bridge/api/server.py` but targets LTX-2's
ICLoraPipeline directly (no ComfyUI). Pipeline weights are constructed at
startup; per-stage GPU allocation still happens per-request via the
`gpu_model()` lifecycle.

Endpoints:
  GET  /health                            — pipeline + GPU status
  POST /generate (multipart/form-data)    — single-shot LTX render → mp4

Request fields (POST /generate):
  hero_start    : UploadFile  REQUIRED   PNG/JPG, frame-0 hard pin
  depth_video   : UploadFile  REQUIRED   mp4, IC-LoRA-Union-Control depth conditioning
  prompt        : str         REQUIRED
  hero_end      : UploadFile  optional   PNG/JPG, frame-(N-1) soft pin (validated in exp-014)
  width         : int         default 1536, must be multiple of 64
  height        : int         default 1024, must be multiple of 64
  duration_seconds : float    default 5.0
  fps           : int         default 16
  num_frames    : int         optional override (must satisfy (N-1) % 4 == 0)
  seed          : int         optional, default random
  depth_strength    : float   default 1.0
  hero_strength     : float   default 1.0
  hero_end_strength : float   default 1.0  (only used if hero_end is provided)
  enhance_prompt    : bool    default False

Returns: video/mp4 file response.

GPU is single-tenant: one in-flight job at a time (asyncio.Lock). Wall-clock
is dominated by per-stage 22B-checkpoint reloads — expect ~12-14 min for
a 5-second clip at 1536×1024 on RTX PRO 6000 Blackwell.
"""
from __future__ import annotations

import asyncio
import logging
import os
import random
import shutil
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
from ltx_pipelines.ic_lora import ICLoraPipeline
from ltx_pipelines.utils.args import ImageConditioningInput
from ltx_pipelines.utils.media_io import encode_video

LOG = logging.getLogger("ltx_blender_bridge.api")

# ---------------------------------------------------------------------------
# Config (env-overridable)
# ---------------------------------------------------------------------------
MODELS_ROOT = Path(os.getenv("LTX_MODELS_ROOT", "/home/ubuntu/mixar/explore/LTX-2/models"))
LTX_DIR = MODELS_ROOT / "ltx"
LORAS_DIR = MODELS_ROOT / "loras"
GEMMA_ROOT = MODELS_ROOT / "gemma"
DISTILLED_CKPT = LTX_DIR / "ltx-2.3-22b-distilled-1.1.safetensors"
SPATIAL_UPSAMPLER = LTX_DIR / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors"
IC_UNION_LORA = LORAS_DIR / "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"

DEFAULT_DEPTH_STRENGTH = 1.0
DEFAULT_HERO_STRENGTH = 1.0
DEFAULT_HERO_END_STRENGTH = 1.0
DEFAULT_IC_LORA_STRENGTH = 1.0

JOBS_ROOT = Path(os.getenv("LTX_JOBS_ROOT", "/tmp/ltx_api_jobs"))
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

# Single-tenant GPU: serialise requests
_pipeline: ICLoraPipeline | None = None
_gpu_lock = asyncio.Lock()


# ---------------------------------------------------------------------------
# Lifespan: build pipeline once at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline
    for p in [DISTILLED_CKPT, SPATIAL_UPSAMPLER, IC_UNION_LORA, GEMMA_ROOT]:
        if not p.exists():
            raise FileNotFoundError(f"Required model not found: {p}")
    LOG.info("Building ICLoraPipeline (Gemma + LTX-22B + IC-LoRA-Union-Control)...")
    loras = [
        LoraPathStrengthAndSDOps(str(IC_UNION_LORA), DEFAULT_IC_LORA_STRENGTH, LTXV_LORA_COMFY_RENAMING_MAP),
    ]
    _pipeline = ICLoraPipeline(
        distilled_checkpoint_path=str(DISTILLED_CKPT),
        spatial_upsampler_path=str(SPATIAL_UPSAMPLER),
        gemma_root=str(GEMMA_ROOT),
        loras=loras,
    )
    LOG.info("Pipeline ready.")
    yield
    LOG.info("Shutting down; clearing pipeline.")
    _pipeline = None
    torch.cuda.empty_cache()


app = FastAPI(title="LTX-2 Blender Bridge API", version="0.1.0", lifespan=lifespan)

# CORS — open for dev; lock down via env or middleware swap before prod.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("LTX_CORS_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _snap_dims(w: int, h: int) -> tuple[int, int]:
    if w % 64 or h % 64:
        raise HTTPException(400, f"width and height must be multiples of 64; got {w}x{h}")
    return w, h


def _snap_frames(n: int) -> int:
    if n < 1:
        raise HTTPException(400, "num_frames must be >= 1")
    if (n - 1) % 4 != 0:
        raise HTTPException(400, f"num_frames must satisfy (N-1) % 4 == 0; got {n}")
    return n


async def _save_upload(f: UploadFile, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as out:
        while chunk := await f.read(1 << 20):
            out.write(chunk)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    pipeline_ready = _pipeline is not None
    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    free_b, total_b = (0, 0)
    if gpu_count > 0:
        free_b, total_b = torch.cuda.mem_get_info(0)
    return {
        "ok": pipeline_ready,
        "pipeline_ready": pipeline_ready,
        "gpu_count": gpu_count,
        "gpu_free_mib": free_b // (1 << 20),
        "gpu_total_mib": total_b // (1 << 20),
        "lock_held": _gpu_lock.locked(),
        "models_root": str(MODELS_ROOT),
    }


@app.post("/generate")
async def generate(
    hero_start: UploadFile = File(..., description="Frame-0 hard pin (PNG/JPG)"),
    depth_video: UploadFile = File(..., description="Depth control mp4"),
    prompt: str = Form(...),
    hero_end: Optional[UploadFile] = File(None, description="Frame-(N-1) soft pin (PNG/JPG)"),
    negative_prompt: str = Form(""),
    width: int = Form(1536),
    height: int = Form(1024),
    duration_seconds: float = Form(5.0),
    fps: int = Form(16),
    num_frames: Optional[int] = Form(None),
    seed: Optional[int] = Form(None),
    depth_strength: float = Form(DEFAULT_DEPTH_STRENGTH),
    hero_strength: float = Form(DEFAULT_HERO_STRENGTH),
    hero_end_strength: float = Form(DEFAULT_HERO_END_STRENGTH),
    enhance_prompt: bool = Form(False),
):
    if _pipeline is None:
        raise HTTPException(503, "Pipeline not loaded yet")

    # Validate / snap
    w, h = _snap_dims(width, height)
    if num_frames is None:
        # Snap to NEAREST 4N+1 (rounding down would lose ~250ms on 5s @ 16fps).
        n_target = max(1, int(round(duration_seconds * fps)))
        n_low = ((n_target - 1) // 4) * 4 + 1
        n_high = n_low + 4
        n = n_low if (n_target - n_low) <= (n_high - n_target) else n_high
    else:
        n = num_frames
    n = _snap_frames(n)
    job_seed = seed if seed is not None else random.randint(1, 2**31 - 1)

    # Stage uploads in a per-job dir
    job_id = uuid.uuid4().hex[:12]
    job_dir = JOBS_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    try:
        hero_path = job_dir / f"hero{Path(hero_start.filename or '.png').suffix or '.png'}"
        await _save_upload(hero_start, hero_path)
        depth_path = job_dir / f"depth{Path(depth_video.filename or '.mp4').suffix or '.mp4'}"
        await _save_upload(depth_video, depth_path)

        images = [ImageConditioningInput(path=str(hero_path), frame_idx=0, strength=hero_strength)]
        if hero_end is not None:
            hero_end_path = job_dir / f"hero_end{Path(hero_end.filename or '.png').suffix or '.png'}"
            await _save_upload(hero_end, hero_end_path)
            images.append(
                ImageConditioningInput(path=str(hero_end_path), frame_idx=n - 1, strength=hero_end_strength)
            )

        out_path = job_dir / "output.mp4"
        video_conditioning = [(str(depth_path), depth_strength)]

        LOG.info(
            f"[{job_id}] generate {w}x{h}@{fps}fps, {n} frames, seed={job_seed}, "
            f"images={len(images)}, depth_strength={depth_strength}"
        )

        async with _gpu_lock:
            await asyncio.get_running_loop().run_in_executor(
                None,
                _run_pipeline_sync,
                _pipeline,
                prompt,
                negative_prompt,
                job_seed,
                w, h, n, fps,
                images,
                video_conditioning,
                enhance_prompt,
                out_path,
            )

        return FileResponse(
            out_path,
            media_type="video/mp4",
            filename=f"{job_id}.mp4",
            headers={
                "X-Job-Id": job_id,
                "X-Seed": str(job_seed),
                "X-Frames": str(n),
                "X-Resolution": f"{w}x{h}",
                "X-FPS": str(fps),
            },
        )
    except HTTPException:
        # Surface validation errors verbatim; clean up staging.
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    except Exception as e:
        LOG.exception(f"[{job_id}] generation failed")
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(500, f"Generation failed: {e}")


def _run_pipeline_sync(
    pipeline: ICLoraPipeline,
    prompt: str,
    negative_prompt: str,
    seed: int,
    width: int,
    height: int,
    num_frames: int,
    fps: int,
    images: list[ImageConditioningInput],
    video_conditioning: list[tuple[str, float]],
    enhance_prompt: bool,
    out_path: Path,
) -> None:
    """Blocking GPU work. Called inside a thread executor so the event loop stays free."""
    with torch.inference_mode():
        tiling_config = TilingConfig.default()
        video_chunks_number = get_video_chunks_number(num_frames, tiling_config)
        video, audio = pipeline(
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=fps,
            images=images,
            video_conditioning=video_conditioning,
            enhance_prompt=enhance_prompt,
            tiling_config=tiling_config,
        )
        encode_video(
            video=video,
            fps=fps,
            audio=audio,
            output_path=str(out_path),
            video_chunks_number=video_chunks_number,
        )
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CLI entry: `ltx-blender-api`
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
    ap = argparse.ArgumentParser(description="Run the LTX-2 FastAPI server.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.getenv("LTX_API_PORT", 8183)))
    ap.add_argument("--workers", type=int, default=1, help="Single GPU; do not raise.")
    args = ap.parse_args()
    uvicorn.run(
        "ltx_blender_bridge.api.server:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="info",
    )


if __name__ == "__main__":
    main()
