# LTX-2 Blender Bridge — HTTP API

FastAPI wrapper around `ltx_pipelines.ic_lora.ICLoraPipeline`. Single-shot LTX video generation over `multipart/form-data`. Designed for frontend integration; mirrors the request shape of the wan22-blender-bridge API.

**Service**: hosted by `ltx-blender-api` CLI. Default `0.0.0.0:8183`. Single-tenant GPU; one in-flight generation at a time (asyncio.Lock).

## Run the server

```bash
cd /home/ubuntu/mixar/explore/LTX-2
uv run ltx-blender-api --host 0.0.0.0 --port 8183
```

Optional env:
- `LTX_MODELS_ROOT` (default `/home/ubuntu/mixar/explore/LTX-2/models`)
- `LTX_API_PORT` (overrides `--port`)
- `LTX_JOBS_ROOT` (default `/tmp/ltx_api_jobs`)
- `LTX_CORS_ORIGINS` (comma-separated; default `*`)

The pipeline is constructed at startup. Per-stage GPU weight loads happen lazily on the first `/generate` call (4-7 min on cold start; subsequent shots reuse warm page cache).

## Endpoints

### `GET /health`

```bash
curl http://localhost:8183/health
```

Response:
```json
{
  "ok": true,
  "pipeline_ready": true,
  "gpu_count": 1,
  "gpu_free_mib": 49939,
  "gpu_total_mib": 97250,
  "lock_held": false,
  "models_root": "/home/ubuntu/mixar/explore/LTX-2/models"
}
```

`lock_held: true` indicates a generation is in flight; further `/generate` calls will block until the current one finishes.

### `POST /generate` (multipart/form-data)

Generates one ≤ ~20-second LTX clip. Synchronous; the response body is the encoded mp4.

| Field | Type | Required | Default | Notes |
|---|---|---|---|---|
| `hero_start` | file (PNG/JPG) | yes | — | Frame-0 hard pin (`VideoConditionByLatentIndex`) |
| `depth_video` | file (mp4) | yes | — | IC-LoRA-Union-Control depth conditioning |
| `prompt` | string | yes | — | Text prompt |
| `hero_end` | file (PNG/JPG) | no | — | Frame-(N-1) soft pin (`VideoConditionByKeyframeIndex`) — recommended for clean shot endings |
| `negative_prompt` | string | no | `""` | |
| `width` | int | no | `1536` | Multiple of 64 |
| `height` | int | no | `1024` | Multiple of 64 |
| `duration_seconds` | float | no | `5.0` | Used to compute `num_frames` if not given explicitly |
| `fps` | int | no | `16` | |
| `num_frames` | int | no | auto | Must satisfy `(N-1) % 4 == 0` |
| `seed` | int | no | random | |
| `depth_strength` | float | no | `1.0` | |
| `hero_strength` | float | no | `1.0` | Strength of the start-pin |
| `hero_end_strength` | float | no | `1.0` | Strength of the end-pin (only used if `hero_end` is provided) |
| `enhance_prompt` | bool | no | `false` | |

Response: `200 OK`, `Content-Type: video/mp4`, body is the encoded video.

Response headers:
- `X-Job-Id`: 12-char hex
- `X-Seed`: seed used (matches request, or random if request omitted it)
- `X-Frames`: actual frame count after snapping
- `X-Resolution`: e.g. `1536x1024`
- `X-FPS`: e.g. `16`

Errors:
- `400` validation (bad dims, bad num_frames)
- `500` internal pipeline error (also writes traceback to server log)
- `503` pipeline not loaded yet (very brief startup window)

## Wall-clock expectations

On RTX PRO 6000 Blackwell (96 GB):
- **First request after server start**: ~12-14 min (Gemma + LTX-22B distilled + spatial upsampler all load fresh from disk per stage).
- **Subsequent requests**: ~12-14 min each (per-stage `gpu_model()` lifecycle reloads each component; page cache warm but each component still ~5 GB to push to GPU).
- **Single-tenant**: GPU lock means concurrent requests serialize. Build a queue on the frontend and surface progress via polling `/health` (`lock_held`).

## curl example — single-shot 5-second fortress

```bash
SRC=/home/ubuntu/mixar/explore/LTX-2/renders/fortress_multi_5shot_iter_2/shot_01

curl -X POST http://localhost:8183/generate \
  -F "hero_start=@$SRC/hero.png" \
  -F "hero_end=@$SRC/hero_end.png" \
  -F "depth_video=@$SRC/depth.mp4" \
  -F "prompt=Cinematic dolly through an ancient hilltop stone fortress, animated painterly style, warm sunset golden-hour lighting." \
  -F "width=1536" -F "height=1024" -F "duration_seconds=5.0" -F "fps=16" \
  -F "seed=137" \
  -o output.mp4
```

## TypeScript / fetch (browser or Node)

```ts
async function generate(opts: {
  heroStart: File | Blob,
  heroEnd?: File | Blob,
  depthVideo: File | Blob,
  prompt: string,
  width?: number,
  height?: number,
  durationSeconds?: number,
  fps?: number,
  seed?: number,
}): Promise<{ mp4: Blob, jobId: string, seed: string }> {
  const fd = new FormData();
  fd.append("hero_start", opts.heroStart);
  fd.append("depth_video", opts.depthVideo);
  fd.append("prompt", opts.prompt);
  if (opts.heroEnd)         fd.append("hero_end", opts.heroEnd);
  if (opts.width)           fd.append("width", String(opts.width));
  if (opts.height)          fd.append("height", String(opts.height));
  if (opts.durationSeconds) fd.append("duration_seconds", String(opts.durationSeconds));
  if (opts.fps)             fd.append("fps", String(opts.fps));
  if (opts.seed != null)    fd.append("seed", String(opts.seed));

  const res = await fetch("http://localhost:8183/generate", {
    method: "POST",
    body: fd,
    // NB: a single LTX shot takes 12-14 min on this hardware. Set a long client timeout.
    // (browsers don't expose request-level timeouts; rely on AbortController for cancellation.)
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);

  return {
    mp4: await res.blob(),
    jobId: res.headers.get("X-Job-Id") ?? "",
    seed:  res.headers.get("X-Seed") ?? "",
  };
}
```

## Python client

```python
import requests
from pathlib import Path

def generate(api: str, hero_start: Path, depth_video: Path, prompt: str,
             hero_end: Path | None = None, **opts) -> bytes:
    files = {
        "hero_start":  open(hero_start, "rb"),
        "depth_video": open(depth_video, "rb"),
    }
    if hero_end:
        files["hero_end"] = open(hero_end, "rb")
    data = {"prompt": prompt, **{k: str(v) for k, v in opts.items()}}
    r = requests.post(f"{api}/generate", files=files, data=data, timeout=30 * 60)
    r.raise_for_status()
    return r.content
```

## Concurrency notes for frontend

1. **One generation at a time** — `lock_held` in `/health` tells you whether a job is in flight. Build a frontend queue.
2. **No progress events yet** — current API is synchronous. If you need progress, poll `/health` to detect lock release; for fine-grained progress you'd need to wire SSE/WebSocket (TODO).
3. **CORS open by default** (`LTX_CORS_ORIGINS=*`); lock down before prod.
4. **Hero/depth files**: the server stages uploads into `LTX_JOBS_ROOT/<job_id>/` and cleans them up on error. Successful jobs leave their files behind for inspection — periodic cleanup is a frontend/ops responsibility.

## Known limitations / fix queue

- Frame-count snap rounds **down** to the nearest `4N+1` (`5s @ 16fps = 80 → 77 frames`). Should round to **nearest** (= 81). Filed for fix.
- No multi-shot endpoint. For chained shots, call `/generate` N times sequentially with byte-identical boundary heros.
- No async / webhook / job-id polling. Synchronous only.
- The runner's `_stitch()` ffmpeg-on-PATH bug doesn't affect this endpoint (we don't stitch); known issue lives in `runner.py`, not the API.
