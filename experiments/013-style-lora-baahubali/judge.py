"""Automated judge for the Baahubali style LoRA.

Compares generated video keyframes against reference frames from the Baahubali
teaser via multiple objective metrics:
- Mean HSV per channel
- Saturation distribution (Baahubali is highly saturated)
- Contrast (std of luminance)
- HSV histogram distance (Hellinger) — overall palette similarity
- Edge density proxy (atmospheric haze tends to lower this)

Writes:
- judge.json with per-video metrics and verdict
- thumbnails/judge_<video_name>_f{1..5}.jpg for side-by-side eyeball

Usage:
    .venv/bin/python experiments/013-style-lora-baahubali/judge.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import av
import numpy as np
from PIL import Image


ROOT = Path("/home/satyam/explore/mx-video/LTX-2")
EXP = ROOT / "experiments/013-style-lora-baahubali"
REFERENCE_FRAMES_DIR = EXP / "reference_frames"
THUMBS = EXP / "thumbnails"


def _load_image(path: Path) -> np.ndarray:
    """Return HxWx3 uint8 RGB."""
    img = Image.open(path).convert("RGB")
    return np.array(img)


def _extract_keyframes(video_path: Path, n: int = 5) -> list[np.ndarray]:
    c = av.open(str(video_path))
    s = c.streams.video[0]
    duration = float(s.duration * s.time_base) if s.duration else 0.0
    fps = float(s.average_rate) if s.average_rate else 24.0
    times = np.linspace(0, max(0.0, duration - 1.0 / fps), n)
    frames = []
    for t in times:
        c.seek(int(t / float(s.time_base)), any_frame=False, backward=True, stream=s)
        for frame in c.decode(s):
            frames.append(frame.to_ndarray(format="rgb24"))
            break
    c.close()
    return frames


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """rgb uint8 HxWx3 → hsv float HxWx3, h in [0, 360), s/v in [0, 1]."""
    r, g, b = rgb[..., 0] / 255.0, rgb[..., 1] / 255.0, rgb[..., 2] / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    v = mx
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-12), 0)
    diff = mx - mn + 1e-12
    h = np.zeros_like(mx)
    h = np.where((mx == r) & (mx != mn), (60.0 * ((g - b) / diff) + 360.0) % 360.0, h)
    h = np.where((mx == g) & (mx != mn), 60.0 * ((b - r) / diff) + 120.0, h)
    h = np.where((mx == b) & (mx != mn), 60.0 * ((r - g) / diff) + 240.0, h)
    return np.stack([h, s, v], axis=-1)


def _hsv_histogram(frames: list[np.ndarray], bins: tuple[int, int, int] = (36, 16, 16)) -> np.ndarray:
    """Stack frames → hsv histogram. Normalized to sum to 1."""
    stack = np.stack([rgb_to_hsv(f) for f in frames], axis=0)
    h, s, v = stack[..., 0], stack[..., 1], stack[..., 2]
    hist, _ = np.histogramdd(
        np.stack([h.ravel() / 360.0, s.ravel(), v.ravel()], axis=-1),
        bins=bins,
        range=[(0, 1), (0, 1), (0, 1)],
    )
    hist = hist / (hist.sum() + 1e-12)
    return hist


def _hellinger_distance(p: np.ndarray, q: np.ndarray) -> float:
    """In [0, 1]. 0 = identical, 1 = orthogonal distributions."""
    return float(np.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))


def _edge_density(frames: list[np.ndarray]) -> float:
    """Mean gradient magnitude normalized per pixel. Atmospheric haze reduces this."""
    total = 0.0
    count = 0
    for f in frames:
        g = f.mean(axis=-1).astype(np.float32)
        gx = np.abs(np.diff(g, axis=1, prepend=g[:, :1]))
        gy = np.abs(np.diff(g, axis=0, prepend=g[:1, :]))
        total += float((gx + gy).mean())
        count += 1
    return total / max(count, 1)


def _stats_for_frames(frames: list[np.ndarray]) -> dict:
    hsv = np.stack([rgb_to_hsv(f) for f in frames], axis=0)
    return {
        "mean_hue_deg": float(hsv[..., 0].mean()),
        "mean_sat": float(hsv[..., 1].mean()),
        "mean_val": float(hsv[..., 2].mean()),
        "std_val": float(hsv[..., 2].std()),  # contrast proxy
        "sat_95pct": float(np.percentile(hsv[..., 1], 95)),
        "edge_density": _edge_density(frames),
    }


def _save_thumbnails(frames: list[np.ndarray], prefix: str, width: int = 480) -> list[Path]:
    THUMBS.mkdir(parents=True, exist_ok=True)
    out = []
    for i, f in enumerate(frames, 1):
        im = Image.fromarray(f)
        # keep aspect
        ratio = width / im.size[0]
        im = im.resize((width, int(im.size[1] * ratio)), Image.LANCZOS)
        p = THUMBS / f"{prefix}_f{i}.jpg"
        im.save(p, quality=85)
        out.append(p)
    return out


def verdict_label(score: float) -> str:
    # Hellinger ∈ [0, 1]. Lower = more similar.
    if score < 0.35:
        return "strong style match"
    if score < 0.55:
        return "partial style match"
    if score < 0.75:
        return "weak style match"
    return "no meaningful style match"


def judge() -> dict:
    # Reference: all extracted teaser thumbnails (skipping black title cards)
    ref_paths = [
        p for p in sorted(REFERENCE_FRAMES_DIR.glob("f*.jpg"))
        if p.stem not in {"f1", "f12"}  # f1 and f12 are text-only title cards
    ]
    ref_frames = [_load_image(p) for p in ref_paths]
    print(f"loaded {len(ref_frames)} reference frames")

    ref_stats = _stats_for_frames(ref_frames)
    ref_hist = _hsv_histogram(ref_frames)
    _save_thumbnails(ref_frames[:5], "reference")

    # Videos to judge
    videos_to_judge: list[tuple[str, Path]] = []
    for name, rel_out_dir in [
        ("with_trigger", "out_baahubali_trigger"),
        ("without_trigger", "out_baahubali_no_trigger"),
        ("control_no_lora", "out_control_no_lora"),
    ]:
        mp4_dir = EXP / rel_out_dir
        if not mp4_dir.is_dir():
            print(f"  skip {name}: {mp4_dir} not found")
            continue
        for mp4 in mp4_dir.glob("*.mp4"):
            videos_to_judge.append((name, mp4))
            break  # one per condition
    # Bonus pure-T2V runs (dev + style LoRA, no depth control)
    for name in ["warrior_on_cliff", "palace_throne", "epic_battle"]:
        mp4 = EXP / "bonus_text_to_video" / f"{name}.mp4"
        if mp4.exists():
            videos_to_judge.append((f"t2v_{name}", mp4))

    report: dict = {
        "reference": {
            "num_frames": len(ref_frames),
            "stats": ref_stats,
        },
        "videos": {},
    }

    for name, mp4 in videos_to_judge:
        try:
            frames = _extract_keyframes(mp4, n=5)
        except Exception as e:  # noqa: BLE001
            report["videos"][name] = {"error": str(e), "source": str(mp4)}
            continue

        _save_thumbnails(frames, f"{name}")
        stats = _stats_for_frames(frames)
        hist = _hsv_histogram(frames)
        hellinger = _hellinger_distance(hist, ref_hist)

        def abs_delta(key: str) -> float:
            return abs(stats[key] - ref_stats[key])

        report["videos"][name] = {
            "source": str(mp4),
            "stats": stats,
            "deltas_vs_reference": {
                "hue": abs_delta("mean_hue_deg"),
                "saturation": abs_delta("mean_sat"),
                "value": abs_delta("mean_val"),
                "contrast": abs_delta("std_val"),
                "sat_95pct": abs_delta("sat_95pct"),
                "edge_density": abs_delta("edge_density"),
            },
            "hsv_hellinger_distance": hellinger,
            "verdict": verdict_label(hellinger),
        }

    out_path = EXP / "judge.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out_path}")
    return report


if __name__ == "__main__":
    r = judge()
    for name, info in r["videos"].items():
        if "error" in info:
            print(f"  {name}: ERROR {info['error']}")
            continue
        print(
            f"  {name}: hellinger={info['hsv_hellinger_distance']:.3f}  → {info['verdict']}"
        )
