"""Metrics for exp-014 LTX fortress port — apples-to-apples vs wan22 exp-003.

Mirrors wan22 process.md §7 tables:
  7.1 per-shot start MAE vs hero, end MAE vs hero_end
  7.2 boundary MAE between shots (last frame N vs first frame N+1)
  7.3 stitched-video boundary MAE
  7.4 hero palette drift across the 4 distinct heros
  7.5 output palette drift across shot mid-frames
"""
from __future__ import annotations
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image

ROOT = Path("/home/ubuntu/mixar/explore/LTX-2")
OUT_DIR = ROOT / "experiments/014-fortress-multi-shot-ltx-port/outputs"
SHOT_DIRS = [ROOT / f"renders/fortress_multi/shot_{n:02d}" for n in (1, 2, 3)]
HERO_FILES = [
    SHOT_DIRS[0] / "hero.png",       # = hero_start_1
    SHOT_DIRS[0] / "hero_end.png",   # = hero_end_1 = shot_02/hero.png
    SHOT_DIRS[1] / "hero_end.png",   # = hero_end_2 = shot_03/hero.png
    SHOT_DIRS[2] / "hero_end.png",   # = hero_end_3
]
HERO_NAMES = ["hero_start_1", "hero_end_1", "hero_end_2", "hero_end_3"]
SHOT_OUTPUTS = [OUT_DIR / f"shot_{n:02d}.mp4" for n in (1, 2, 3)]
STITCHED = OUT_DIR / "final.mp4"


def decode_frames(path: Path, count: int | None = None) -> list[np.ndarray]:
    frames = []
    c = av.open(str(path))
    for i, fr in enumerate(c.decode(video=0)):
        frames.append(np.array(fr.to_image()))
        if count is not None and i + 1 >= count:
            break
    c.close()
    return frames


def all_frames(path: Path) -> list[np.ndarray]:
    return decode_frames(path)


def mae(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        # resize b to a's shape if needed (LTX may differ slightly)
        from PIL import Image as _I
        b = np.array(_I.fromarray(b).resize((a.shape[1], a.shape[0]), _I.LANCZOS))
    return float(np.abs(a.astype(np.int32) - b.astype(np.int32)).mean())


def hist_corr(a: np.ndarray, b: np.ndarray) -> float:
    """RGB histogram Pearson correlation, OpenCV-style."""
    ha = np.concatenate([np.histogram(a[..., i], bins=64, range=(0, 255))[0] for i in range(3)]).astype(np.float64)
    hb = np.concatenate([np.histogram(b[..., i], bins=64, range=(0, 255))[0] for i in range(3)]).astype(np.float64)
    ha /= ha.sum() or 1
    hb /= hb.sum() or 1
    if ha.std() == 0 or hb.std() == 0:
        return 0.0
    return float(np.corrcoef(ha, hb)[0, 1])


def main() -> None:
    print("=" * 78)
    print("Experiment 014 — LTX fortress 3-shot port — metrics")
    print("=" * 78)

    # Load heros
    heros = [np.array(Image.open(p).convert("RGB")) for p in HERO_FILES]
    print(f"Hero resolution: {heros[0].shape}")
    print()

    # 7.1 per-shot start/end MAE
    print("§ 7.1  per-shot endpoint MAE")
    print(f"{'shot':>4} {'start MAE':>10} {'end MAE':>10}")
    per_shot = []
    for n, shot_out in enumerate(SHOT_OUTPUTS, 1):
        frames = all_frames(shot_out)
        start_hero = np.array(Image.open(SHOT_DIRS[n - 1] / "hero.png").convert("RGB"))
        end_hero = np.array(Image.open(SHOT_DIRS[n - 1] / "hero_end.png").convert("RGB"))
        s = mae(start_hero, frames[0])
        e = mae(end_hero, frames[-1])
        per_shot.append((s, e, len(frames)))
        print(f"{n:>4} {s:>10.2f} {e:>10.2f}  ({len(frames)} frames)")
    print()

    # 7.2 boundary MAE: last frame of N vs first frame of N+1 (raw shot files)
    print("§ 7.2  boundary MAE (last of shot N vs first of shot N+1, raw shot mp4s)")
    boundary = []
    for n in range(2):
        a_last = all_frames(SHOT_OUTPUTS[n])[-1]
        b_first = all_frames(SHOT_OUTPUTS[n + 1])[0]
        m = mae(a_last, b_first)
        boundary.append(m)
        print(f"  shot {n+1} end ↔ shot {n+2} start = {m:.2f}")
    print()

    # 7.3 stitched-video boundary frames
    if STITCHED.exists():
        print("§ 7.3  stitched-video boundary MAE")
        sf = all_frames(STITCHED)
        print(f"  stitched.mp4: {len(sf)} frames @ {sf[0].shape[1]}x{sf[0].shape[0]}")
        # Boundaries at frame 80→81 (shot 1 end → shot 2 start) and 160→161
        for label, idx in [("frame 80↔81", 80), ("frame 160↔161", 160)]:
            if idx + 1 < len(sf):
                m = mae(sf[idx], sf[idx + 1])
                print(f"  {label}: {m:.2f}")
        print()
    else:
        print("§ 7.3  stitched.mp4 not present — skipped")
        print()

    # 7.4 hero palette drift
    print("§ 7.4  hero palette drift across the 4 distinct heros")
    print(f"{'name':<14} {'mean L':>7} {'L drift':>8} {'hist corr vs hero 1':>22}")
    h1 = heros[0]
    L1 = h1.mean()
    for name, h in zip(HERO_NAMES, heros):
        L = h.mean()
        c = hist_corr(h1, h)
        print(f"{name:<14} {L:>7.1f} {L - L1:>+8.2f} {c:>22.4f}")
    print()

    # 7.5 output palette drift across shot mid-frames
    print("§ 7.5  output palette drift across shot mid-frames (frame 40 of each shot)")
    print(f"{'shot':>4} {'mean L':>7} {'hist corr vs shot 1 frame 40':>30}")
    f40s = [all_frames(p)[40] if len(all_frames(p)) > 40 else None for p in SHOT_OUTPUTS]
    base = f40s[0]
    for n, fr in enumerate(f40s, 1):
        if fr is None:
            print(f"{n:>4}   (no frame 40)")
            continue
        L = fr.mean()
        c = hist_corr(base, fr)
        print(f"{n:>4} {L:>7.1f} {c:>30.4f}")
    print()
    print("=" * 78)


if __name__ == "__main__":
    main()
