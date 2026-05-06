"""5-shot LTX metrics + Bezier-keyframe motion-uniformity diagnostic.

Computes (mirroring exp-014 + adding the per-shot motion test):
  7.1  per-shot endpoint MAE (start vs hero_start, end vs hero_end)
  7.2  boundary MAE × 4 (raw shot mp4s)
  7.3  stitched-video boundary MAE × 4
  7.4  hero palette drift (1 → 6 distinct heros)
  7.5  output palette drift across shot mid-frames
  7.6  motion-uniformity diagnostic: per-frame depth-delta + output-delta per
       shot, argmax frames, correlation, BEZIER-CYCLE FLAG (mark frames where
       depth-delta is >2× the shot median = likely ease-cycle peak)
"""
from __future__ import annotations
from pathlib import Path

import av
import numpy as np
from PIL import Image

ROOT = Path("/home/ubuntu/mixar/explore/LTX-2")
EXP = ROOT / "experiments/015-fortress-multi-shot-5shot"
OUT_DIR = EXP / "outputs"
SHOT_DIRS = [ROOT / f"renders/fortress_multi_5shot/shot_{n:02d}" for n in (1, 2, 3, 4, 5)]
HERO_FILES = [
    SHOT_DIRS[0] / "hero.png",       # = hero_start_1
    SHOT_DIRS[0] / "hero_end.png",   # = hero_end_1 = shot_02/hero
    SHOT_DIRS[1] / "hero_end.png",   # = hero_end_2 = shot_03/hero
    SHOT_DIRS[2] / "hero_end.png",   # = hero_end_3 = shot_04/hero
    SHOT_DIRS[3] / "hero_end.png",   # = hero_end_4 = shot_05/hero
    SHOT_DIRS[4] / "hero_end.png",   # = hero_end_5
]
HERO_NAMES = ["hero_start_1", "hero_end_1", "hero_end_2", "hero_end_3", "hero_end_4", "hero_end_5"]
SHOT_OUTPUTS = [OUT_DIR / f"shot_{n:02d}.mp4" for n in (1, 2, 3, 4, 5)]
STITCHED = OUT_DIR / "final.mp4"


def all_frames(path: Path) -> list[np.ndarray]:
    fs = []
    c = av.open(str(path))
    for fr in c.decode(video=0):
        fs.append(np.asarray(fr.to_image()))
    c.close()
    return fs


def mae(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        from PIL import Image as _I
        b = np.asarray(_I.fromarray(b).resize((a.shape[1], a.shape[0]), _I.LANCZOS))
    return float(np.abs(a.astype(np.int32) - b.astype(np.int32)).mean())


def hist_corr(a: np.ndarray, b: np.ndarray) -> float:
    ha = np.concatenate([np.histogram(a[..., i], bins=64, range=(0, 255))[0] for i in range(3)]).astype(np.float64)
    hb = np.concatenate([np.histogram(b[..., i], bins=64, range=(0, 255))[0] for i in range(3)]).astype(np.float64)
    ha /= ha.sum() or 1
    hb /= hb.sum() or 1
    if ha.std() == 0 or hb.std() == 0:
        return 0.0
    return float(np.corrcoef(ha, hb)[0, 1])


def deltas(fs: list[np.ndarray]) -> list[float]:
    return [float(np.abs(fs[i].astype(np.int16) - fs[i - 1].astype(np.int16)).mean()) for i in range(1, len(fs))]


def main() -> None:
    print("=" * 80)
    print("Experiment 015 — 5-shot LTX fortress (Bezier-keyframe motion test) — metrics")
    print("=" * 80)

    heros = [np.array(Image.open(p).convert("RGB")) for p in HERO_FILES]
    print(f"Hero resolution: {heros[0].shape}")
    print()

    # 7.1 per-shot endpoint MAE
    print("§ 7.1  per-shot endpoint MAE")
    print(f"{'shot':>4} {'start MAE':>10} {'end MAE':>10}  frames")
    per_shot = []
    for n, shot_out in enumerate(SHOT_OUTPUTS, 1):
        if not shot_out.exists():
            print(f"  shot {n}: missing")
            continue
        frames = all_frames(shot_out)
        start_hero = np.array(Image.open(SHOT_DIRS[n - 1] / "hero.png").convert("RGB"))
        end_hero = np.array(Image.open(SHOT_DIRS[n - 1] / "hero_end.png").convert("RGB"))
        s = mae(start_hero, frames[0])
        e = mae(end_hero, frames[-1])
        per_shot.append((s, e, len(frames)))
        print(f"{n:>4} {s:>10.2f} {e:>10.2f}  ({len(frames)} frames)")
    print()

    # 7.2 boundary MAE: last of N vs first of N+1
    print("§ 7.2  boundary MAE (last of shot N vs first of shot N+1, raw shot mp4s)")
    for n in range(len(SHOT_OUTPUTS) - 1):
        if not SHOT_OUTPUTS[n].exists() or not SHOT_OUTPUTS[n + 1].exists():
            continue
        a_last = all_frames(SHOT_OUTPUTS[n])[-1]
        b_first = all_frames(SHOT_OUTPUTS[n + 1])[0]
        m = mae(a_last, b_first)
        print(f"  shot {n+1} end ↔ shot {n+2} start = {m:.2f}")
    print()

    # 7.3 stitched-video boundary
    if STITCHED.exists():
        print("§ 7.3  stitched-video boundary MAE")
        sf = all_frames(STITCHED)
        print(f"  stitched.mp4: {len(sf)} frames @ {sf[0].shape[1]}x{sf[0].shape[0]}")
        for label, idx in [("frame 80↔81", 80), ("frame 160↔161", 160), ("frame 240↔241", 240), ("frame 320↔321", 320)]:
            if idx + 1 < len(sf):
                print(f"  {label}: {mae(sf[idx], sf[idx + 1]):.2f}")
        print()

    # 7.4 hero palette drift
    print("§ 7.4  hero palette drift across the 6 distinct heros (vs hero_start_1)")
    print(f"{'hero':<14} {'mean L':>7} {'L drift':>8} {'hist corr':>11}")
    h1 = heros[0]
    L1 = h1.mean()
    for name, h in zip(HERO_NAMES, heros):
        L = h.mean()
        c = hist_corr(h1, h)
        print(f"{name:<14} {L:>7.1f} {L - L1:>+8.2f} {c:>11.4f}")
    print()

    # 7.5 output palette drift
    print("§ 7.5  output palette drift across shot mid-frames (frame 40 of each shot)")
    print(f"{'shot':>4} {'mean L':>7} {'hist corr vs shot 1 frame 40':>30}")
    f40s = []
    for p in SHOT_OUTPUTS:
        if not p.exists():
            f40s.append(None); continue
        fs = all_frames(p)
        f40s.append(fs[40] if len(fs) > 40 else None)
    base = f40s[0]
    for n, fr in enumerate(f40s, 1):
        if fr is None or base is None:
            print(f"{n:>4}   (missing)")
            continue
        L = fr.mean()
        c = hist_corr(base, fr)
        print(f"{n:>4} {L:>7.1f} {c:>30.4f}")
    print()

    # 7.6 motion-uniformity diagnostic — the Bezier hypothesis
    print("§ 7.6  motion-uniformity diagnostic (Bezier-cycle test)")
    print(f"{'shot':>4} {'src':<8} {'mean dlt':>10} {'median':>10} {'max':>10} {'argmax':>9} {'>2×med frames':>22}")
    print("-" * 80)
    for n in (1, 2, 3, 4, 5):
        dpath = ROOT / f"renders/fortress_multi_5shot/shot_{n:02d}/depth.mp4"
        opath = SHOT_OUTPUTS[n - 1]
        if not dpath.exists() or not opath.exists():
            print(f"  shot {n}: missing files")
            continue
        df = all_frames(dpath)
        of = all_frames(opath)
        dd = deltas(df)
        od = deltas(of)
        d_med = np.median(dd)
        o_med = np.median(od)
        # Frames whose depth-delta exceeds 2× the shot's median depth-delta = likely Bezier ease-cycle peaks
        bez_d = [i + 1 for i, v in enumerate(dd) if v > 2.0 * d_med]
        bez_o = [i + 1 for i, v in enumerate(od) if v > 2.0 * o_med]
        print(f"{n:>4} {'depth':<8} {np.mean(dd):>10.2f} {d_med:>10.2f} {np.max(dd):>10.2f} {int(np.argmax(dd) + 1):>9} {str(bez_d[:6]) + ('...' if len(bez_d) > 6 else ''):>22}")
        print(f"{n:>4} {'output':<8} {np.mean(od):>10.2f} {o_med:>10.2f} {np.max(od):>10.2f} {int(np.argmax(od) + 1):>9} {str(bez_o[:6]) + ('...' if len(bez_o) > 6 else ''):>22}")
    print()
    print("Interpretation: depth-delta peaks indicate the camera's fast-motion frames")
    print("(potential Bezier ease-out cycles). If output-delta argmax aligns with depth-delta argmax,")
    print("the model is faithfully tracking fast camera moves (= depth-driven, not model-side).")
    print("If output-delta has spikes WHERE depth is calm, the model is inventing motion (= bug).")
    print()
    print("=" * 80)


if __name__ == "__main__":
    main()
