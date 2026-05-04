"""Side-by-side comparison panels for exp-015.

Generates per-shot panels (frames 0/40/80) and a 5-up panel (frame 80 of each
shot). Saved under thumbnails/.

Also: per-shot tail comparison — last 16 frames of each shot in a 4×4 grid,
to visually check tail flicker (the Bezier hypothesis).
"""
from __future__ import annotations
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path("/home/ubuntu/mixar/explore/LTX-2")
EXP = ROOT / "experiments/015-fortress-multi-shot-5shot"
SHOTS = [EXP / "outputs" / f"shot_{n:02d}.mp4" for n in (1, 2, 3, 4, 5)]
PANEL_DIR = EXP / "thumbnails"
PANEL_DIR.mkdir(parents=True, exist_ok=True)


def frames_at(path: Path, indices: list[int]) -> list[np.ndarray]:
    out: dict[int, np.ndarray] = {}
    target = set(indices)
    c = av.open(str(path))
    for i, fr in enumerate(c.decode(video=0)):
        if i in target:
            out[i] = np.array(fr.to_image())
            target.discard(i)
            if not target:
                break
    c.close()
    return [out[i] for i in indices]


def label_image(arr: np.ndarray, label: str, w: int, h: int) -> np.ndarray:
    im = Image.fromarray(arr)
    scale = h / im.height
    im = im.resize((int(im.width * scale), h), Image.LANCZOS)
    if im.width != w:
        bg = Image.new("RGB", (w, h), (16, 16, 16))
        bg.paste(im, ((w - im.width) // 2, 0))
        im = bg
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 240, 22), fill=(0, 0, 0))
    d.text((4, 4), label, fill=(255, 255, 255))
    return np.array(im)


def main() -> None:
    if not all(p.exists() for p in SHOTS):
        print("Some shot mp4s missing:")
        for p in SHOTS:
            print(f"  {p}: {p.exists()}")
        return

    target_h = 320
    cell_w = 480

    # Per-shot 0/40/80 panels
    for n, shot in enumerate(SHOTS, 1):
        frames = frames_at(shot, [0, 40, 80])
        cells = [label_image(f, f"shot_{n:02d} | f{i:02d}", cell_w, target_h) for f, i in zip(frames, [0, 40, 80])]
        Image.fromarray(np.concatenate(cells, axis=1)).save(PANEL_DIR / f"shot_{n:02d}_panel.jpg", quality=85, optimize=True)
        print(f"saved {PANEL_DIR.name}/shot_{n:02d}_panel.jpg")

    # 5-up panel of frame 80 across shots
    f80s = [frames_at(p, [80])[0] for p in SHOTS]
    cells = [label_image(f, f"shot_{n:02d}-f80", cell_w, target_h) for f, n in zip(f80s, range(1, 6))]
    Image.fromarray(np.concatenate(cells, axis=1)).save(PANEL_DIR / "f80_all_shots.jpg", quality=85, optimize=True)
    print(f"saved {PANEL_DIR.name}/f80_all_shots.jpg")

    # Tail diagnostic per shot — last 16 frames in 4x4
    for n, shot in enumerate(SHOTS, 1):
        tail = frames_at(shot, list(range(65, 81)))
        tail_h = 192
        tail_w = 288
        cells = [label_image(f, f"f{i:02d}", tail_w, tail_h) for f, i in zip(tail, range(65, 81))]
        rows = [np.concatenate(cells[r * 4:(r + 1) * 4], axis=1) for r in range(4)]
        Image.fromarray(np.concatenate(rows, axis=0)).save(PANEL_DIR / f"shot_{n:02d}_tail.jpg", quality=85, optimize=True)
        print(f"saved {PANEL_DIR.name}/shot_{n:02d}_tail.jpg")


if __name__ == "__main__":
    main()
