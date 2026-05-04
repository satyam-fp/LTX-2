"""Side-by-side LTX (014) vs wan22 strict-high (003) on the same fortress.

Generates a single `comparison.png` panel: per shot, frame 0 / 40 / 80 stacked
LTX-on-top, wan22-on-bottom. And logs metric deltas vs the wan22 baseline.
"""
from __future__ import annotations
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LTX_OUT = Path("/home/ubuntu/mixar/explore/LTX-2/experiments/014-fortress-multi-shot-ltx-port/outputs")
WAN_OUT = Path("/home/ubuntu/mixar/explore/wan22-blender-bridge/outputs/fortress_multi/strict_high")

LTX_SHOTS = [LTX_OUT / f"shot_{n:02d}.mp4" for n in (1, 2, 3)]
WAN_SHOTS = [WAN_OUT / f"shot_{n:02d}/vace.mp4" for n in (1, 2, 3)]

PANEL_DIR = Path("/home/ubuntu/mixar/explore/LTX-2/experiments/014-fortress-multi-shot-ltx-port/thumbnails")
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


def panel(ltx_frames: list[np.ndarray], wan_frames: list[np.ndarray], labels: list[str], out_path: Path) -> None:
    """LTX row on top, wan22 row on bottom, labelled. Aspect ratios differ — letterbox to common width."""
    target_h = 320
    cell_w = 480  # uniform cell width; letterbox if narrower
    rows = []
    for row, label in [(ltx_frames, "LTX-014"), (wan_frames, "wan22-003-strict-high")]:
        cells = []
        for fr, frame_label in zip(row, labels):
            im = Image.fromarray(fr)
            scale = target_h / im.height
            new_w = int(im.width * scale)
            im = im.resize((new_w, target_h), Image.LANCZOS)
            # Letterbox to cell_w
            if new_w != cell_w:
                bg = Image.new("RGB", (cell_w, target_h), (16, 16, 16))
                bg.paste(im, ((cell_w - new_w) // 2, 0))
                im = bg
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 240, 22), fill=(0, 0, 0))
            d.text((4, 4), f"{label} | {frame_label}", fill=(255, 255, 255))
            cells.append(np.array(im))
        rows.append(np.concatenate(cells, axis=1))
    panel_img = np.concatenate(rows, axis=0)
    out_path = out_path.with_suffix(".jpg")
    Image.fromarray(panel_img).save(out_path, quality=85, optimize=True)
    print(f"saved -> {out_path}")


def main() -> None:
    if not all(p.exists() for p in LTX_SHOTS):
        print("LTX outputs not all present:")
        for p in LTX_SHOTS:
            print(f"  {p}: {p.exists()}")
        return
    if not all(p.exists() for p in WAN_SHOTS):
        print("wan22 strict-high outputs not all present:")
        for p in WAN_SHOTS:
            print(f"  {p}: {p.exists()}")
        return

    indices = [0, 40, 80]
    labels = [f"f{i:02d}" for i in indices]
    for n, (lp, wp) in enumerate(zip(LTX_SHOTS, WAN_SHOTS), 1):
        ltx_fr = frames_at(lp, indices)
        wan_fr = frames_at(wp, indices)
        panel(ltx_fr, wan_fr, labels, PANEL_DIR / f"shot_{n:02d}_compare.png")

    # Also a 4-up panel of f80 of all 3 shots side-by-side, both stacks
    f80_ltx = [frames_at(p, [80])[0] for p in LTX_SHOTS]
    f80_wan = [frames_at(p, [80])[0] for p in WAN_SHOTS]
    panel(f80_ltx, f80_wan, [f"shot{n}-f80" for n in (1, 2, 3)], PANEL_DIR / "f80_all_shots.png")


if __name__ == "__main__":
    main()
