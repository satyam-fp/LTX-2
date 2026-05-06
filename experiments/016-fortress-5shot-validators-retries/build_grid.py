"""Build a 2x3 presentation grid for exp-016.

Cell layout (top-left at [0,0]):

    +---------+----------------+----------------+
    |  depth  |  iter-2        |  iter-5        |
    | (clay)  |  painterly     |  cyberpunk     |
    +---------+----------------+----------------+
    | iter-6  |  iter-7        |  iter-8        |
    | wirefr. |  marble        |  oil paint     |
    +---------+----------------+----------------+

Steps:
1. Concat the 5 per-shot depth.mp4 → full_depth.mp4 (401 frames, mirrors LTX stitch).
2. xstack the 6 inputs into a single grid mp4, with labels per cell.

Each cell renders at 960×640; final grid 2880×1280, ~25.06s @ 16fps.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np

ROOT = Path("/home/ubuntu/mixar/explore/LTX-2")
EXP = ROOT / "experiments/016-fortress-5shot-validators-retries"
DEPTH_SOURCES = [ROOT / f"renders/fortress_multi_5shot/shot_{n:02d}/depth.mp4" for n in (1, 2, 3, 4, 5)]
ITERS = {2: "iter-2 painterly", 5: "iter-5 cyberpunk", 6: "iter-6 wireframe",
         7: "iter-7 marble", 8: "iter-8 oil paint"}
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
CELL_W, CELL_H = 960, 640
FPS = 16


def stitch_depth(out_path: Path) -> None:
    """Concat the 5 per-shot depth mp4s, dropping first frame of shots 2..5
    (matches the LTX stitch recipe so the depth track aligns frame-by-frame
    with each iter's final.mp4)."""
    print(f"  stitching depth → {out_path.name}")
    oc = av.open(str(out_path), mode="w")
    ostream = oc.add_stream("h264", rate=FPS)
    ostream.options = {"crf": "18", "preset": "veryfast"}
    ostream.pix_fmt = "yuv420p"
    # Read first frame of shot 1 to decide output dims (depth is 1536x1024)
    probe = av.open(str(DEPTH_SOURCES[0]))
    first_frame = next(probe.decode(video=0))
    ostream.width = first_frame.width
    ostream.height = first_frame.height
    probe.close()

    total = 0
    for i, p in enumerate(DEPTH_SOURCES):
        drop = i > 0
        c = av.open(str(p))
        for j, fr in enumerate(c.decode(video=0)):
            if drop and j == 0:
                continue
            arr = np.array(fr.to_image())
            nf = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in ostream.encode(nf):
                oc.mux(packet)
            total += 1
        c.close()
    for packet in ostream.encode(None):
        oc.mux(packet)
    oc.close()
    print(f"  depth: {total} frames @ {FPS}fps")


def make_label_overlay(out_path: Path, labels: list[str]) -> None:
    """Render a 2880x1280 RGBA overlay with semi-transparent label bars per cell.
    Positions match the 2x3 xstack grid (cells: 960x640 each)."""
    from PIL import Image, ImageDraw, ImageFont

    grid_w, grid_h = CELL_W * 3, CELL_H * 2
    img = Image.new("RGBA", (grid_w, grid_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT, 28)

    BAR_H = 48
    cells = [(0, 0), (CELL_W, 0), (CELL_W * 2, 0),
             (0, CELL_H), (CELL_W, CELL_H), (CELL_W * 2, CELL_H)]
    for (x, y), lab in zip(cells, labels):
        # semi-transparent black bar
        d.rectangle([(x, y), (x + CELL_W, y + BAR_H)], fill=(0, 0, 0, 180))
        d.text((x + 14, y + 8), lab, fill=(255, 255, 255, 255), font=font)
    img.save(out_path)
    print(f"  label overlay → {out_path.name}  ({img.size[0]}x{img.size[1]})")


def build_grid(depth_mp4: Path, iter_mp4s: dict[int, Path], out_path: Path) -> None:
    """xstack 6 videos into a 2x3 grid + overlay a labels.png on top."""
    inputs = [depth_mp4, *(iter_mp4s[k] for k in (2, 5, 6, 7, 8))]
    labels = ["DEPTH (Blender clay)", *(ITERS[k].upper() for k in (2, 5, 6, 7, 8))]

    # Build labels.png (one-shot, RGBA)
    labels_png = out_path.parent / "_grid_labels.png"
    make_label_overlay(labels_png, labels)

    # Per-cell scale+pad, then xstack, then overlay labels
    filters = [
        f"[{i}:v]scale={CELL_W}:{CELL_H}:force_original_aspect_ratio=decrease,"
        f"pad={CELL_W}:{CELL_H}:(ow-iw)/2:(oh-ih)/2:color=black[v{i}]"
        for i in range(6)
    ]
    layout = "0_0|w0_0|w0+w1_0|0_h0|w0_h0|w0+w1_h0"
    filters.append(f"[v0][v1][v2][v3][v4][v5]xstack=inputs=6:layout={layout}[grid]")
    filters.append("[grid][6:v]overlay=0:0[out]")
    filter_complex = ";".join(filters)

    print(f"  xstacking → {out_path.name}")
    cmd = [FFMPEG, "-y"]
    for p in inputs:
        cmd += ["-i", str(p)]
    cmd += ["-i", str(labels_png),
            "-filter_complex", filter_complex,
            "-map", "[out]",
            "-c:v", "libx264", "-crf", "20", "-preset", "medium",
            "-pix_fmt", "yuv420p",
            str(out_path)]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=EXP / "outputs_iter_grid_2x3.mp4")
    ap.add_argument("--depth-out", type=Path, default=EXP / "full_depth.mp4")
    args = ap.parse_args()

    # Verify iter outputs
    iter_mp4s: dict[int, Path] = {}
    for k in ITERS:
        p = EXP / f"outputs_iter_{k}/final.mp4"
        if not p.exists():
            print(f"MISSING: {p}", file=sys.stderr); sys.exit(1)
        iter_mp4s[k] = p

    print(f"FFMPEG = {FFMPEG}")
    print(f"FONT   = {FONT}  exists={Path(FONT).exists()}")

    stitch_depth(args.depth_out)
    build_grid(args.depth_out, iter_mp4s, args.out)
    print(f"\nDone → {args.out}  ({args.out.stat().st_size // (1024 * 1024)} MB)")


if __name__ == "__main__":
    main()
