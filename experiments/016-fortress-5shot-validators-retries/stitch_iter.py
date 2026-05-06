"""Stitch one iter's 5 shot mp4s into final.mp4. PyAV concat with drop-first-frame on shots 2-5.

  python stitch_iter.py 2     # stitches outputs_iter_2/{shot_01..05}.mp4 -> outputs_iter_2/final.mp4
"""
from __future__ import annotations
import sys
from pathlib import Path

import av
import numpy as np

EXP = Path("/home/ubuntu/mixar/explore/LTX-2/experiments/016-fortress-5shot-validators-retries")


def stitch(iter_n: int) -> Path:
    out_dir = EXP / f"outputs_iter_{iter_n}"
    shots = [out_dir / f"shot_{n:02d}.mp4" for n in (1, 2, 3, 4, 5)]
    missing = [p for p in shots if not p.exists()]
    if missing:
        raise FileNotFoundError(f"iter-{iter_n}: missing per-shot mp4s: {missing}")

    final = out_dir / "final.mp4"
    oc = av.open(str(final), mode="w")
    ostream = oc.add_stream("h264", rate=16)
    ostream.options = {"crf": "18", "preset": "veryfast"}
    ostream.pix_fmt = "yuv420p"
    ostream.width = 1536
    ostream.height = 1024
    total = 0
    for i, p in enumerate(shots):
        c = av.open(str(p))
        for j, fr in enumerate(c.decode(video=0)):
            if i > 0 and j == 0:  # drop first frame of shots 2-5 (= same as prior shot's last)
                continue
            arr = np.array(fr.to_image())
            for packet in ostream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                oc.mux(packet)
            total += 1
        c.close()
    for packet in ostream.encode(None):
        oc.mux(packet)
    oc.close()
    print(f"iter-{iter_n}: {total} frames @ 16fps -> {final}  ({final.stat().st_size // 1024} KB)")
    return final


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: stitch_iter.py <iter_n>")
    stitch(int(sys.argv[1]))
