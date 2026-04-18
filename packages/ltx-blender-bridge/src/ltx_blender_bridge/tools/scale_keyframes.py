"""
Scale all camera keyframes on the active scene's camera around a pivot frame.
Intended for Blender 5.x's layered actions (uses layers/strips/channelbags).

Usage:
    blender --background INPUT.blend --python scale_keyframes.py -- \
        --output OUTPUT.blend --pivot 1 --scale 2.0 [--target Camera]
"""

from __future__ import annotations

import argparse
import sys

import bpy


def _scale_keyframe(kp, pivot: float, scale: float) -> None:
    """Scale x of the keyframe's co and both bezier handles around a pivot frame."""
    kp.co.x = pivot + (kp.co.x - pivot) * scale
    kp.handle_left.x = pivot + (kp.handle_left.x - pivot) * scale
    kp.handle_right.x = pivot + (kp.handle_right.x - pivot) * scale


def _scale_action(action, pivot: float, scale: float) -> int:
    count = 0
    for layer in action.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                for fcu in cb.fcurves:
                    for kp in fcu.keyframe_points:
                        _scale_keyframe(kp, pivot, scale)
                        count += 1
                    fcu.update()
    return count


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True, help="Path to save the modified .blend")
    ap.add_argument("--pivot", type=float, default=1.0, help="Frame to scale around")
    ap.add_argument("--scale", type=float, default=2.0, help="Time scaling factor")
    ap.add_argument("--target", default=None, help="Object name (default: active scene camera)")
    args = ap.parse_args(argv)

    scene = bpy.context.scene
    obj = bpy.data.objects.get(args.target) if args.target else scene.camera
    if obj is None:
        sys.exit(f"Target not found: {args.target or '(scene.camera)'}")

    if not (obj.animation_data and obj.animation_data.action):
        sys.exit(f"{obj.name} has no animation action")

    action = obj.animation_data.action
    n = _scale_action(action, pivot=args.pivot, scale=args.scale)
    print(f"scaled {n} keyframe(s) on {obj.name}/{action.name} by {args.scale}x around frame {args.pivot}")

    # Extend scene frame range to cover the new keyframe positions
    last = 0.0
    for layer in action.layers:
        for strip in layer.strips:
            for cb in strip.channelbags:
                for fcu in cb.fcurves:
                    for kp in fcu.keyframe_points:
                        last = max(last, kp.co.x)
    new_end = int(round(last))
    print(f"new last keyframe at frame {new_end}; setting scene.frame_end = {new_end}")
    scene.frame_end = new_end

    bpy.ops.wm.save_as_mainfile(filepath=args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
