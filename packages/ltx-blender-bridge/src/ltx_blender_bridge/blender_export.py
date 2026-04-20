"""Export LTX-2 control passes (depth, matte, hero, camera) from a Blender scene.

Run inside Blender:

    blender --background scene.blend --python blender_export.py -- \
        --out ./renders/shot_01 --matte-objects Bed,Wardrobe

    blender --background scenes/bed-room-new-2.blend \
     --python packages/ltx-blender-bridge/src/ltx_blender_bridge/blender_export.py -- \
     --out renders/bedroom_shot_02 \
     --matte-objects Bed,Light_Pendants,Wardrobe,Side_Table_L,Side_Table_R \
     --depth-near 0.3 --depth-far 6.0 > logs/export_bedroom_02.log 2>&1

Produces, in --out:
    depth.mp4     MiDaS-style inverse depth (near=bright), normalized
    normal.mp4    World-space normals remapped [-1,1] → [0,1] RGB (if --render-normals)
    matte.mp4     Cryptomatte combined mask for --matte-objects
    hero.png      Beauty render of the first frame
    camera.json   Per-frame camera transform + coarse motion class

Pose export is not included; a rigged armature is required and it is produced
by a separate script.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="Output directory for passes")
    ap.add_argument("--matte-objects", default="",
                    help="Comma-separated object names for cryptomatte. Empty = skip matte")
    ap.add_argument("--width", type=int, default=768, help="Render width (must be divisible by 64)")
    ap.add_argument("--height", type=int, default=512, help="Render height (must be divisible by 64)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--frame-start", type=int, default=None, help="Override scene frame start")
    ap.add_argument("--frame-end", type=int, default=None, help="Override scene frame end")
    ap.add_argument("--samples", type=int, default=32, help="Render samples (keep low; this is a proxy)")
    ap.add_argument("--depth-near", type=float, default=None,
                    help="If set with --depth-far, use fixed Map Range instead of per-frame Normalize. "
                         "Prevents flicker when the camera translates along view axis.")
    ap.add_argument("--depth-far", type=float, default=None)
    ap.add_argument(
        "--render-normals", action="store_true",
        help="Also export normal.mp4 (world-space normals remapped [-1,1] → [0,1] RGB). "
             "IC-LoRA-Union-Control was trained jointly on depth + normals; the runner "
             "will stack both signals when normal.mp4 is present.",
    )
    ap.add_argument(
        "--engine",
        choices=["CYCLES", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"],
        default="CYCLES",
        help="Render engine. 'BLENDER_EEVEE_NEXT' is mapped to 'BLENDER_EEVEE' on Blender 5.x.",
    )
    return ap.parse_args(argv)


def validate_resolution(width: int, height: int) -> None:
    if width % 64 or height % 64:
        raise SystemExit(f"LTX-2 requires width and height divisible by 64; got {width}x{height}")


def configure_scene(args: argparse.Namespace) -> bpy.types.Scene:
    scene = bpy.context.scene
    engine = args.engine
    # Map removed engine names to current ones
    valid = {e.identifier for e in type(scene.render).bl_rna.properties["engine"].enum_items}
    if engine not in valid and engine == "BLENDER_EEVEE_NEXT" and "BLENDER_EEVEE" in valid:
        engine = "BLENDER_EEVEE"
    scene.render.engine = engine
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = args.fps
    if args.frame_start is not None:
        scene.frame_start = args.frame_start
    if args.frame_end is not None:
        scene.frame_end = args.frame_end
    if args.engine == "CYCLES" and hasattr(scene, "cycles"):
        scene.cycles.samples = args.samples
    elif hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = args.samples

    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_cryptomatte_object = True
    if getattr(args, "render_normals", False):
        vl.use_pass_normal = True
    return scene


def check_matte_objects(names_csv: str) -> list[str]:
    if not names_csv.strip():
        return []
    requested = [n.strip() for n in names_csv.split(",") if n.strip()]
    missing = [n for n in requested if n not in bpy.data.objects]
    if missing:
        available = sorted(bpy.data.objects.keys())
        raise SystemExit(
            f"Cryptomatte: object(s) not found in scene: {missing}\n"
            f"Available objects: {available}"
        )
    return requested


def _get_compositor_node_tree(scene: bpy.types.Scene):
    """Return the compositor node tree for this scene, creating if needed.

    Handles API differences between Blender 4.x and 5.x+:
      - 4.x: ``scene.use_nodes = True`` + ``scene.node_tree`` (in-scene tree)
      - 5.x: ``scene.compositing_node_group`` (a pointer to a shared CompositorNodeTree)
    """
    # Blender 5.x+ new API
    if hasattr(scene, "compositing_node_group"):
        if scene.compositing_node_group is None:
            nt = bpy.data.node_groups.new(
                name=f"{scene.name}_compositor",
                type="CompositorNodeTree",
            )
            scene.compositing_node_group = nt
        return scene.compositing_node_group
    # Blender 4.x legacy API
    scene.use_nodes = True
    return scene.node_tree


def _reset_compositor(scene: bpy.types.Scene):
    """Return a cleared compositor node tree with an empty interface.

    In Blender 5.x the compositor is a node *group*; its outputs are defined on
    ``tree.interface`` and routed via a ``NodeGroupOutput`` node marked
    ``is_active_output = True``. The group's active output becomes the scene's
    render output (written to ``scene.render.filepath`` in whatever format
    ``scene.render.image_settings`` specifies).

    In Blender 4.x, compositor output goes through ``CompositorNodeComposite``
    instead; the ``node_tree.interface`` API doesn't apply. We still return a
    cleared tree, and callers branch on ``_add_compositor_output()``.
    """
    nt = _get_compositor_node_tree(scene)
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    # Clear interface sockets (Blender 5.x)
    if hasattr(nt, "interface"):
        iface = nt.interface
        while len(iface.items_tree) > 0:
            iface.remove(iface.items_tree[0])
    return nt


def _add_compositor_output(nt, scene: bpy.types.Scene):
    """Add a node representing the final compositor output and return its input socket."""
    # Blender 5.x: NodeGroupOutput + tree interface
    if hasattr(nt, "interface"):
        nt.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        go = nt.nodes.new("NodeGroupOutput")
        go.is_active_output = True
        return go.inputs[0]
    # Blender 4.x: CompositorNodeComposite
    comp = nt.nodes.new("CompositorNodeComposite")  # noqa: F841
    return comp.inputs[0]


def _set_render_png(
    scene: bpy.types.Scene,
    filepath_prefix: str,
    *,
    color_mode: str = "RGB",
    color_depth: str = "8",
) -> None:
    scene.render.filepath = filepath_prefix
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = color_mode
    scene.render.image_settings.color_depth = color_depth


def render_depth_pass(
    scene: bpy.types.Scene,
    out_dir: Path,
    depth_near: float | None,
    depth_far: float | None,
) -> None:
    nt = _reset_compositor(scene)
    rl = nt.nodes.new("CompositorNodeRLayers")

    if depth_near is not None and depth_far is not None:
        # ShaderNodeMapRange: unified shader/compositor node in 5.x (replaces CompositorNodeMapRange).
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = depth_near
        mr.inputs["From Max"].default_value = depth_far
        mr.inputs["To Min"].default_value = 0.0
        mr.inputs["To Max"].default_value = 1.0
        if hasattr(mr, "clamp"):
            mr.clamp = True
        elif hasattr(mr, "use_clamp"):
            mr.use_clamp = True
        nt.links.new(rl.outputs["Depth"], mr.inputs[0])
        depth_src = mr.outputs[0]
    else:
        norm = nt.nodes.new("CompositorNodeNormalize")
        nt.links.new(rl.outputs["Depth"], norm.inputs[0])
        depth_src = norm.outputs[0]

    # Invert so near=bright (MiDaS-style; matches IC-LoRA-Union-Control convention)
    inv = nt.nodes.new("CompositorNodeInvert")
    nt.links.new(depth_src, inv.inputs[1])

    out_socket = _add_compositor_output(nt, scene)
    nt.links.new(inv.outputs[0], out_socket)

    _set_render_png(scene, str(out_dir / "depth_"), color_mode="BW", color_depth="16")
    bpy.ops.render.render(animation=True)


def render_normal_pass(scene: bpy.types.Scene, out_dir: Path) -> None:
    """Render world-space normals, remapped from [-1, 1] to [0, 1] per channel,
    as 8-bit RGB PNG sequence. IC-LoRA-Union-Control expects this convention.
    """
    nt = _reset_compositor(scene)
    rl = nt.nodes.new("CompositorNodeRLayers")

    # Remap (x, y, z) from [-1, 1] to [0, 1] via multiply_add: x * 0.5 + 0.5.
    # ShaderNodeVectorMath works inside the compositor in Blender 5.x (same
    # as ShaderNodeMapRange used in the depth pass).
    vma = nt.nodes.new("ShaderNodeVectorMath")
    vma.operation = "MULTIPLY_ADD"
    vma.inputs[1].default_value = (0.5, 0.5, 0.5)
    vma.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(rl.outputs["Normal"], vma.inputs[0])

    out_socket = _add_compositor_output(nt, scene)
    nt.links.new(vma.outputs[0], out_socket)

    _set_render_png(scene, str(out_dir / "normal_"), color_mode="RGB", color_depth="8")
    bpy.ops.render.render(animation=True)


def render_matte_pass(
    scene: bpy.types.Scene,
    out_dir: Path,
    matte_objects: list[str],
) -> None:
    nt = _reset_compositor(scene)
    rl = nt.nodes.new("CompositorNodeRLayers")  # noqa: F841 — needed to populate render data
    crypto = nt.nodes.new("CompositorNodeCryptomatteV2")
    crypto.source = "RENDER"
    if hasattr(crypto, "scene"):
        crypto.scene = scene
    crypto.layer_name = scene.view_layers[0].name + ".CryptoObject"
    crypto.matte_id = ",".join(matte_objects)

    out_socket = _add_compositor_output(nt, scene)
    nt.links.new(crypto.outputs["Matte"], out_socket)

    _set_render_png(scene, str(out_dir / "matte_"), color_mode="BW", color_depth="8")
    bpy.ops.render.render(animation=True)


def render_beauty_pass(scene: bpy.types.Scene, out_dir: Path) -> None:
    nt = _reset_compositor(scene)
    rl = nt.nodes.new("CompositorNodeRLayers")
    out_socket = _add_compositor_output(nt, scene)
    nt.links.new(rl.outputs["Image"], out_socket)

    _set_render_png(scene, str(out_dir / "beauty_"), color_mode="RGB", color_depth="8")
    bpy.ops.render.render(animation=True)


def export_camera_json(scene: bpy.types.Scene, out_path: Path) -> None:
    cam = scene.camera
    if cam is None:
        raise SystemExit("No active camera in scene; set one before exporting.")
    frames = []
    for f in range(scene.frame_start, scene.frame_end + 1):
        scene.frame_set(f)
        loc = cam.matrix_world.to_translation()
        rot = cam.matrix_world.to_euler()
        frames.append({
            "frame": f,
            "location": [loc.x, loc.y, loc.z],
            "rotation_euler": [rot.x, rot.y, rot.z],
            "focal_length_mm": cam.data.lens,
        })

    motion_class = classify_motion(frames, cam)
    out_path.write_text(json.dumps({
        "fps": scene.render.fps,
        "resolution": [scene.render.resolution_x, scene.render.resolution_y],
        "frame_start": scene.frame_start,
        "frame_end": scene.frame_end,
        "motion_class": motion_class,
        "frames": frames,
    }, indent=2))


def classify_motion(frames: list[dict], cam: bpy.types.Object) -> str:
    """Map overall camera trajectory to an LTX-2 camera-LoRA tag.

    Uses the camera's LOCAL axes at frame 1 to decide "forward" vs "side" vs "up".
    Very coarse — good enough to pick a camera LoRA; manual override is fine.
    """
    if len(frames) < 2:
        return "static"
    start, end = frames[0], frames[-1]
    delta_world = Vector(end["location"]) - Vector(start["location"])
    if delta_world.length < 0.05:
        return "static"
    # Camera's local -Z is forward in Blender
    local = cam.matrix_world.inverted().to_3x3() @ delta_world
    ax, ay, az = abs(local.x), abs(local.y), abs(local.z)
    if az >= ax and az >= ay:
        return "dolly_in" if local.z < 0 else "dolly_out"
    if ax >= ay:
        return "dolly_right" if local.x > 0 else "dolly_left"
    return "jib_up" if local.y > 0 else "jib_down"


def encode_sequence_to_mp4(out_dir: Path, prefix: str, fps: int, target_mp4: Path) -> None:
    pattern = str(out_dir / f"{prefix}%04d.png")
    cmd = [
        "ffmpeg", "-y", "-framerate", str(fps),
        "-start_number", "1",
        "-i", pattern,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(target_mp4),
    ]
    subprocess.run(cmd, check=True)


def save_hero(out_dir: Path, frame_start: int) -> None:
    src = out_dir / f"beauty_{frame_start:04d}.png"
    dst = out_dir / "hero.png"
    if not src.exists():
        raise SystemExit(f"Beauty frame missing at {src}")
    os.replace(src, dst)


def cleanup_png_sequence(out_dir: Path, prefix: str) -> None:
    for p in out_dir.glob(f"{prefix}*.png"):
        p.unlink()


def main() -> None:
    args = parse_args()
    validate_resolution(args.width, args.height)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    matte_objects = check_matte_objects(args.matte_objects)
    scene = configure_scene(args)

    # Three renders (one per pass) — the 5.x compositor can only route one output
    # at a time to the scene's render filepath. Depth/matte are geometry-only so
    # we drop samples to 1 for those passes.
    original_samples = args.samples
    if scene.render.engine == "CYCLES" and hasattr(scene, "cycles"):
        scene.cycles.samples = 1
    elif hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = 1

    total_passes = 2 + int(bool(matte_objects)) + int(args.render_normals)
    idx = 1
    print(f"[ltx-blender-bridge] pass {idx}/{total_passes}: depth")
    render_depth_pass(scene, out_dir, args.depth_near, args.depth_far)
    idx += 1

    if args.render_normals:
        print(f"[ltx-blender-bridge] pass {idx}/{total_passes}: normal")
        render_normal_pass(scene, out_dir)
        idx += 1

    if matte_objects:
        print(f"[ltx-blender-bridge] pass {idx}/{total_passes}: matte")
        render_matte_pass(scene, out_dir, matte_objects)
        idx += 1

    # Restore beauty samples
    if scene.render.engine == "CYCLES" and hasattr(scene, "cycles"):
        scene.cycles.samples = original_samples
    elif hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
        scene.eevee.taa_render_samples = original_samples

    print(f"[ltx-blender-bridge] pass {idx}/{total_passes}: beauty")
    render_beauty_pass(scene, out_dir)

    export_camera_json(scene, out_dir / "camera.json")
    save_hero(out_dir, scene.frame_start)

    encode_sequence_to_mp4(out_dir, "depth_", args.fps, out_dir / "depth.mp4")
    cleanup_png_sequence(out_dir, "depth_")

    if args.render_normals:
        encode_sequence_to_mp4(out_dir, "normal_", args.fps, out_dir / "normal.mp4")
        cleanup_png_sequence(out_dir, "normal_")

    if matte_objects:
        encode_sequence_to_mp4(out_dir, "matte_", args.fps, out_dir / "matte.mp4")
        cleanup_png_sequence(out_dir, "matte_")

    cleanup_png_sequence(out_dir, "beauty_")
    print(f"[ltx-blender-bridge] exported passes to {out_dir}")


if __name__ == "__main__":
    main()
