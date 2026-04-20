"""
Experiment tracking CLI for the LTX-2 × Blender pipeline.

Three subcommands: ``new``, ``index``, ``promote``. See experiments/README.md
for the overall workflow.

    .venv/bin/python -m ltx_blender_bridge.tools.exp new <slug> [--parent ID] [--base-recipe NAME] [--id NNN]
    .venv/bin/python -m ltx_blender_bridge.tools.exp index
    .venv/bin/python -m ltx_blender_bridge.tools.exp promote <id>
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml


EXPERIMENTS_DIR_NAME = "experiments"
TEMPLATE_NAME = "TEMPLATE.md"
INDEX_NAME = "INDEX.md"
EXPERIMENT_FILE = "experiment.md"
ID_PATTERN = re.compile(r"^(\d{3,})-")


def _find_experiments_dir() -> Path:
    """Walk up from cwd until we find an experiments/ dir."""
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        cand = parent / EXPERIMENTS_DIR_NAME
        if cand.is_dir():
            return cand
    raise SystemExit(f"No {EXPERIMENTS_DIR_NAME}/ directory found in cwd or any parent")


def _list_experiment_dirs(experiments_dir: Path) -> list[Path]:
    out = []
    for child in sorted(experiments_dir.iterdir()):
        if not child.is_dir():
            continue
        m = ID_PATTERN.match(child.name)
        if not m:
            continue
        if not (child / EXPERIMENT_FILE).exists():
            continue
        out.append(child)
    return out


def _next_id(experiments_dir: Path) -> int:
    highest = 0
    for d in _list_experiment_dirs(experiments_dir):
        m = ID_PATTERN.match(d.name)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


def _split_frontmatter(text: str) -> tuple[dict, str]:
    """Return (front-matter dict, body). If no front-matter, dict is empty."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    fm_raw = text[4:end]
    body = text[end + 5 :]
    meta = yaml.safe_load(fm_raw) or {}
    return meta, body


def _dump_frontmatter(meta: dict, body: str) -> str:
    """Render the experiment file from front-matter dict + body."""
    fm_text = yaml.safe_dump(meta, sort_keys=False, default_flow_style=False, allow_unicode=True).strip()
    return f"---\n{fm_text}\n---\n{body}"


def cmd_new(args: argparse.Namespace) -> None:
    experiments_dir = _find_experiments_dir()
    template = experiments_dir / TEMPLATE_NAME
    if not template.exists():
        raise SystemExit(f"{template} missing")

    if args.id is not None:
        exp_id = args.id
    else:
        exp_id = _next_id(experiments_dir)
    id_str = f"{exp_id:03d}"

    slug = args.slug.strip().lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug):
        raise SystemExit(f"Invalid slug {slug!r}: use lowercase letters, digits, hyphens")

    dirname = f"{id_str}-{slug}"
    dst = experiments_dir / dirname
    if dst.exists():
        raise SystemExit(f"{dst} already exists")

    meta, body = _split_frontmatter(template.read_text())
    meta["id"] = id_str
    meta["title"] = args.title or slug.replace("-", " ").title()
    meta["date"] = dt.date.today().isoformat()
    meta["status"] = "planning"
    meta["parent"] = args.parent
    meta["base_recipe"] = args.base_recipe
    meta["tags"] = []
    meta["rating"] = None
    meta["promoted_to_baseline"] = False

    dst.mkdir(parents=True)
    (dst / EXPERIMENT_FILE).write_text(_dump_frontmatter(meta, body))
    print(f"created {dst / EXPERIMENT_FILE}")


def cmd_index(_: argparse.Namespace) -> None:
    experiments_dir = _find_experiments_dir()
    rows = []
    for d in _list_experiment_dirs(experiments_dir):
        meta, _ = _split_frontmatter((d / EXPERIMENT_FILE).read_text())
        rows.append(meta)

    # Sort newest first by id
    rows.sort(key=lambda m: m.get("id", ""), reverse=True)

    lines = [
        "# Experiments index",
        "",
        f"Last updated: {dt.date.today().isoformat()}",
        "",
        "| ID | Title | Status | Rating | Parent | Base | Scene | Res | Tags | Date |",
        "|----|-------|--------|--------|--------|------|-------|-----|------|------|",
    ]
    for m in rows:
        tags = ", ".join(m.get("tags") or []) or "—"
        rating = m.get("rating")
        rating_str = str(rating) if rating is not None else "—"
        promoted = m.get("promoted_to_baseline")
        if promoted:
            rating_str = f"**{rating_str} ★**"
        lines.append(
            "| {id} | {title} | {status} | {rating} | {parent} | {base} | {scene} | {res} | {tags} | {date} |".format(
                id=m.get("id", "?"),
                title=m.get("title", "?"),
                status=m.get("status", "?"),
                rating=rating_str,
                parent=m.get("parent") or "—",
                base=m.get("base_recipe") or "—",
                scene=m.get("scene") or "—",
                res=m.get("resolution") or "—",
                tags=tags,
                date=m.get("date") or "—",
            )
        )

    # Baseline lineage footer
    baselines = [m for m in rows if m.get("promoted_to_baseline")]
    baselines.sort(key=lambda m: m.get("id", ""))
    if baselines:
        lines += ["", "## Baseline lineage", ""]
        chain = " → ".join(f"{m.get('id')} ({m.get('base_recipe') or m.get('title')})" for m in baselines)
        lines.append(chain)
    lines.append("")

    (experiments_dir / INDEX_NAME).write_text("\n".join(lines))
    print(f"wrote {experiments_dir / INDEX_NAME} with {len(rows)} experiment(s)")


def _find_exp_dir(experiments_dir: Path, exp_id: str) -> Path:
    target = exp_id.strip().zfill(3)
    for d in _list_experiment_dirs(experiments_dir):
        m = ID_PATTERN.match(d.name)
        if m and m.group(1) == target:
            return d
    raise SystemExit(f"No experiment with id {target}")


def _rel_symlink(src: Path, dst: Path) -> None:
    """Create a relative symlink at dst → src, replacing any existing link/file."""
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    rel = os.path.relpath(src.resolve(), start=dst.parent.resolve())
    dst.symlink_to(rel)


def _probe_image(path: Path) -> dict:
    from PIL import Image

    im = Image.open(path)
    return {"path": str(path), "size_bytes": path.stat().st_size, "width": im.size[0], "height": im.size[1]}


def _probe_video(path: Path) -> dict:
    import av

    c = av.open(str(path))
    s = c.streams.video[0]
    duration = float(s.duration * s.time_base) if s.duration else 0.0
    fps = float(s.average_rate) if s.average_rate else 0.0
    total = s.frames or int(duration * fps)
    c.close()
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size,
        "width": s.width,
        "height": s.height,
        "frames": total,
        "fps": round(fps, 3),
        "duration_seconds": round(duration, 3),
    }


def _thumbnail_image(src: Path, out: Path, width: int = 640) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(src),
            "-vf", f"scale={width}:-2",
            "-q:v", "3",
            str(out),
        ],
        check=True,
    )


def _thumbnail_video(src: Path, thumbs_dir: Path, name_prefix: str, width: int = 640) -> list[Path]:
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    meta = _probe_video(src)
    duration = meta["duration_seconds"]
    fps = meta["fps"] or 24.0
    times = [0.0, duration / 2, max(0.0, duration - 1.0 / fps)]
    out_paths = []
    for i, t in enumerate(times, 1):
        out = thumbs_dir / f"{name_prefix}_f{i}.jpg"
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{t:.4f}",
                "-i", str(src),
                "-vframes", "1",
                "-vf", f"scale={width}:-2",
                "-q:v", "3",
                str(out),
            ],
            check=True,
        )
        out_paths.append(out)
    return out_paths


def cmd_attach(args: argparse.Namespace) -> None:
    experiments_dir = _find_experiments_dir()
    exp_dir = _find_exp_dir(experiments_dir, args.id)

    outputs_dir = exp_dir / "outputs"
    inputs_dir = exp_dir / "inputs"
    thumbs_dir = exp_dir / "thumbnails"
    outputs_dir.mkdir(exist_ok=True)
    inputs_dir.mkdir(exist_ok=True)
    thumbs_dir.mkdir(exist_ok=True)

    metadata: dict = {}

    if args.hero:
        src = Path(args.hero).resolve()
        dst = outputs_dir / "hero.png"
        _rel_symlink(src, dst)
        _thumbnail_image(src, thumbs_dir / "hero.jpg")
        metadata["hero"] = _probe_image(src)
        print(f"attached hero: {src} → {dst} (+ thumbnails/hero.jpg)")

    if args.hero_blender:
        src = Path(args.hero_blender).resolve()
        dst = outputs_dir / "hero_blender.png"
        _rel_symlink(src, dst)
        _thumbnail_image(src, thumbs_dir / "hero_blender.jpg")
        metadata["hero_blender"] = _probe_image(src)
        print(f"attached hero_blender: {src} → {dst} (+ thumbnails/hero_blender.jpg)")

    if args.video:
        src = Path(args.video).resolve()
        dst = outputs_dir / "video.mp4"
        _rel_symlink(src, dst)
        _thumbnail_video(src, thumbs_dir, "video")
        metadata["video"] = _probe_video(src)
        print(f"attached video: {src} → {dst} (+ thumbnails/video_f{{1,2,3}}.jpg)")

    if args.prompt:
        src = Path(args.prompt).resolve()
        shutil.copy(src, inputs_dir / "prompt.txt")
        metadata["prompt_file"] = {"path": str(src), "size_bytes": src.stat().st_size}
        print(f"attached prompt: {src} → inputs/prompt.txt")

    if args.manifest:
        src = Path(args.manifest).resolve()
        shutil.copy(src, inputs_dir / "shots.json")
        metadata["manifest_file"] = {"path": str(src), "size_bytes": src.stat().st_size}
        print(f"attached manifest: {src} → inputs/shots.json")

    if args.wall_time_seconds is not None:
        metadata["wall_time_seconds"] = args.wall_time_seconds

    if metadata:
        # Merge with existing metadata.json if present
        meta_path = exp_dir / "metadata.json"
        existing: dict = {}
        if meta_path.exists():
            existing = json.loads(meta_path.read_text())
        existing.update(metadata)
        meta_path.write_text(json.dumps(existing, indent=2) + "\n")
        print(f"updated {meta_path}")


def cmd_promote(args: argparse.Namespace) -> None:
    experiments_dir = _find_experiments_dir()
    target_id = args.id.strip().zfill(3)
    match = None
    for d in _list_experiment_dirs(experiments_dir):
        m = ID_PATTERN.match(d.name)
        if m and m.group(1) == target_id:
            match = d
            break
    if match is None:
        raise SystemExit(f"No experiment with id {target_id}")

    fpath = match / EXPERIMENT_FILE
    meta, body = _split_frontmatter(fpath.read_text())
    meta["promoted_to_baseline"] = True
    if meta.get("status") != "completed":
        meta["status"] = "completed"
    fpath.write_text(_dump_frontmatter(meta, body))
    print(f"promoted {target_id} → baseline. Run `exp index` to refresh INDEX.md.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_new = sub.add_parser("new", help="Create a new experiment directory from TEMPLATE.md")
    ap_new.add_argument("slug", help="Short kebab-case descriptor, e.g. 'upgrade-hero-with-gemini'")
    ap_new.add_argument("--title", default=None, help="Human-readable title (default: derived from slug)")
    ap_new.add_argument("--parent", default=None, help="Parent experiment id, e.g. '007'")
    ap_new.add_argument("--base-recipe", dest="base_recipe", default=None, help="Baseline recipe, e.g. 'shot_07'")
    ap_new.add_argument("--id", type=int, default=None, help="Override id (default: next available)")
    ap_new.set_defaults(func=cmd_new)

    ap_idx = sub.add_parser("index", help="Regenerate INDEX.md from all experiment.md front-matter")
    ap_idx.set_defaults(func=cmd_index)

    ap_att = sub.add_parser(
        "attach",
        help="Attach output files (video, hero, manifest, prompt) to an experiment with thumbnails + metadata",
    )
    ap_att.add_argument("id", help="Experiment id, e.g. '010'")
    ap_att.add_argument("--video", type=str, default=None, help="Path to generated .mp4 (symlinked to outputs/video.mp4)")
    ap_att.add_argument("--hero", type=str, default=None, help="Path to current hero.png")
    ap_att.add_argument(
        "--hero-blender", dest="hero_blender", type=str, default=None, help="Path to original Blender hero.png"
    )
    ap_att.add_argument("--prompt", type=str, default=None, help="Path to prompt.txt (copied into inputs/)")
    ap_att.add_argument("--manifest", type=str, default=None, help="Path to shots.json (copied into inputs/)")
    ap_att.add_argument(
        "--wall-time-seconds", dest="wall_time_seconds", type=float, default=None, help="Generation wall time (seconds)"
    )
    ap_att.set_defaults(func=cmd_attach)

    ap_prom = sub.add_parser("promote", help="Mark an experiment as promoted_to_baseline")
    ap_prom.add_argument("id", help="Experiment id, e.g. '010'")
    ap_prom.set_defaults(func=cmd_promote)

    args = ap.parse_args()
    try:
        args.func(args)
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
