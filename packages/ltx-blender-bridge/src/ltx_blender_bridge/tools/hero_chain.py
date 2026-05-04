"""Generate a chained-Gemini hero set for a multi-shot Blender export.

Takes a sequence of workbench (clay) renders at the shot boundaries and
produces N pairs of (hero.png, hero_end.png) under shot_NN/ directories,
chained so shot_(N+1)/hero.png = shot_N/hero_end.png byte-identically.

Recipe (validated in experiments/014-fortress-multi-shot-ltx-port):

  - Shot 1 hero      = 1-input call from workbench_0          (start prompt)
  - Shot 1 hero_end  = 2-input call from [wb_1, hero_start_1] (end prompt)
  - Shot N hero_end  = 3-input call from [wb_N, prior_hero, hero_start_1]
                       for N >= 2                              (2-style prompt)
  - Shot (N+1) hero  = byte-copy of shot N hero_end

IMAGE 3 is fixed at hero_start_1 (the first hero in the chain) — that's the
most geometrically-different image we have, which gives Gemini the strongest
"camera moves between heros" signal vs IMAGE 2 (the immediate prior).

The 3-input variant for shots >= 2 is *required* on borderline geometry: the
1-style-ref recipe deterministically fails (Gemini echoes IMAGE 2 instead of
grounding in IMAGE 1) when adjacent workbench MAE drops below ~30. See
`memory/gemini_hero_chain_recipe.md` and exp-014 §"What didn't / surprises".

Even the 3-input recipe is *probabilistic* on the same borderline cases —
Gemini sometimes echoes IMAGE 2 anyway. The driver auto-retries up to
`--max-retries` times when the validator flags a BROKEN pair (pair MAE < 15)
and self-validates the final chain at the end.

Usage (3-shot fortress example):

    ltx-blender-hero-chain \
      --workbenches renders/.../wb_0001.png,renders/.../wb_0081.png,\
                    renders/.../wb_0161.png,renders/.../wb_0241.png \
      --output-root renders/fortress_multi \
      --target-size 1536x1024

Output layout (assuming N+1 workbench paths → N shots):

    <output-root>/shot_01/{hero.png, hero_end.png}
    <output-root>/shot_02/{hero.png, hero_end.png}    # shot_02/hero == shot_01/hero_end
    <output-root>/shot_03/{hero.png, hero_end.png}    # shot_03/hero == shot_02/hero_end
"""
from __future__ import annotations

import argparse
import io
import logging
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image, ImageFilter

LOG = logging.getLogger("ltx_blender_bridge.hero_chain")

DEFAULT_GEMINI_ENV = "/home/ubuntu/mixar/explore/wan22-blender-bridge/ComfyUI/custom_nodes/ComfyUI-GeminiImage/.env"
DEFAULT_MODEL = "gemini-3-pro-image-preview"
DEFAULT_RESOLUTION = "2K"
DEFAULT_ASPECT = "3:2"

SYSTEM_PROMPT = (
    "You are an expert image-generation engine. Photoreal output only. "
    "Preserve the geometry, camera framing, and composition exactly as in the input image; "
    "only apply textures, materials, lighting, and atmosphere as described. "
    "Always return an image."
)

# Strict no-add prompts. Override per-call via --start-prompt / --end-prompt /
# --end-2style-prompt if the scene needs scene-specific language.
DEFAULT_START_PROMPT = """\
CRITICAL — DO NOT CHANGE THE CAMERA. Match the EXACT framing, silhouette, scale, and camera viewpoint of the input clay render.

Re-render in photoreal cinematic style. Use the materials and lighting cues described elsewhere in this prompt template (override via --start-prompt for scene-specific language).

STRICT NO-ADD POLICY (this is critical): the input clay render is the ONLY allowed geometry. DO NOT ADD any of the following: balconies, vines, ivy, plants, vegetation, trees, awnings, canopies, banners, flags, extra towers, extra walls, parapets, ornamental masonry, carved windows, decorations, statues, ornaments, additional structures, foreground props. If a surface is plain in the clay render, keep it plain in the output. If a window is just a hole, keep it just a hole. If a wall has no carvings, do not add carvings. Photoreal materials and lighting only — no invented architectural detail.

NO people, NO text, NO logos, NO birds. Strictly preserve the exact silhouette, proportions, scale, position, and camera viewpoint of the input clay render.
"""

DEFAULT_END_PROMPT = """\
You are given two images.

IMAGE 1 is the GEOMETRY GROUND TRUTH (clay workbench render). The output composition MUST exactly match IMAGE 1: same camera angle, same silhouette of every structure, same framing. Do NOT change camera, do NOT zoom, do NOT add structures not present in IMAGE 1.

IMAGE 2 is a STYLE REFERENCE only (the previous photoreal hero). Use it solely for material palette, lighting direction, atmospheric haze, color grade, and overall photoreal cinematic look. DO NOT copy the framing, scale, or layout of IMAGE 2.

STRICT NO-ADD POLICY (this is critical): IMAGE 1's clay geometry is the ONLY allowed structure. DO NOT ADD any of the following: balconies, vines, ivy, plants, vegetation, trees, awnings, canopies, banners, flags, extra towers, extra walls, parapets, ornamental masonry, carved windows, decorations, statues, ornaments, additional structures, foreground props. If a surface is plain in IMAGE 1, keep it plain in the output. If a window is just a hole in IMAGE 1, keep it just a hole. Even if IMAGE 2 shows decorative detail at one location, do not transplant it to a different surface in IMAGE 1 — IMAGE 2 is for materials and lighting only.

Re-render IMAGE 1 photorealistically using the lighting and materials of IMAGE 2. Output framing = IMAGE 1 exactly. Same scene, just a different camera position. NO people, NO text, NO logos, NO banners, NO birds.
"""

DEFAULT_END_2STYLE_PROMPT = """\
You are given three images.

IMAGE 1 is the GEOMETRY GROUND TRUTH (clay workbench render). The output composition MUST exactly match IMAGE 1: same camera angle, same silhouette of every structure, same framing. Do NOT change camera, do NOT zoom, do NOT add structures not present in IMAGE 1.

IMAGE 2 and IMAGE 3 are TWO DIFFERENT STYLE REFERENCES — each one is a previous photoreal hero of the SAME scene from a DIFFERENT camera position. They are NOT showing the same camera as IMAGE 1; they are showing other moments in the same shot sequence. Use them ONLY for: material palette, lighting direction, atmospheric haze, color grade, and overall photoreal cinematic look. The fact that IMAGE 2 and IMAGE 3 differ from each other is significant — it tells you the camera does move between heros. Your output must be a third different photoreal frame of this scene, with framing matching IMAGE 1, NOT a copy of IMAGE 2 or IMAGE 3.

DO NOT copy the framing, scale, or layout of IMAGE 2 or IMAGE 3.

STRICT NO-ADD POLICY (this is critical): IMAGE 1's clay geometry is the ONLY allowed structure. DO NOT ADD any of the following: balconies, vines, ivy, plants, vegetation, trees, awnings, canopies, banners, flags, extra towers, extra walls, parapets, ornamental masonry, carved windows, decorations, statues, ornaments, additional structures, foreground props. If a surface is plain in IMAGE 1, keep it plain in the output. If a window is just a hole in IMAGE 1, keep it just a hole. Even if IMAGE 2 or IMAGE 3 shows decorative detail at one location, do not transplant it to a different surface in IMAGE 1 — the style references are for materials and lighting only.

Re-render IMAGE 1 photorealistically using the lighting and materials of IMAGE 2 and IMAGE 3. Output framing = IMAGE 1 exactly. Same scene, same lighting moment, just a different camera position than either IMAGE 2 or IMAGE 3. NO people, NO text, NO logos, NO banners, NO birds.
"""

# Aggressive retry prompt — used on attempt >= 2 when initial recipe fails.
# Acknowledges the proximity to IMAGE 2 explicitly, escalates the no-copy
# language, and adds a Canny edge map (IMAGE 4) as an extra silhouette anchor.
DEFAULT_END_2STYLE_RETRY_PROMPT = """\
You are given FOUR images. Previous attempts at this generation produced outputs that copied IMAGE 2's framing rather than IMAGE 1's geometry. You must NOT repeat that mistake.

IMAGE 1 is the GEOMETRY GROUND TRUTH (clay workbench render). The camera in IMAGE 1 is at a viewpoint NEAR BUT NOT IDENTICAL to IMAGE 2's viewpoint — the camera has moved between heros, but the move is small. Reproduce IMAGE 1's framing LITERALLY, including any small differences from IMAGE 2. If IMAGE 1 and IMAGE 2 look similar, that is because the camera move is small, NOT because they should be identical.

IMAGE 4 is a CANNY EDGE MAP of IMAGE 1's silhouette — black background with white edges. Use it as a STRUCTURAL OVERLAY ONLY: every white edge in IMAGE 4 must correspond to a real silhouette boundary in your output. CRITICAL — DO NOT REPRODUCE THE LINE-ART STYLE. The Canny lines themselves must NOT appear in the output as lines, scratches, drawn outlines, sketch marks, or any other line-like artifacts. The output must look fully photoreal with no visible line-art residue. IMAGE 4 only tells you "where the edges should be"; it does NOT tell you to draw them.

IMAGE 2 and IMAGE 3 are STYLE REFERENCES (palette, lighting, atmosphere, color grade, photoreal cinematic look). DO NOT copy their framing. Use only their materials and lighting tone.

STRICT NO-ADD POLICY: IMAGE 1's clay geometry is the ONLY allowed structure. DO NOT ADD any of the following: balconies, vines, ivy, plants, vegetation, trees, awnings, canopies, banners, flags, extra towers, extra walls, parapets, ornamental masonry, carved windows, decorations, statues, ornaments, additional structures, foreground props. If a surface is plain in IMAGE 1, keep it plain in the output.

Re-render IMAGE 1 photorealistically. Output framing = IMAGE 1 exactly (matching the silhouettes shown in IMAGE 4). Same materials and lighting as IMAGE 2 / IMAGE 3. NO people, NO text, NO logos, NO banners, NO birds, NO line-art residue from IMAGE 4.
"""

DEFAULT_END_RETRY_PROMPT = """\
You are given THREE images. Previous attempts produced outputs that copied IMAGE 2's framing rather than IMAGE 1's geometry. You must NOT repeat that mistake.

IMAGE 1 is the GEOMETRY GROUND TRUTH (clay workbench render). Reproduce IMAGE 1's framing LITERALLY. If the camera move between IMAGE 1 and IMAGE 2 is small, that is correct — but the move IS NON-ZERO; preserve every difference faithfully.

IMAGE 3 is a CANNY EDGE MAP of IMAGE 1's silhouette — black background with white edges. Use it as a STRUCTURAL OVERLAY ONLY: every white edge in IMAGE 3 must correspond to a real silhouette boundary in your output. CRITICAL — DO NOT REPRODUCE THE LINE-ART STYLE. The Canny lines themselves must NOT appear in the output as lines, scratches, drawn outlines, sketch marks, or any other line-like artifacts. The output must look fully photoreal with no visible line-art residue. IMAGE 3 only tells you "where the edges should be"; it does NOT tell you to draw them.

IMAGE 2 is a STYLE REFERENCE (palette, lighting, atmosphere). DO NOT copy IMAGE 2's framing.

STRICT NO-ADD POLICY: IMAGE 1's clay geometry is the ONLY allowed structure. DO NOT ADD balconies, vines, plants, trees, awnings, banners, ornaments, decorations, additional structures, or any foreground props.

Re-render IMAGE 1 photorealistically. Output framing = IMAGE 1 exactly. Same materials and lighting tone as IMAGE 2. NO people, NO text, NO line-art residue from IMAGE 3.
"""

# Threshold below which we report a generated hero pair as BROKEN (Gemini
# echoed the style ref). Above ~30 is healthy. 15-30 is suspect.
PAIR_MAE_BROKEN = 15.0
PAIR_MAE_HEALTHY = 30.0

# Workbench-alignment threshold (cross-domain Sobel-edge correlation).
# Healthy fortress chain values land in 0.19–0.28; misaligned shot 5 of exp-015 was 0.066.
EDGE_CORR_BROKEN = 0.10

# Palette-continuity threshold (RGB histogram correlation between adjacent heros in chain).
# Adjacent heros should share material palette (same scene, same lighting moment, different camera).
# < 0.65 = palette discontinuity; |L_drift| > 20 = brightness jump. Either fires the retry.
PALETTE_HIST_CORR_BROKEN = 0.65
PALETTE_L_DRIFT_BROKEN = 20.0


def _parse_size(s: str) -> tuple[int, int]:
    w, _, h = s.lower().partition("x")
    return int(w), int(h)


def _fit_and_crop(img: Image.Image, w: int, h: int) -> Image.Image:
    """Scale by max(w/sw, h/sh) so both dims are >= target, then center-crop."""
    sw, sh = img.size
    scale = max(w / sw, h / sh)
    img = img.resize((int(round(sw * scale)), int(round(sh * scale))), Image.LANCZOS)
    left = (img.width - w) // 2
    top = (img.height - h) // 2
    return img.crop((left, top, left + w, top + h))


def _gen_image(
    client: genai.Client,
    inputs: list[Path],
    prompt: str,
    out_path: Path,
    target_size: tuple[int, int],
    model: str,
    resolution: str,
    aspect: str,
) -> None:
    """One Gemini call. Mirrors wan22's gemini_texture.py compactly."""
    pil_inputs = [Image.open(p) for p in inputs]
    LOG.info(f"  → {out_path.name}  ({len(pil_inputs)} input(s))")

    cfg: dict = {"response_modalities": ["IMAGE"]}
    img_cfg: dict = {}
    if aspect != "auto":
        img_cfg["aspect_ratio"] = aspect
    if model == "gemini-3-pro-image-preview" and resolution != "1K":
        img_cfg["image_size"] = resolution
    if img_cfg:
        cfg["image_config"] = types.ImageConfig(**img_cfg)

    response = client.models.generate_content(
        model=model,
        contents=[SYSTEM_PROMPT, prompt, *pil_inputs],
        config=types.GenerateContentConfig(**cfg),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved = False
    for part in response.parts:
        if getattr(part, "inline_data", None):
            data = part.inline_data.data
            im = Image.open(io.BytesIO(data)).convert("RGB")
            im = _fit_and_crop(im, *target_size)
            im.save(out_path, "PNG")
            saved = True
            break
    if not saved:
        raise RuntimeError(f"Gemini returned no image for {out_path}")


def _mae(a: Path, b: Path) -> float:
    ia = np.asarray(Image.open(a).convert("RGB")).astype(np.int32)
    ib = np.asarray(Image.open(b).convert("RGB")).astype(np.int32)
    return float(np.abs(ia - ib).mean())


def _sobel_mag(gray: np.ndarray) -> np.ndarray:
    pim = Image.fromarray(gray.astype(np.uint8))
    gx = np.asarray(pim.filter(ImageFilter.Kernel((3, 3), [-1, 0, 1, -2, 0, 2, -1, 0, 1], scale=1, offset=0))).astype(np.float32)
    gy = np.asarray(pim.filter(ImageFilter.Kernel((3, 3), [-1, -2, -1, 0, 0, 0, 1, 2, 1], scale=1, offset=0))).astype(np.float32)
    return np.sqrt(gx * gx + gy * gy)


def _edge_corr(a: Path, b: Path) -> float:
    """Sobel edge-magnitude normalised cross-correlation. Cross-domain (clay vs photoreal)
    has a low absolute ceiling; healthy fortress values are 0.19–0.28, misaligned drops to ~0.05."""
    ga = np.asarray(Image.open(a).convert("L")).astype(np.float32)
    gb = np.asarray(Image.open(b).convert("L")).astype(np.float32)
    if ga.shape != gb.shape:
        gb = np.asarray(Image.open(b).convert("L").resize((ga.shape[1], ga.shape[0]), Image.LANCZOS)).astype(np.float32)
    ea = _sobel_mag(ga); eb = _sobel_mag(gb)
    ea = (ea - ea.mean()) / (ea.std() + 1e-9)
    eb = (eb - eb.mean()) / (eb.std() + 1e-9)
    return float((ea * eb).mean())


def _hist_corr(a: Path, b: Path) -> float:
    """RGB-histogram Pearson correlation. > 0.65 = same palette; < 0.65 = drift."""
    ia = np.asarray(Image.open(a).convert("RGB"))
    ib = np.asarray(Image.open(b).convert("RGB"))
    ha = np.concatenate([np.histogram(ia[..., i], bins=64, range=(0, 255))[0] for i in range(3)]).astype(np.float64)
    hb = np.concatenate([np.histogram(ib[..., i], bins=64, range=(0, 255))[0] for i in range(3)]).astype(np.float64)
    ha /= ha.sum() or 1
    hb /= hb.sum() or 1
    if ha.std() == 0 or hb.std() == 0:
        return 0.0
    return float(np.corrcoef(ha, hb)[0, 1])


def _mean_lum(p: Path) -> float:
    return float(np.asarray(Image.open(p).convert("RGB")).mean())


def _make_canny_overlay(workbench: Path, out_path: Path) -> Path:
    """Generate a black-background, white-edge Canny map of a workbench frame.

    The map is intended as a structural anchor: tells Gemini *where* silhouette
    boundaries should land, without reproducing texture/material info that would
    encourage line-art residue in the output.
    """
    import cv2  # only imported when canny is needed (retries only)

    gray = np.asarray(Image.open(workbench).convert("L"))
    # Mild blur reduces noise edges; thresholds 50/150 hit major silhouettes only
    # — we *don't* want fine surface detail because Gemini may try to reproduce it.
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150)
    # Slight dilation so silhouettes are anchored as a band, not pixel-thin lines —
    # less likely to tempt Gemini into drawing a single-pixel outline.
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(edges).convert("RGB").save(out_path, "PNG")
    return out_path


def _write_warnings_md(
    output_root: Path,
    persistent_failures: list[dict],
) -> Path:
    """Write a WARNINGS.md next to the heros listing shots that stayed BROKEN.

    Each entry includes the metrics, the failed detectors, and a suggested human
    action keyed to the failure type.
    """
    if not persistent_failures:
        return output_root / "WARNINGS.md"

    suggestions = {
        "pair_mae": "Hero echoes the prior shot's hero (Gemini failed to differentiate). "
                    "Inspect adjacent workbenches: if `MAE(wb_prev, wb_this) < 30`, the camera move is too small for "
                    "Gemini to commit to a different framing reliably. Either re-author the camera path so the "
                    "shot-end workbench is more different from the shot-start workbench, or accept this hero as "
                    "near-duplicate and rely on the LTX soft end-pin to handle the small motion. If the LTX clip "
                    "shows tail flicker, this hero is the cause.",
        "edge_corr": "Hero's silhouettes don't align with the workbench geometry. Visual inspection: open the "
                     "workbench and the hero side-by-side; the structures should sit in the same screen positions. "
                     "If they don't, Gemini fabricated a different scene — re-run with a different style anchor "
                     "(swap IMAGE 2 / IMAGE 3 to a different prior hero) or render the workbench at higher Cycles "
                     "samples for stronger geometry signal.",
        "palette_hist": "Hero palette diverged from the prior in the chain. Often self-corrects later (heros 4/5 in "
                        "exp-015 returned to the canonical palette as the camera arc looped back). If this is hero 1's "
                        "end-frame, re-run that single Gemini call — it's usually one-shot Gemini variance.",
        "palette_L": "Hero is significantly brighter or darker than the prior. Likely Gemini introduced extra "
                     "ambient light or dimmed the scene. Same fix as palette_hist — re-run the call.",
    }

    md = ["# Hero chain warnings\n"]
    md.append("Generated by `hero_chain.py` after retries exhausted. Each shot below stayed BROKEN despite "
              "auto-retry escalation (prompt variation + Canny overlay). Human review needed.\n")
    md.append(f"\n**Total persistent failures**: {len(persistent_failures)} shot(s)\n")
    for entry in persistent_failures:
        md.append(f"\n## {entry['shot']}\n")
        md.append(f"- pair_MAE = {entry['pair']:.2f}")
        md.append(f"- edge_wb  = {entry['edge']:.3f}")
        md.append(f"- hist_pal = {entry['hist']:.4f}")
        md.append(f"- L_drift  = {entry['L_drift']:+.2f}")
        md.append(f"- attempts = {entry['attempts']}")
        md.append(f"- failed detectors: `{', '.join(entry['flags'])}`\n")
        md.append("**Suggested actions** (one per failed detector):\n")
        for f in entry["flags"]:
            md.append(f"- **{f}** — {suggestions.get(f, 'no specific guidance — manual review needed')}")
    out = output_root / "WARNINGS.md"
    out.write_text("\n".join(md))
    return out


def _validate_chain(shot_dirs: list[Path], workbenches: list[Path]) -> int:
    """3-detector validation. Return number of shots with any BROKEN signal.

    Detector A — pair MAE: hero_start vs hero_end. Catches "Gemini echoed IMAGE 2."
    Detector B — workbench alignment: edge_corr(hero_end, workbench[N]). Catches framing mismatch.
    Detector C — palette continuity: hist_corr(hero_start, hero_end) + L drift. Catches tone jumps.
    """
    print("\n" + "=" * 96)
    print("Hero validation — 3 detectors per shot")
    print("=" * 96)
    print(f"{'shot':>6}  {'pair_MAE':>9}  {'edge_wb':>8}  {'hist_pal':>9}  {'L_drift':>8}  status")
    broken_count = 0
    for i, sd in enumerate(shot_dirs):
        h_start = sd / "hero.png"
        h_end = sd / "hero_end.png"
        wb_end = workbenches[i + 1]

        pair = _mae(h_start, h_end)
        edge = _edge_corr(h_end, wb_end)
        hist = _hist_corr(h_start, h_end)
        L_drift = _mean_lum(h_end) - _mean_lum(h_start)

        flags = []
        if pair < PAIR_MAE_BROKEN:
            flags.append("PAIR_MAE_BROKEN")
        elif pair < PAIR_MAE_HEALTHY:
            flags.append("pair_weak")
        if edge < EDGE_CORR_BROKEN:
            flags.append("WORKBENCH_MISALIGNED")
        if hist < PALETTE_HIST_CORR_BROKEN:
            flags.append("PALETTE_HIST_DRIFT")
        if abs(L_drift) > PALETTE_L_DRIFT_BROKEN:
            flags.append("PALETTE_L_JUMP")

        broken = any(f.isupper() for f in flags)  # ALL_CAPS = BROKEN, lowercase = warn
        if broken:
            broken_count += 1
        status = "BROKEN ⚠ " + ",".join(flags) if broken else ("WEAK " + ",".join(flags) if flags else "OK ✓")
        print(f"{sd.name:>6}  {pair:>9.2f}  {edge:>8.3f}  {hist:>9.4f}  {L_drift:>+8.2f}  {status}")
    if broken_count:
        print(f"\n{broken_count} shot(s) BROKEN. See memory/gemini_hero_chain_recipe.md.")
    return broken_count


def _check_one(h_start: Path, h_end: Path, wb_end: Path) -> tuple[float, float, float, float, list[str]]:
    """Return (pair_mae, edge_corr, hist_corr, L_drift, broken_flags)."""
    pair = _mae(h_start, h_end)
    edge = _edge_corr(h_end, wb_end)
    hist = _hist_corr(h_start, h_end)
    L_drift = _mean_lum(h_end) - _mean_lum(h_start)
    flags = []
    if pair < PAIR_MAE_BROKEN:
        flags.append("pair_mae")
    if edge < EDGE_CORR_BROKEN:
        flags.append("edge_corr")
    if hist < PALETTE_HIST_CORR_BROKEN:
        flags.append("palette_hist")
    if abs(L_drift) > PALETTE_L_DRIFT_BROKEN:
        flags.append("palette_L")
    return pair, edge, hist, L_drift, flags


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--workbenches",
        required=True,
        help="Comma-separated paths to N+1 workbench frames at shot boundaries (1, end-of-shot-1, end-of-shot-2, ...). "
        "For 3 shots, supply 4 workbench paths.",
    )
    ap.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Directory under which shot_NN/ subdirs will be written.",
    )
    ap.add_argument("--target-size", default="1536x1024", help="WxH (e.g. 1536x1024)")
    ap.add_argument("--aspect-ratio", default=DEFAULT_ASPECT)
    ap.add_argument("--resolution", default=DEFAULT_RESOLUTION, help="1K | 2K | 4K (gemini-3-pro-image-preview only)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument(
        "--env",
        default=DEFAULT_GEMINI_ENV,
        help=".env file holding GEMINI_API_KEY. Default points at wan22-blender-bridge's bundled env.",
    )
    ap.add_argument("--start-prompt", default=None, help="Override DEFAULT_START_PROMPT (or pass @path/to/file.txt)")
    ap.add_argument("--end-prompt", default=None, help="Override DEFAULT_END_PROMPT")
    ap.add_argument("--end-2style-prompt", default=None, help="Override DEFAULT_END_2STYLE_PROMPT")
    ap.add_argument("--end-retry-prompt", default=None,
                    help="Override DEFAULT_END_RETRY_PROMPT (used from attempt 2 onwards on shot 1's end call). "
                    "Default escalates language and adds a Canny silhouette overlay as IMAGE 3.")
    ap.add_argument("--end-2style-retry-prompt", default=None,
                    help="Override DEFAULT_END_2STYLE_RETRY_PROMPT (used from attempt 2 onwards on shots N≥2). "
                    "Default escalates language and adds a Canny silhouette overlay as IMAGE 4.")
    ap.add_argument("--no-canny-retry", action="store_true",
                    help="Disable Canny-edge augmentation on retries. Keeps prompt-variation only.")
    ap.add_argument("--skip-validate", action="store_true", help="Skip the post-run pair-MAE check")
    ap.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Max regenerations per end-frame call when validation flags any BROKEN detector. "
        "From attempt 2 onwards the retry prompt escalates language + adds a Canny edge map "
        "as an extra silhouette anchor (disable with --no-canny-retry).",
    )
    args = ap.parse_args()

    workbenches = [Path(p.strip()) for p in args.workbenches.split(",") if p.strip()]
    if len(workbenches) < 2:
        ap.error("Need at least 2 workbench paths (one shot has 2 boundaries).")
    for p in workbenches:
        if not p.exists():
            ap.error(f"Workbench not found: {p}")

    n_shots = len(workbenches) - 1
    target = _parse_size(args.target_size)

    # API key
    load_dotenv(args.env)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print(f"GEMINI_API_KEY not found in {args.env}", file=sys.stderr)
        return 2
    client = genai.Client(api_key=api_key)

    # Resolve prompts (allow @file.txt syntax for cleanliness)
    def _load_prompt(value: str | None, default: str) -> str:
        if value is None:
            return default
        if value.startswith("@"):
            return Path(value[1:]).read_text()
        return value

    start_prompt = _load_prompt(args.start_prompt, DEFAULT_START_PROMPT)
    end_prompt = _load_prompt(args.end_prompt, DEFAULT_END_PROMPT)
    end_2style_prompt = _load_prompt(args.end_2style_prompt, DEFAULT_END_2STYLE_PROMPT)
    end_retry_prompt = _load_prompt(args.end_retry_prompt, DEFAULT_END_RETRY_PROMPT)
    end_2style_retry_prompt = _load_prompt(args.end_2style_retry_prompt, DEFAULT_END_2STYLE_RETRY_PROMPT)

    common = {
        "client": client,
        "target_size": target,
        "model": args.model,
        "resolution": args.resolution,
        "aspect": args.aspect_ratio,
    }

    # Output dirs
    shot_dirs = [args.output_root / f"shot_{i+1:02d}" for i in range(n_shots)]
    for sd in shot_dirs:
        sd.mkdir(parents=True, exist_ok=True)

    # Track all heros generated for the chain (used as IMAGE 2/3 in subsequent calls)
    heros_in_chain: list[Path] = []

    # 1. Shot 1 hero (single-input)
    LOG.info(f"shot_01/hero  (1-input start call)")
    h1 = shot_dirs[0] / "hero.png"
    _gen_image(inputs=[workbenches[0]], prompt=start_prompt, out_path=h1, **common)
    heros_in_chain.append(h1)

    # 2. Loop: each shot's hero_end + chain to next shot's hero.
    # Retry escalation:
    #   attempt 1     : standard recipe (2-input shot 1 end, 3-input shots ≥ 2 end)
    #   attempt 2..N  : retry prompt (more aggressive language) + Canny edge map
    #                   passed as an additional IMAGE input (silhouette anchor)
    # Persistent failures are recorded to write WARNINGS.md after the chain.
    persistent_failures: list[dict] = []
    canny_dir = args.output_root / "_canny"

    for i in range(n_shots):
        wb_end = workbenches[i + 1]
        sd = shot_dirs[i]
        prior_hero = heros_in_chain[-1]  # always the most recent hero (start of this shot)

        # Lazy: only generate Canny when retry actually needs it
        canny_path: Path | None = None

        def _ensure_canny() -> Path:
            nonlocal canny_path
            if canny_path is None:
                canny_path = canny_dir / f"canny_{wb_end.stem}.png"
                if not canny_path.exists():
                    _make_canny_overlay(wb_end, canny_path)
                    LOG.info(f"  generated Canny overlay → {canny_path.name}")
            return canny_path

        def _do_call(attempt: int) -> None:
            use_retry = attempt >= 1  # attempt indices: 0=first-try, 1..N=retries
            use_canny = use_retry and not args.no_canny_retry

            if i == 0:
                # Shot 1 end: 2-input first try; on retry, optionally swap prompt and add Canny as IMAGE 3
                if use_retry:
                    inputs = [wb_end, prior_hero]
                    if use_canny:
                        inputs.append(_ensure_canny())
                        LOG.info(f"{sd.name}/hero_end  (RETRY: 3-input with Canny overlay)")
                    else:
                        LOG.info(f"{sd.name}/hero_end  (RETRY: 2-input + escalated prompt)")
                    _gen_image(
                        inputs=inputs,
                        prompt=end_retry_prompt if use_canny else end_prompt,
                        out_path=sd / "hero_end.png",
                        **common,
                    )
                else:
                    LOG.info(f"{sd.name}/hero_end  (2-input end call)")
                    _gen_image(
                        inputs=[wb_end, prior_hero],
                        prompt=end_prompt,
                        out_path=sd / "hero_end.png",
                        **common,
                    )
            else:
                earlier_hero = heros_in_chain[0]  # = hero_start_1
                if use_retry:
                    inputs = [wb_end, prior_hero, earlier_hero]
                    if use_canny:
                        inputs.append(_ensure_canny())
                        LOG.info(f"{sd.name}/hero_end  (RETRY: 4-input with Canny overlay)")
                    else:
                        LOG.info(f"{sd.name}/hero_end  (RETRY: 3-input + escalated prompt)")
                    _gen_image(
                        inputs=inputs,
                        prompt=end_2style_retry_prompt if use_canny else end_2style_prompt,
                        out_path=sd / "hero_end.png",
                        **common,
                    )
                else:
                    LOG.info(f"{sd.name}/hero_end  (3-input end call; IMAGE 3 = hero_start_1)")
                    _gen_image(
                        inputs=[wb_end, prior_hero, earlier_hero],
                        prompt=end_2style_prompt,
                        out_path=sd / "hero_end.png",
                        **common,
                    )

        # Generate, then validate via 3 detectors against the start hero / workbench.
        # Retry if any BROKEN flag fires. From attempt 2 the retry prompt + Canny escalation kicks in.
        attempt = 0
        last_metrics: tuple[float, float, float, float, list[str]] | None = None
        while True:
            _do_call(attempt)
            pair, edge, hist, L_drift, flags = _check_one(prior_hero, sd / "hero_end.png", wb_end)
            last_metrics = (pair, edge, hist, L_drift, flags)
            if not flags or attempt >= args.max_retries:
                if flags:
                    persistent_failures.append({
                        "shot": sd.name, "pair": pair, "edge": edge, "hist": hist,
                        "L_drift": L_drift, "attempts": attempt + 1, "flags": flags,
                    })
                tag = "OK" if not flags else f"BROKEN_ACCEPTED({','.join(flags)})"
                level = LOG.info if not flags else LOG.warning
                level(
                    f"  {sd.name} pair_MAE={pair:.2f} edge_wb={edge:.3f} hist_pal={hist:.4f} L_drift={L_drift:+.2f}  "
                    f"{tag} (attempt {attempt + 1})"
                )
                break
            LOG.warning(
                f"  {sd.name} BROKEN ({','.join(flags)}): pair_MAE={pair:.2f} edge_wb={edge:.3f} "
                f"hist_pal={hist:.4f} L_drift={L_drift:+.2f} — retrying ({attempt + 1}/{args.max_retries})"
            )
            attempt += 1

        heros_in_chain.append(sd / "hero_end.png")

        # Chain link: byte-copy this shot's hero_end → next shot's hero
        if i + 1 < n_shots:
            next_sd = shot_dirs[i + 1]
            shutil.copy(sd / "hero_end.png", next_sd / "hero.png")
            LOG.info(f"  chain: {sd.name}/hero_end → {next_sd.name}/hero (byte-copy)")

    if not args.skip_validate:
        broken = _validate_chain(shot_dirs, workbenches)
        if persistent_failures:
            warnings_path = _write_warnings_md(args.output_root, persistent_failures)
            print(f"\n⚠ {len(persistent_failures)} shot(s) stayed BROKEN after retries.")
            print(f"  Wrote: {warnings_path}")
        if broken:
            return 3

    print(f"\nGenerated {n_shots} shot(s) under {args.output_root}/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
