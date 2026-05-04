"""
Validate whether the broken hero_end_3 in v1 was a one-time Gemini fluke
or a deterministic problem with the wb_0161/wb_0241 pair + strict prompt.

For each (v1, v2) chain, compute:
  - hero vs hero_end MAE per shot (the structural test — large = good, small = broken)
  - workbench-pair MAE per boundary (constant — the source camera move)
  - byte equality of byte-copied files (sanity)
  - cross-version MAE: v1_hero_end_n vs v2_hero_end_n (Gemini repeatability)

Verdict:
  - If v2 shot 3 hero vs hero_end MAE is also <15: deterministic broken pair → fix prompt
  - If v2 shot 3 hero vs hero_end MAE is >40: one-time fluke → just rerun v1 hero_end_3
  - If v2 shot 1 OR 2 also broke (MAE <15): Gemini is unreliable on this scene → bigger redesign
"""
from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image

ROOT = Path('/home/ubuntu/mixar/explore/LTX-2')
EXP = ROOT / 'experiments/014-fortress-multi-shot-ltx-port'
V1 = ROOT / 'renders/fortress_multi'
V2 = EXP / 'heros_v2'
WB = ROOT / 'renders/fortress_multi/workbench'

THRESHOLD_BROKEN = 15  # hero-pair MAE below this = "Gemini just echoed IMAGE 2"
THRESHOLD_OK = 30      # above this = clear two-image pair


def _load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        b = np.asarray(Image.fromarray(b).resize((a.shape[1], a.shape[0]), Image.LANCZOS))
    return float(np.abs(a.astype(np.int32) - b.astype(np.int32)).mean())


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()[:10]


def main() -> None:
    print("=" * 78)
    print("v1 vs v2 hero chain validation")
    print("=" * 78)

    print("\n— hero pair MAE per shot (start hero vs end hero of same shot)")
    print(f"{'shot':>4}  {'v1 MAE':>8}  {'v2 MAE':>8}  {'verdict':<48}")
    structural = {}
    for n in (1, 2, 3):
        v1_h = _load(V1 / f'shot_{n:02d}/hero.png')
        v1_e = _load(V1 / f'shot_{n:02d}/hero_end.png')
        v2_h = _load(V2 / f'shot_{n:02d}/hero.png')
        v2_e = _load(V2 / f'shot_{n:02d}/hero_end.png')
        m1, m2 = mae(v1_h, v1_e), mae(v2_h, v2_e)

        verdict_v1 = "BROKEN" if m1 < THRESHOLD_BROKEN else ("OK" if m1 > THRESHOLD_OK else "WEAK")
        verdict_v2 = "BROKEN" if m2 < THRESHOLD_BROKEN else ("OK" if m2 > THRESHOLD_OK else "WEAK")
        structural[n] = (m1, m2, verdict_v1, verdict_v2)
        print(f"{n:>4}  {m1:>8.2f}  {m2:>8.2f}  v1={verdict_v1:<8}  v2={verdict_v2}")

    print("\n— cross-version repeatability (v1 hero_end_n vs v2 hero_end_n; same prompt, same input)")
    print(f"{'shot':>4}  {'hero MAE':>10}  {'hero_end MAE':>14}")
    for n in (1, 2, 3):
        v1_h = _load(V1 / f'shot_{n:02d}/hero.png')
        v2_h = _load(V2 / f'shot_{n:02d}/hero.png')
        v1_e = _load(V1 / f'shot_{n:02d}/hero_end.png')
        v2_e = _load(V2 / f'shot_{n:02d}/hero_end.png')
        print(f"{n:>4}  {mae(v1_h, v2_h):>10.2f}  {mae(v1_e, v2_e):>14.2f}")

    print("\n— byte-copy chain integrity (shot_N+1/hero should be byte-identical to shot_N/hero_end)")
    for n in (1, 2):
        v2_a = V2 / f'shot_{n:02d}/hero_end.png'
        v2_b = V2 / f'shot_{n+1:02d}/hero.png'
        same = md5(v2_a) == md5(v2_b)
        print(f"  v2 shot_{n:02d}/hero_end == shot_{n+1:02d}/hero ? {'YES' if same else 'NO  ⚠'}")

    print("\n— workbench framing references (ground truth — same in v1 and v2)")
    for a, b in [(1, 81), (81, 161), (161, 241)]:
        m = mae(_load(WB / f'wb_{a:04d}.png'), _load(WB / f'wb_{b:04d}.png'))
        print(f"  wb_{a:04d} vs wb_{b:04d} MAE = {m:.2f}")

    # === diagnosis ===
    v1_broken = [n for n, (m1, _, _, _) in structural.items() if m1 < THRESHOLD_BROKEN]
    v2_broken = [n for n, (_, m2, _, _) in structural.items() if m2 < THRESHOLD_BROKEN]

    print("\n" + "=" * 78)
    print("DIAGNOSIS")
    print("=" * 78)
    print(f"v1 broken shots (hero ≈ hero_end): {v1_broken or 'none'}")
    print(f"v2 broken shots (hero ≈ hero_end): {v2_broken or 'none'}")
    if not v2_broken:
        print("\n→ v2 has NO broken pairs. The v1 hero_end_3 was a ONE-TIME GEMINI FLUKE.")
        print("  Action: re-run downstream LTX shot 3 with the v2 hero set; expect tail artifacts to clear.")
    elif v2_broken == v1_broken:
        print(f"\n→ v2 broke at the SAME shots as v1 ({v2_broken}). DETERMINISTIC issue with the geometry pair / prompt.")
        print("  Action: rewrite the end-prompt to explicitly disambiguate IMAGE 1 vs IMAGE 2 framing.")
    else:
        print(f"\n→ v2 broke at DIFFERENT shots than v1 (v1={v1_broken}, v2={v2_broken}).")
        print("  Gemini is unreliable on this scene at this resolution. Need stronger guard rails.")


if __name__ == "__main__":
    main()
