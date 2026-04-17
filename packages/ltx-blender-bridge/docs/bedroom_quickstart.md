# Beginner's quickstart: bedroom scene → LTX-2 control passes

Zero-to-exported-passes in ~15 minutes, assuming you have Blender 4.2+ installed. No prior Blender knowledge assumed. Every instruction gives you exact clicks.

---

## 0. Blender layout cheat-sheet

Open Blender with your `.blend` file. The default window has:

- **3D Viewport** (big center area — where you see the scene)
- **Outliner** (top-right — hierarchical list of objects)
- **Properties** (bottom-right — tabs down the left edge, each a tiny icon)
- **Timeline** (bottom strip — animation scrubber + playback controls)

The **Properties** panel's icons, top to bottom (hover to see the name):

| Icon | Tab | What we'll use it for |
|---|---|---|
| 📷 camera | Render Properties | Pick render engine (Cycles) |
| 🖨️ printer | Output Properties | Set FPS, frame range |
| 🥎 cone | View Layer Properties | Enable Z + Cryptomatte passes |
| 🎬 film | Scene Properties | (ignore) |
| 🌍 world | World Properties | (ignore) |

Keyboard basics in the viewport:
- **Middle-mouse drag** = orbit the view
- **Shift + middle-mouse drag** = pan
- **Scroll** = zoom
- **Numpad 0** = look through the active camera
- **Numpad 1 / 3 / 7** = front / side / top orthographic views
- **N** = toggle the sidebar (shows selected object's position etc.)
- **T** = toggle the toolbar on the left

---

## 1. Set the render engine to Cycles

The `Z` depth pass only exists under Cycles or EEVEE-Next. If you're on the legacy EEVEE engine, the Z checkbox is missing — that's why you couldn't find it.

1. **Properties panel → Render Properties** (camera icon).
2. At the top, **Render Engine** dropdown → **Cycles**.
3. Under **Sampling → Render**, set **Max Samples** to **32** (we're making a proxy, not a final render; low samples is fast).

> Don't have a good GPU inside Blender? Cycles will fall back to CPU — slow but works. You can switch **Device** to **GPU Compute** in the same Render Properties tab, under **Device**.

---

## 2. Enable the passes we need (Z + Cryptomatte)

1. **Properties panel → View Layer Properties** (the cone icon, below the camera icon).
2. Expand the **Passes** section if it's collapsed.
3. Under **Data**, tick **Depth**. (In older tutorials it's called "Z" — same thing; Blender 4.x renamed it in the UI.)
4. Under **Cryptomatte**, tick **Object**.

**What is Cryptomatte?** A pass where Blender silently records, per pixel, *which object* is there. When we later ask "give me a mask for just the bed", it returns a pixel-perfect mask — much cleaner than rendering each object on a separate layer.

That's all. The script's compositor setup will do the rest at export time.

---

## 3. Set output resolution and frame range

1. **Properties panel → Output Properties** (printer icon).
2. **Resolution X = 768**, **Resolution Y = 512**. Both must be divisible by 64 — LTX-2's requirement. Other valid sizes: 512×512, 1024×576, 1024×768.
3. **Frame Rate = 24**.
4. **Frame Start = 1**, **Frame End = 121**. That's 5 seconds at 24 fps. (The formula `4n + 1` gives a frame count LTX-2 accepts — 121 is fine; so is 97, 81, 65.)

---

## 4. Find and (optionally) rename your objects

The script masks objects by name, so you need to know the exact names.

1. Look at the **Outliner** (top-right panel). Expand the scene collection.
2. Click any mesh in the 3D Viewport — it highlights in the Outliner, and its name appears.
3. **Rename** for clarity: double-click the name in the Outliner → type a clean name (e.g. `Bed`, `Wardrobe`, `Pendants`, `Stool`) → Enter.

You'll pass these names to `--matte-objects "Bed,Wardrobe"` later. Exact string match, case-sensitive.

---

## 5. Animate the camera (the part that makes this a *video* and not a still)

A static camera gives a nearly frozen output, regardless of how good the AI model is. You need motion. Simplest useful move: a **dolly-in through the door**.

### 5.1 Two-keyframe method (recommended for first test)

1. **Click the Camera** in the Outliner (it's called `Camera` by default).
2. Hover over the 3D Viewport, press **Numpad 0** — you're now looking through the camera's lens. A black frame appears showing exactly what the camera sees.
3. **Set starting pose (frame 1):**
   - In the Timeline at the bottom, drag the blue playhead to frame **1** (or type `1` in the frame field).
   - Enter **Walk Navigation**: press **Shift + `** (backtick, key above Tab).
   - You're now in FPS mode: **WASD** to move, **mouse** to look, **Q/E** for down/up, **Shift** to run.
   - Move the camera to just outside the bedroom door, looking in.
   - Press **Enter** (or left-click) to confirm. **Esc** cancels.
   - Hover over the viewport and press **I** → pick **Location & Rotation**. A yellow/green diamond appears on frame 1 in the Timeline — that's your keyframe.
4. **Set ending pose (frame 121):**
   - Drag the playhead to frame **121**.
   - **Shift + `** again → walk forward into the room → **Enter**.
   - Press **I** → **Location & Rotation** again. Frame 121 is now keyframed.
5. **Play it back:** press **Spacebar**. The camera smoothly interpolates between your two poses. That's your shot.

> Want to preview without rendering? Press **Numpad 0** (camera view) + **Spacebar** — instant playback of the animation.

### 5.2 "WASD auto-records" method

This is the behaviour you asked about — Auto Keying:

1. In the Timeline header, click the **circle icon** (just left of the playback controls). It turns red. Now every move you make drops a keyframe.
2. Set playhead to frame 1, enter Walk Navigation (**Shift + `**), move around with WASD, exit (**Enter**). Keyframes appear automatically.

Caveat: Auto Keying only keyframes at the moment you exit Walk Navigation, not continuously while you're walking. So in practice the result is the same as the two-keyframe method, just with fewer menu clicks. Leave Auto Keying **off** when doing other work — it quietly keyframes everything, which is a common source of confusion.

### 5.3 Curve-path method (for later, smoother moves)

1. Add a Bezier curve: **Shift + A → Curve → Bezier**. Shape it roughly along the path you want.
2. Select the Camera, then **Shift-click** the curve (curve becomes active).
3. **Ctrl + P → Follow Path**. The camera is now glued to the curve.
4. Select the curve → Properties → **Object Data Properties** (curve icon) → **Path Animation** section → set **Frames = 121**.

Overkill for now — the two-keyframe method is enough.

### 5.4 Save your work

**Ctrl + S**. Name it `bedroom.blend`.

---

## 6. Install ffmpeg (one-time)

The export script stitches PNG sequences into `.mp4` using ffmpeg. Check if it's already installed:

```bash
ffmpeg -version
```

If "command not found":
```bash
sudo apt update && sudo apt install -y ffmpeg
```

---

## 7. Run the export

From the repo root:

```bash
blender --background bedroom.blend \
    --python packages/ltx-blender-bridge/src/ltx_blender_bridge/blender_export.py \
    -- --out ./renders/bedroom_shot_01 --matte-objects "Bed"
```

While it runs you'll see Blender's progress in the terminal (one line per rendered frame). At 32 samples, 768×512, 121 frames on an RTX PRO 6000 it should take roughly **30–90 seconds** for the full animation.

When it finishes, check `./renders/bedroom_shot_01/`:

```
depth.mp4       ← grayscale, near=bright, far=dark
matte.mp4       ← white where the Bed is, black everywhere else
hero.png        ← proxy render of frame 1 (for first-frame conditioning)
camera.json     ← per-frame camera transform + motion_class="dolly_in"
```

Play them back to sanity-check:
```bash
ffplay ./renders/bedroom_shot_01/depth.mp4
```

---

## 8. Common things that go wrong

**"Object 'Bed' not found"** — the script prints all available object names. Copy the exact one from that list.

**Depth video looks blown-out / flat** — per-frame normalization got confused (probably a very large or very small scene). Try fixed-range normalization:
```bash
--depth-near 0.5 --depth-far 10.0
```
Pick `near` as the closest point the camera sees (~0.5 m in front of lens is fine) and `far` as a bit past the farthest wall. To find these numbers: select the camera, press **N** to open the sidebar, look at the **Item** tab for its position; eyeball the far wall distance in the viewport.

**Matte is all black** — cryptomatte pass isn't enabled. Re-check step 2. You can open the `.blend` after an export attempt — Blender logs node-tree errors to the terminal you launched it from.

**Render is 10× slower than expected** — Cycles is on CPU. Render Properties → **Device → GPU Compute**. If you don't see GPU Compute, check **Edit → Preferences → System → Cycles Render Devices** and enable your GPU (OptiX for NVIDIA).

**Numpad doesn't work on your laptop** — Edit → Preferences → Input → tick **Emulate Numpad**. Then use the top-row number keys instead.

**Camera looks wrong in final video** — Check `camera.json` → the `motion_class` field. If your move is a dolly-in but it shows `static`, the camera didn't actually animate — re-do step 5.

---

## 9. What's next

Once `depth.mp4` and friends look right, you'll pass them through `ICLoraPipeline` (runner coming) with IC-LoRA-Union-Control + a camera LoRA matching the `motion_class`. That generates the stylized video.

For style consistency across multiple shots (e.g. a whole film set in this bedroom), we'll either:
- Reuse the same `hero.png` seed/lock across shots, or
- Train a small style LoRA on ~30–100 reference images (handled by `ltx-trainer`).
