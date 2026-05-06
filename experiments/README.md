# Experiments

Lightweight experiment tracking for the LTX-2 × Blender video-gen pipeline. Every change we test gets its own numbered directory with a single `experiment.md` file capturing hypothesis, inputs, exact commands, outputs, observations, and conclusion.

## Layout

```
experiments/
├── TEMPLATE.md              # Copy this when starting a new experiment
├── INDEX.md                 # Auto-regenerated table of all experiments
├── 010-upgrade-hero-with-gemini/
│   └── experiment.md
├── 011-...
└── ...
```

IDs are zero-padded monotonic (`010`, `011`, ...). Slug is a short kebab-case descriptor.

## Workflow

### Starting a new experiment
```bash
.venv/bin/python -m ltx_blender_bridge.tools.exp new upgrade-hero-with-gemini --parent 007 --base-recipe shot_07
# → creates experiments/0NN-upgrade-hero-with-gemini/experiment.md from TEMPLATE.md
#   with id, date, parent, and base_recipe pre-filled
```

Open the new `experiment.md`, fill in **Hypothesis** and **Changes vs parent** *before* you run anything. That commits you to a prediction and makes post-hoc rationalization harder.

### During and after the run
1. Add commands to the **Commands** section as you iterate.
2. Record output paths + wall time in **Output**.
3. After eyeballing the result, fill in **Observations** and **Conclusion**.
4. Set `status: completed` and add `rating: <1-10>` to the front-matter.

### Regenerating the index
```bash
.venv/bin/python -m ltx_blender_bridge.tools.exp index
# → rewrites experiments/INDEX.md
```

### Promoting an experiment to baseline
```bash
.venv/bin/python -m ltx_blender_bridge.tools.exp promote 010
# → sets promoted_to_baseline: true on experiment 010
# → run `exp index` afterwards to refresh the index
```

Baselines also get recorded in the project memory (`winning_recipe.md`) so future conversations and team members can see what the current "best recipe" is.

## Rating scale (1–10)

Used subjectively to compare runs. Rough calibration:

| Rating | Meaning |
|---|---|
| 1–2 | Broken / bad enough to abandon |
| 3–4 | Worse than parent on the metric we're testing |
| 5 | Neutral / indistinguishable |
| 6–7 | Noticeably better on target axis |
| 8 | Clearly better overall, baseline candidate |
| 9 | Promoted to baseline |
| 10 | Reserved — would need a step-change improvement |

## What goes in git

Everything here: `experiments/` is tracked. Output mp4s and renders are **not** committed (the root `.gitignore` excludes `renders/`, `models/`, `*.mp4`, `*.png` etc.). The experiment entry references those paths, so even if the artifact is gone from disk, future readers can see what it was and how to reproduce it.

## Linking to improvements.md

`docs/improvements.md` is the forward-looking roadmap (things to try). `experiments/` is the backward-looking record (things we tried). When picking the next experiment, pull from `improvements.md`; when it's done, reference the experiment ID back in `improvements.md` if that lever is now resolved.
