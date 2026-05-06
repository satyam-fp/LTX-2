---
id: "XXX"
title: "Short descriptive title"
date: 2026-XX-XX
status: planning           # planning | running | completed | abandoned
parent: null               # parent experiment id, or null for roots
base_recipe: null          # which baseline shot this starts from (e.g. "shot_07")
tags: []                   # free-form tags: [hero, gemini, resolution, prompt, chain, ...]
scene: bedroom
resolution: null
seed: 42
rating: null               # 1-10, filled after run
promoted_to_baseline: false
---

## Hypothesis
Why are we running this? What change do we expect, and why do we think it will help?

## Changes vs parent
| Axis | Parent | This | Why |
|---|---|---|---|
| ... | ... | ... | ... |

Everything not listed should be unchanged from the parent, so isolating the effect of this change is clean.

## Inputs
- Scene: ...
- Control passes: ...
- Prompt: ...
- Seed: ...
- Pipeline: ICLoraPipeline (distilled 22B)
- LoRA stack: ...

## Commands
```bash
# Exact commands to reproduce, in order
```

## Output
- File(s): absolute path to the mp4 or image produced
- Resolution: WxH
- Duration: Xs (N frames @ Mfps)
- Size: X MB
- Wall time: ~Xs

## Observations
### What worked
- [ ] ...

### What didn't / surprises
- [ ] ...

### Side-by-side vs parent
- [ ] Opened [parent output] vs [this output]; noticed ...

## Conclusion
Keep / abandon / promote to baseline — one sentence on why.

## Next experiments branching from this
- 0XX: ...
