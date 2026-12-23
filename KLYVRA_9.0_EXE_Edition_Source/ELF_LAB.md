# KLYVRA 10.25 — single-character art laboratory

No version bump or installer release. Keep the previous application build intact.

## Why the prior dark-elf draft failed

The v13 pure geometry draft was legible as a costume silhouette but visually
lost pointed ears, the lilac updo, visible eye color, gold jewelry, natural
hands, belt, pouch, dagger and detailed boots. Technical alpha/edge checks
did not imply approval of anatomy or artwork.

## Controlled SDXL experiment

`elf_lab.py` performs plain SDXL img2img rather than the generic draft. A paired
seed 137 experiment changes only denoising strength: 0.20 versus 0.35; 40
scheduler steps, DPM++ 2M Karras, CFG 5, 768×1152 CPU preview (the engine
returns the original canvas size, not a native 1024×1536 render). Raw output
and independent alpha extraction are retained; copying the source alpha is
explicitly disabled. A native 1024×1536 trial is available for local CUDA.

The public branch uses only the previously published, hash-verified original
reference; this is a pipeline control, not the newest costume design. The
newer approved costume is local-only and is not committed or uploaded. The
local command requires the exact approved review record and checks both the
reference and its caption hashes:

```
python elf_lab.py retain LOCAL_OUTPUT --reviews LOCAL/reviews.json --sample-id APPROVED_ID --native
python elf_lab.py refine OTHER_LOCAL_OUTPUT --reviews LOCAL/reviews.json --sample-id APPROVED_ID --native
```

Public GitHub Actions test uses a dedicated branch and workflow; no Windows
build. A successful denoising trace and output image are mandatory. An
inference failure is never substituted with a procedural draft.

## Human quality gate

For each trial compare the full-body sprite and inspect hands/face at actual
resolution. Reject when any mandatory characteristic is missing:

- Clearly adult compact anatomy, believable shoulder/elbow/knee alignment,
  readable wrists, complete fingers and boots, no extra/missing limbs.
- Same face, distinctive ears, eye color, hair silhouette and jewelry as
  the selected reference; no arbitrary haircut or human-ear substitution.
- Same recognizable medieval costume, gold edging, belt, pouch and footwear;
  believable cloth folds and consistent lighting direction.
- Deliberate line weights, coherent flat-colour planes, two-tone graphic
  shading and controlled highlights; no noisy seams, glossy 3D or blur.
- Full frame, a single sprite and clean transparent background.

Silhouette and palette measurements are advisory; similarity alone is not
art improvement. A low-noise candidate may simply reconstruct the reference,
and is not evidence of stable novel poses. Do not auto-approve a candidate
for game integration or LoRA.

## Identity-specific LoRA intake

`elf_identity_intake.py` stages the exact approved source and caption with
matching checksums, a hold marker, and a prospective pose schedule. It does not
produce a training manifest or weights. Future identity learning must have
distinct authorized originals with the same costume and face, plus an
independent held-out view. General style LoRA still requires independent
source families; variants, padded images and unapproved generated samples do
not create new families. No permission to publish or cloud-train is inferred.
