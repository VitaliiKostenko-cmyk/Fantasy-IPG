# Fantasy I.P.G. 2 — character art direction: original_cel_rpg_v1

The user selected a unified drawing direction. Observe broad visual principles, without
reproducing specific third-party characters, likenesses, game assets, costumes, interfaces,
or screenshots. No game screenshots have been added to a training set.

## Essential visual properties

- Hand-drawn 2D sprite illustration: clean, warm dark ink, strong outer contour, lighter
  interior strokes, selective details rather than dense rendering.
- Large clean color areas; one main shadow tone plus a limited deeper accent. Small
  localized graphic highlights, slightly softened transitions only where appropriate.
- Expressive readable eyes, economical nose and mouth lines; hair in deliberate
  coherent locks with broad highlight shapes rather than many thin strands.
- Natural stylized adult build, compact or tall according to character design; anatomy
  and joint positions consistent across poses, no arbitrary elongation. Do not treat
  reference poses or individual silhouettes as a universal character template.
- Distinct original character design and opaque costume; legible cloth folds, restrained
  ornaments and coherent palette. No cinematic lighting, photorealism or 3D-render look.
- Full-character shots should show head, hands and footwear as specified, isolated on
  a neutral background ready for later matting. Portraits and detail shots are separate
  shot types; the style profile does not force full-body framing onto every request.

## Acceptance review

Score each criterion 0–5 against the written art direction, then obtain human approval:
line clarity, flat-color/shadow separation, facial readability, coherent hair,
proportions/joints, pose, outfit design, original identity and layer readiness.
Reject visibly distorted fingers, limbs or facial features, inconsistent colors,
unreadable contour, and excessive detail or painterly rendering.
Do not substitute pixel deltas or pipeline success for human visual review.

The default sprite prompt in local_engine.py now uses this generalized art direction.
A prompt profile guides generation, but does not establish exact style fidelity;
original authorized training data and a validated LoRA are still required.

## Baseline (actual CI run 50296564111)

SD 1.5, CPU, seed 42, 384 x 576, 12 requested steps, elapsed 116.468 s including loading.
Generated a PNG (not transparent). Visual review: weak face, overly complicated outfit,
uneven lines and colors, insufficiently clean stylized shapes. Reject for art approval.
Do not use it as a training reference. It establishes that full-weight inference works,
not that the model is suitable for production art.
