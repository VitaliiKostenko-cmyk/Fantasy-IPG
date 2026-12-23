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

## 10.7 — directed character artwork

`original_cel_rpg_v1` remains the dataset lineage ID; the updated full-character
conditioning is recorded as `cel_rpg_2026_12_v2` (prompt revision, not trained weights).
Both SDXL encoders prioritize one clothed adult, full-body framing, requested
view and pose; encoder 2 emphasizes clean ink, flat colors and cel shadows.
Rear views omit frontal face cues. The art checklist leaves judgments pending
human review and marks rear-view facial readability not visible. General visual
direction only: no third-party screenshots, character likenesses or extracted
game assets used for generation or training.

The front/neutral, front/alert and front/seated OpenPose routes use an original
rig and the SDXL OpenPose checkpoint, not the default Canny checkpoint.
The seated guide foreshortens projected thighs, without altering the source
rig lengths. Identity conditioning is optional and distinct from img2img.
Three-quarter, side and back are text-conditioned; consistency is not guaranteed.
The default technical QC remains conservative; no automated anatomy/style approval.

Wardrobe variants use an approved dressed base and approved aligned local
masked edit. The exported transparent patch contains only the changed opaque
pixels, with a source-bound selection and exact recomposition check. It does
not synthesize concealed anatomy or independently recover occluded clothes.

## 10.8 — reject sheet layouts and preserve raw frame evidence

Revision cel_rpg_2026_12_v3 explicitly rejects inset portraits, character sheets,
rectangular background panels, and anatomical defects. Dual negative prompts
prioritize anatomy and visual style independently inside the tokenizer limits.
The structured SDXL positive prompts both prioritize an isolated full-body
sprite and plain background. A rejected composition triggers targeted retry
without changing a constrained reference/mask/control canvas. This is conditioning,
not a trained style weight. A visual review is still mandatory.

The matte gate records long contrasting runs along otherwise uniform individual
raw frame edges, including gradient backgrounds. It cannot silently turn that
evidence into a pass via segmentation. The alpha QC detects substantial smaller
secondary regions and long wide outer rectangular bands. These are conservative
heuristics (not semantic person count, anatomy recognition or exact segmentation).
A clean result still needs human review of form, clothing, face and pose.

The completed 10.7 trial (run 50702286395) still clipped both candidates, and its
actual CLIP prompt audit showed both encoders lost final costume/footwear clauses.
The v3 packer now keeps whole comma-separated clauses: encoder 1 prioritizes
appearance from the beginning, encoder 2 retains the opening identity clause
and prioritizes later costume details. This does not guarantee visual compliance.
The trial retains seed 137 for the elf and uses a fresh independent herbalist
seed 193 to avoid repeating the same problematic latent composition.

## 10.9 Spatial composition draft
For original clothed adult full-body sprites, the optional SDXL img2img mode
starts from a project-generated geometric, neutral costume silhouette. Front
and three-quarter views support neutral, alert, and seated poses; the guide
leaves space around hair, hands, and boots. It is not final character art and
does not reproduce a third-party asset. The actual diffusion result still has
to pass the normal raw-frame, matte and studio QC gates and a human art review.
Structured text-only generations may retry with the draft after a framing or
panel failure; external references and ControlNet inputs are never silently
replaced. Draft-derived outputs cannot enter the independent LoRA intake.

## 10.10 Review-driven changes
The actual 10.9 elf had a blank face despite passing the framing gate;
the alert herbalist was too small. Use composition draft v2 with simple
facial landmarks, narrower alert projection and increased denoising. The
head-region flat-color warning is deliberately restricted to draft output,
not a general anime face classifier. All four 10.8/10.9 candidates were
rejected for game art and training. See the run-specific review JSONs.

### 10.11 feedback (actual SDXL run 50885157700)
The face and framing improved. Dark elf: wrong hair/ears, exposed midriff,
high heels; herbalist: open coat, light trousers, tall boots, residual ground
shadow and speck. Both remain rejected, not eligible for LoRA. Emphasize
original adult clothed designs, restrained cel shading, specific closed outfit,
stable poses, practical shoes and isolated silhouettes. Keep technical QC and
operator art approval separate.

Latest operator feedback: the linework and shading of the original cartographer
are close, but body proportions and fantasy genre are not the target. Retain
the drawing direction, prefer compact adult characters (approximately 6–6.5
head heights as a provisional guide, not an exact character measurement),
slightly larger readable heads and shorter legs. Prefer original medieval
fantasy tunics, fabric, leather, clasps and practical boots instead of modern
travel jackets. Hold this cartographer out of LoRA style training pending revised
art approval; local training permission is not revoked.

## Confirmed proportion and genre direction — 2026-12-21

The operator confirmed the supplied screenshots as a high-level proportion
and genre target, not as assets to reproduce. Retain original, fully clothed
adult characters. The screenshots are not training data or direct conditioning
inputs; use newly authored guides and authorized original references only.

- Aim for compact stylized adults, with a legible, moderately larger head,
  balanced torso-to-leg lengths, natural shoulders and joint placement, and
  expressive face and hands. Avoid fashion-illustration elongation, tiny heads
  and chibi/childlike proportions. The existing neutral 6.36-head guide is a
  starting approximation; a practical 6–6.5 head-height range is a design
  interpretation, not a measurement of the supplied screenshots or a hard
  rule for every species, pose or camera angle.
- Allow different adult heights, builds and silhouettes across original human,
  elven and other fantasy characters; preserve bone lengths and character
  identity across views and poses. Fantasy ears, hair and headwear do not count
  as head height. Review foreshortened poses against the same character's
  neutral standing design, not against the projected height.
- Favor warm, handwritten contour lines, clearly separated cel-shadow shapes,
  simple color masses, selective highlights, readable eyes and distinct hair.
- Favor medieval fantasy worldbuilding: original tunics, layered fabrics,
  leather, belts, clasps, boots and role-appropriate equipment. Avoid the
  contemporary expedition-jacket silhouette; do not copy any specific costume,
  character or UI from the screenshots.
- Accept only complete, anatomically coherent clothed original sprites with
  dimensions and framing checked independently from artistic approval. Compare
  the next SDXL benchmark with these qualitative criteria and the project
  guides; no automatic style approval or use in LoRA merely because a technical
  test passes. Obtain a revised original reference and an explicit art approval
  before using it for the style dataset.

## 10.12 review-driven updates (actual run 50889603955)
Two 10.11 candidates rendered successfully but both failed the ground-shadow
gate. The elf still had long legs/small head and differed in outfit; the second
had a readable face and fantasy wardrobe but unwanted sword/torch and inaccurate
costume. Both are rejected for game art and LoRA, including their cleaned mattes.
The original guide revision v4 gives a slightly larger jaw-defined head, about
6.12 head heights in neutral standing, and a more restrained alert stance with
bent elbows and hands near the torso. Identical bone lengths across poses.
For directed drafts, use .88 img2img strength to try to retain more guide geometry
without the low-denoising failure seen in 10.9. This is a new hypothesis, not a
measured SDXL improvement yet. Compact benchmark prompts explicitly specify
closed costumes, flat boots and empty hands. Real rendered proportions still
require human visual confirmation.

## 10.13 — actual review of SDXL run 50902292366

The pretrained run produced two 640 × 960 single-character frames. Both had
readable faces and recognizable medieval fantasy costumes, without the
previous unwanted sword/torch. Neither met the approved artistic direction.
The elf still had long legs, tall boots, long sleeves and no reliably
requested elven ear/hair details. The herbalist had tall boots and pale
trousers, and only five pixels of head/foot margin. The elf's pale warm
ground shadow and enclosed white gaps had incorrectly passed technical QC.
The v2 shadow screen covers the wider low-chroma tinted band; the repair
can choose a stable sub-run of a gradient and is restricted to a thin
exposed connected ground patch. On the same real source, alpha-only repair
removed 31,423 pixels, including the leg gap and two side gaps; RGB remained
byte-identical. Fine light edge fringes and all artistic defects still need
review. Both raw frames, mattes, generated layout and cleaned elf remain
rejected for game art and LoRA.

Original composition draft v5 uses tapered limbs, better jaw and eye cues,
a continuous opaque tunic with belt, collar and folds, and explicit flat
short boots. The alert projection no longer compresses unrelated joints.
A frame retry shrinks the draft's canvas occupancy and, for repeat draft
generation, uses .84 rather than .88 denoising strength. Selected benchmark
cases use the revised .84 draft; reduced denoising may retain geometric cues
but risks mannequin-like render, requiring verification. Shorter positive
anchors reserve more CLIP tokens for costume and identity; style suffixes
are packed as complete clauses rather than truncating a final phrase.
These are hypotheses until the next full-weight run is inspected.

LoRA review: local permissions on the previously approved exact original are
unchanged. The previous cartographer remains on art hold. An independent
new original herbalist was explicitly not approved for the target
proportions/style; keep it local and excluded from training. Readiness
checks enforce held style status even with a stale approval flag, and the
trainer refuses datasets marked HOLD_STYLE_REVIEW. Rejected source hashes
are checked through provenance, not just prepared image bytes. One eligible
independent family is not sufficient to train a generalizable style LoRA.

### 10.14 — actual SDXL run 50905010819
Both 640×960 drafts passed 10.13 technical checks, but the elf has an unwanted sword, incorrect skin/hair and tall boots; the herbalist has light trousers, tall boots, broad stance and weak hand anatomy. Both have enclosed white pockets. Neither is approved. Original raw/matte/layout and locally modified candidates are excluded from training by hash. The independent alpha-only pocket heuristic removed 2776 and 6615 pixels respectively without modifying RGB, and both corrected drafts pass technical QC. It is conservative but not semantic clothing/anatomy recognition; visual review remains mandatory. Revised original 6.1-head standing guide, quieter stance, distinct short boots and darker trousers, longer hand guides, complete deduplicated negative clauses and .80 quality-trial strength are proposed fixes pending actual new SDXL results. User rejected the separately generated archivist on style/proportions; no additional training permission or eligible sample. No artistic LoRA training was performed.

### 10.15 — approved original character profile
The user approved a restored original lavender-skinned elf in the purplish-gold medieval outfit and separately approved a neutral base-layer study as the visual proportion target. Fixed prompt profile `klyvra_dark_elf` records identity, body, wardrobe and cel-shaded style separately; the dialogue supports explicit local reference import with SHA-256, controlled view and pose, and a hash-bound retry. Unlike arbitrary img2img edits, a locked profile's canonical prompt is not automatically rewritten on retries, and experimental LoRA is excluded. It is a text/IP-Adapter constraint, not a guarantee of pixel-exact clothing or anatomical geometry. No new private artwork is distributed in the repository. The user confirmed permission for local ML only on the clothed reference. Two eligible samples share one design family, so independent-style LoRA training remains blocked. The base-layer image is not used for training.
Actual SDXL run 50911144173: both technical passes, both art rejected; elf no sword but incorrect skin/hair and elongated legs; sage dark trousers and good inner alpha but visible pale cast residue near boots. New pale-floor gate flags elongated pale lower-silhouette components without erasing possibly valid footwear; regenerate instead. Profile benchmark tests the approved text specification on pretrained SDXL without private reference images; actual visual fidelity needs review.

### 10.16 — sole TENKO original art direction
The user's label TENKO denotes the approved broad art direction: original
clothed adult fantasy RPG sprites, clean fine ink, cel shading with secondary
soft shadows and consistent face, hair and proportions. It is not a pretrained
model or permission to copy specific game assets. Nine canonical original
profiles now use the same direction; only the earlier dark-elf design has an
independently approved reference. Eight additional costumes are proposals,
not visually approved sprites. Keep exact local references private; a visual
import is not authorization to train. Prior 10.15 reference manifests remain
valid. Profile text, identity art and wardrobe are distinct; a profile ID is
not evidence that SDXL reproduced it. Each view and pose needs art review.
Run 50941607936 had wrong hair/skin/wardrobe and a decorative floor arch.
The paired pale ornament check flags that real matte without deleting pixels.
It is scoped to the dark-elf standing design and is not a general detector.
Text-only comparisons and manual review remain necessary. The LoRA sample
count/eligibility is unchanged; the rejected run is excluded from training.

### 10.17 — profile review and local reference intake
The nine original costume specifications and single TENKO direction are
unchanged. Each profile now has a 4-view by 3-pose review matrix: only a
technically valid, hash-bound, canonical candidate with explicit human review
counts as approved. Multiple candidates in one slot do not inflate coverage.
The palette-band comparison is advisory, not a semantic measure of anatomy,
clothing or identity; any difference must be assessed visually. Local original
reference intake into LoRA binds the source and normalized image hashes to the
canonical design family, and never inherits training permission. A separately
approved original is required for each new independent family. The current
private training set has not been expanded or trained.
The SDXL encoder prompts explicitly retain full clothing and compact adult
proportion cues for all nine designs. The next real-weight benchmark compares
the original guard in text-only mode against the preceding composition-draft
run at identical seed/size/steps; no visual improvement is presumed.
Actual run 51039931511: both technical passes (640×960); neither passes art
review. The dark elf has a clean silhouette but pale skin, different hair,
face, cape and boots. Guard has a masculine appearance, gray costume and
unsheathed dagger; wrong canonical identity. Exact raw, matte, layout and
pre-repair hashes are excluded from LoRA. Guard's default without a reference
now uses text-only generation experimentally. Both encoders prioritize an adult
woman in clothing; negatives specifically address masculine identity and the
guard's erroneous costume/weapon. This is a proposed fix, not verified art.

### 10.18 — profile color guides and safe pipeline transition
Run 51042163481 rendered the dark elf only; the guard stopped before inference
because changing mode triggered another cold SDXL load with 6.6 GiB free RAM
versus the conservative 9 GiB requirement. Plain resident SDXL text/img2img can
now share the same UNet, VAE and dual text encoders through from_pipe, with a
fresh scheduler and cleared embeddings; ControlNet, IP-Adapter, LoRA, inpaint
and offload modes keep safe cold-load checks. No RAM requirement is lowered.
The elf was technically passed in the old run but had a pale instead of
lavender complexion, wrong hair and costume, and a partly transparent fur
collar. At tolerance 28 versus 8, the upper region has 3,449 unstable pixels,
largest connected region 3,091, exceeding a 1,692 pixel threshold. The new
profile-matte gate detects this ambiguity without restoring pixels. The exact
rejected raw, matte and layout hashes are barred from LoRA. Nine independent
original palette guides encode only broad material colors, not a learned
identity or new approved artwork. Dark elf uses a pale blue-gray backdrop and
a no-fur-collar negative; actual quality is unverified. Three-case SDXL trial
covers edit → text → edit (elf, guard, forest elf). Local approved training
set remains two eligible samples from one family; no independent rights added.

### 10.19 — costume-specific guides and nine-profile benchmark

Run 51046832653 completed three real SDXL renders (206.606, 201.712,
159.727 seconds; two warm mode switches, zero repeated load seconds).
Dark elf: incorrect skin/hair/cape/boot identity, detached matte residue.
Guard: architectural arch/pillars touching the frame, matte rejected.
Forest elf: technically isolated, insufficient face/costume fidelity.
None are artistically approved. New disconnected lower peripheral
neutral-fragment guard flags the 358-pixel real-run remnant without
changing pixels. Retain the exact raw/matte/layout rejection hashes.

V8 guides are distinct spatial costume priors, not final art: gold-edged
cape, tall boots, pauldrons/quilted torso, split skirts/robe, apron,
braids, animal ears and a tail. Fixed rig and profile SHA-256 retained.
Use 0.78 draft strength experimentally for profile generations; wardrobe
priority on encoder 2 complements identity on encoder 1. Three CI batches
cover all nine original clothed designs with one 640x960 seed each.
No external screenshot, guide, or rejected benchmark image is a training
reference. Local LoRA remains blocked by the independent-family gate.

### 10.20 — original costume geometry and review evidence

V9 narrows the over-wide upper silhouette of the unarmored profile guides
without altering the canonical rig or profile records. The blonde elf now
uses a cool pale blue-gray backing to separate light facial/garment pixels.
Both encoders request secondary cel shadows; the second prioritizes natural
shoulders and costume, with explicit negative weapons for peaceful designs.
The nine matched seeds retain previous dimensions, steps, strength and
guidance for controlled comparison. The change is experimental, not a
guarantee of precise anatomy, likeness, style or transparency.

Guide advice records five normalized silhouette widths, aspect ratio and
three approximate palette bands, with a dark-elf warm-peach cue. It never
changes pixels or grants an automatic approval. The local LoRA readiness
report now tracks all nine canonical source families separately. Runtime
release drops the CPU ONNX matte session as well as diffusion and embeddings;
warm compatible generation still reuses the same resident models.
The first available 10.19 batch (51113994077/b) yielded three full renders,
two technical passes and no artistic approvals. Blonde matte had 1,925
unstable upper-region pixels and two thin colored ground traces, which the
new profile floor-line gate now detects without pixel removal. Witch and
noblewoman had coarse anatomy/costume deviations; the latter gained a sword
not requested by the canonical design. Exact output variants enter the
rejected-training ledger. Other batches are recorded only on retrieval.

### Iteration 10.21
Review runs 51113994077 (eight images) and 51117664384 (four images) as draft candidates; subjective identity, anatomy, rendering and outfit defects are recorded in the rejected-sample ledger. Nine independent CPU tasks replace sequential three-character batches; retry only failed tasks. Human-faced rabbit-eared and cat-eared original adult characters retain their distinct costume design. Revised guide silhouettes and facial cues are composition hints, not validated anatomy. Original profile hashes and local approval provenance are unchanged. No candidate is automatically approved for LoRA.

### Iteration 10.22
Use single, human-first ear-bearing identity cues in each encoder, preserving the original design hashes. Tune per-profile img2img strength, separate ear, hair and human face planes, and differentiate footwear and costume materials. Real run 51124713111 and retry 51117664384 revealed attached broad contact ovals and upper-face/footwear material drift; the new non-destructive floor gate and advisory color check flag these observations. No anatomy or identity is certified automatically. Manually select a specific roster case in CI to retry infrastructure failures without restarting unrelated cases.
Both requested CI runs subsequently completed after retry: nine actual SDXL candidates per run (18 total); each original technical gate accepted seven for review and rejected two. The named reports retain all nine reviews per run and hashes of the raw, matte and layout candidates. Latest forest elf, bartender and noblewoman still diverge on hair, footwear, garment construction and hands. The skirt and waist-apron prompts and noblewoman's original guide now explicitly preserve those garment details. No candidate is accepted for production or training merely by passing the technical gate.

### Iteration 10.23
Run 51360358637 originally rendered eight of nine costume profiles. Witch was blocked at CPU preflight (14.2 GiB, no native BF16; FP32 requires approximately 15 GiB); retry failed jobs only. Review raw/matte/layout hashes in the original-only rejected-sample ledger. Human faces recovered for catfolk and rabbitfolk, but flat, stiff outlines, schematic hands, incomplete costume details and hair drift remain; blonde detail and guard upper matte failed technical gates. V12 raises profile-specific img2img denoising modestly to let SDXL elaborate original composition guides; add outlined eye planes, cheek highlights, fabric folds, gentler closed toes, a contrasting light blue-gray guard background and explicit wardrobe accents. No profile identity record is changed. Keep technical gates unchanged; never silently accept or erase suspected missing upper detail. Under warm CUDA allocator pressure trim only idle reserved blocks when free VRAM is below 1.5 GiB and idle reserve at least 0.5 GiB; preserve live weights and explicit dimensions. Actual VRAM savings require GPU measurement. LoRA training remains gated by independent approved original source families.
The retry succeeded: all nine real SDXL v11 renders are now retrieved, seven technically eligible for visual review and two rejected by the technical gate. Witch has a human face, lilac hair and a purple layered garment, but rigid angular shoulders, schematic hands, undetailed brooch and a pale footwear fragment still prevent art approval. The final nine-profile review hash ledger includes the retry, without approving any new image for LoRA.

### 10.24 / v13
Original costumed profile design only. Strength reduced selectively to keep costume geometry (not a likeness guarantee), with distinct silver guard plates, noble jacket lapels, leaf clasp, and courier scarf. Signature-like detached marks are held for review; paired tinted arm pockets are candidate-only alpha repairs. No game screenshots or unapproved candidates enter LoRA.

### 10.25 — v14 (original clothed fantasy, TENKO direction)
On v13 run 51371594892 the initial three successful sprites show recognisable
costume palettes but simplified faces, static shoulders and insufficient
identity-specific features. Six first attempts were rejected by conservative
CPU RAM/BF16 preflight and were rerun. Results and holds are hash-bound in the
review ledger; no screenshot or unapproved image is a training source.
The frontal projection now actually applies the named-profile shoulder taper;
hands mirror their thumb side, cape/pouch, robe clasp, closed boot shape and
hair bun are reinforced. Two CLIP encoders put hair/eye/complexion cues before
optional style and accessory text. Advisory flat-material and opaque fringe
metrics never modify art or grant approval. Optional CUDA conditioning caches
are evicted at low free-memory pressure before replacing the resident model.
V14 remains a testable new revision, not confirmed artistic equivalence.

V13 retry evidence: two remaining arm windows were observed in the catfolk
and bartender cutouts. A tightly bounded candidate-only repair adds 4212 and
4788 transparent pixels respectively over the previous matte. The first
requires stronger rim and color evidence, paired opposing pockets and the
existing global area limit; the second permits a small gradient only inside
a strongly ink-enclosed near-white arm pocket. All RGB pixels remain unchanged.

Full run 51371594892: nine real v13 sprites after retrying six initial
preflight failures. Technical gates returned needs_review for all nine;
manual review explicitly holds all nine. Blond elf has missing arm spans
already in the raw image: the new neutral-front silhouette advisory detects
the unusually narrow upper bands without asserting anatomical recognition.
Conditioning v9 explicitly requests both arms and penalizes detached hands for
that profile. The earlier v14 run 51379756822 uses v8 conditioning, so it is
not evidence that this last corrective change has already succeeded.
