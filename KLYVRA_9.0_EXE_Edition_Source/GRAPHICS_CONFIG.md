# KLYVRA 10.12 — integrated SDXL graphics

The full tested graphics implementation from klyvra-graphics-sdxl is integrated into the
Studio. Default family SDXL. The dialog generates up to two single-character candidates.
An attached reference enables img2img and IP-Adapter; the second attached image is an aligned,
precomputed ControlNet map (default Canny). The source alpha is retained during editing.
For new opaque images, border-connected matting is attempted first, with CPU ISNet fallback.
Technical checks reject insufficient transparency, clipped/too-small subjects, large
disconnected regions and probable filled panels. Results are candidates, not art approvals.
The JSON report binds raw and processed images by SHA-256 and includes seeds, actual inference
configuration and timing. No automatic writing into the game or training approval.

Configure using the environment variables described in GRAPHICS_DEV.md.
Use KLYVRA_GRAPHICS_IP_VARIANT=plus for SDXL IP-Adapter Plus; configure a compatible control
model via KLYVRA_GRAPHICS_CONTROL and a local approved LoRA via KLYVRA_GRAPHICS_LORA.
The optional adapters download on first use; a CUDA GPU is recommended for quality trials.
Read ART_DIRECTION.md for the approved original art direction. The style prompt is not trained weights.

LoRA intake, permission review, SHA-256 provenance, group-separated train/validation dataset
and trainer launch plan are documented in GRAPHICS_DEV.md. Use original_lora_intake.py and
lora_review.py to obtain explicit authorized human reviews before preparing datasets. No
trained artistic LoRA is bundled; rejected and pending candidates must not train it.

Studio 10.2: mask and coordinate-based local corrections preserve exact alpha and pixels outside selection; rejected no-op edits are logged. QC retry adapts negative prompts from technical issues. CPU load checks available RAM conservatively; no automatic model-family downgrade.

Studio 10.3: available VRAM drives cold automatic sizes; a resident pipeline retains its safe OOM-recovered size, with allocator peaks in reports. A compact style anchor in SDXL encoder 2 balances detailed subject prompts. Explicit GPU smoke tests do not fall back to CPU. LoRA review stores the operator-approved reference and requires distinct source families and explicit reviewed rights for further originals.

10.4 training pilot: explicit CUDA-only UNet attention LoRA, style trigger klyvra_cel_rpg, cached latent/text embeddings on CPU and frozen encoders released before optimizer. Train/validation separated and hash audited; validation loss is numeric diagnostics only. Candidate safetensors must be explicitly selected for a visual test. Conservative guard 12 GiB free VRAM and 12 GiB RAM, not a promise all hardware fits.

10.5: reset incompatible resident pipeline before measuring cold VRAM; conservative offload RAM check. Existing alpha is preserved; opaque image matte retries ISNet when the cheap matte fails QC, and errors remain auditable. QC additionally measures low-alpha haze, visible border and fragmented foreground. Training caches VAE latents separately from text embeddings. Explicit LoRA A/B compares audited weights against base SDXL with pinned prompt, seed, sampler settings, resolution and steps; mismatched execution policies are marked non-comparable. Neither result is automatically approved.

10.6: explicit full-body framing in both CLIP encoders and positive zoom-out retry after a clipped text-only candidate. The matte pipeline cannot mask away known frame contact; reports include actual normalized margins and frame contact. Reference/ControlNet/ROI-locked requests are not reframed. Independent text-only, manually approved generated originals can be staged by sprite ID with raw and report hashes, but training rights are never inherited.

10.7: directed full-body sprite options `view=front|threequarter|side|back`,
`pose=neutral|alert|seated` for `render(..., single_character=True)`; both
encoders receive the direction within their token budgets. `generate_checked`
also accepts `guided=True` for frontal SDXL with no edit/control input. It
temporarily selects the OpenPose ControlNet model, releases incompatible weights,
and restores the original configuration on success or failure. The optional
identity image remains separate. Audit records include model and guide pixel
hash, requested direction and art-review checklist. OpenPose checkpoints are
downloaded only when explicitly requested. No full-weight OpenPose claim is
implied by the contract tests.

`Експортуй шар одягу ID` exports a reviewed opaque-pixel overlay, base,
selection, preview and hash manifest; exact alpha composite is verified.

10.8: raw opaque edge-contrast evidence survives all matte stages, including
nonuniform gradients. Long outer alpha bands and smaller secondary components
reject likely panels and inset portraits; the runtime and pretrained benchmark
share the same quality flags. User-facing generation retries composition with
targeted negative prompts, not silent cropping. Local vision review is advisory
and checks requested pose, visible limb count/joints, hands/feet and face visibility.
LoRA review and readiness recheck technical gates and source evidence; rejected
or newly invalid candidates cannot enter the dataset even after art approval.

10.9: optional original geometric composition draft, SDXL img2img, 0.78
strength by default in the checked workflow; 30 requested steps. No auxiliary
ControlNet weights are required for this mode. It logs draft pixel SHA-256,
revision and strength; raw results remain available for QC. The two benchmark
cases exercise a three-quarter neutral elf and a frontal alert herbalist.
Only the elf shares the previous seed, view, and pose; this is not a controlled
comparison of artistic quality. A portrait LoRA dataset preserves the whole
visible sprite with padded margins and uses actual SDXL size conditioning.
It is not an already trained artistic model. Real pretrained and GPU
performance must be validated separately from small synthetic network tests.

10.10: actual benchmark review of runs 50703609426 and 50704672413 found
clipping and excess background in 10.8; the 10.9 draft eliminated edge
contact but generated a featureless elf face and undersized herbalist.
The v2 draft adds minimal face landmarks and a compact alert stance, and
raises default img2img strength to .92. Draft-specific prompts no longer
request a distant figure. A conservative dominant-color test rejects large
flat areas in the upper silhouette; it does not certify face anatomy.
Re-test both previous seeds at 640x960; no pass is claimed until measured.
All four rejected candidates are recorded in the LoRA deny ledger.

## 10.11
Actual run 50885157700 produced two detailed, fully framed candidates;
neither met final art review. Compact draft conditioning prioritizes identity,
closed costume and practical boots; ground-shadow evidence blocks draft technical
approval without erasing potentially legitimate details. Bounded local head
repair uses the same SDXL img2img model only for an isolated flat head defect,
preserves alpha and all pixels outside its mask, and requires measurable
improvement and full technical QC before substituting a candidate. No anatomy
or artistic correctness is inferred from this heuristic.
Training validation now evaluates fixed seeds across checkpoints, keeps the
best trained LoRA state, and reports baseline and selected loss. A two-source
pilot is not a production style model.
Following operator feedback, the shared pose rig and geometric composition
prior target a compact adult silhouette (about 6.36 head units in neutral
standing). This is a guide, not a measured result of SDXL or a guarantee of
anatomy. The art checklist separately tracks fantasy clothing and compact
proportions; the newly proposed cartographer is on hold for style training
until its revised art direction is approved.

## 10.12
Draft matte cleanup recognizes thin, nearly uniform contact shadows on a
near-white background, reopens the formerly enclosed background between feet,
and conservatively handles detached light specks and narrow near-white side
gaps. It works only on original non-seated drafts with the isolated shadow
defect, no raw-edge evidence or identity conditioning. Changes alpha only;
retains RGB and raw generation, records hashes and removal mask in benchmark.
Ambiguous cases, matching footwear colors and clipped frames are declined;
technical pass is not semantic or artistic approval. Two actual 10.11 mattes
reprocessed locally: both now clear technical QC with intact RGB, still rejected
for art (proportions, gear and costume). A new diffusion run tests the revised
6.12-head guide and .88 strength; no claims of measured improvement before review.
