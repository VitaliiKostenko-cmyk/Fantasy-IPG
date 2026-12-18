# KLYVRA graphics development — first SDXL iteration

This branch changes generation only. No UI, game mechanics or installed character art has been modified.
Default family: SDXL. SD 1.5 is opt-in for low-memory machines. Existing `LocalEngine.generate(prompt, status)`
and `GraphicsEngine.edit(engine, reference, prompt, status, strength)` calls still work.
A single pipeline is retained for identical jobs; switching modes/adapters releases it before loading another.
A CUDA OOM retries with model offload then sequential offload; a driver error quarantines CUDA and optionally
uses CPU. CPU fallback can take a long time. Restart the program after a driver error to retry CUDA.

## Windows Python environment
Use the existing KLYVRA Python 3.12 venv. Install the updated requirements with its Python:
`python -m pip install -r requirements.txt` (old installations need PEFT for LoRA).
PyTorch 2.6 and Diffusers 0.32.2 remain the existing runtime target. First use of SDXL and optional adapters
downloads weights into the existing HF_HOME cache (several GB); cache on D: is retained when launched via the installer.
Use only checkpoints and adapters you have permission to use, from trusted locations. No supplied commercial game assets
are included or used for training.

Environment variables (set before starting):
- KLYVRA_GRAPHICS_FAMILY: sdxl (default) or sd15
- KLYVRA_GRAPHICS_MODEL: optional compatible Diffusers directory/repository ID; not a single checkpoint file
- KLYVRA_GRAPHICS_LORA: optional local safetensors file matching the chosen family; not supplied or trained here
- KLYVRA_GRAPHICS_CONTROL: optional matching ControlNet repository/directory (default: Canny)
- KLYVRA_GRAPHICS_CPU_FALLBACK: 1 (default) or 0 (stop after CUDA retries)
- KLYVRA_GRAPHICS_OUTPUT: optional image output directory
- HF_HUB_OFFLINE=1: require cached model/adapter files

## Programmatic use (no new UI yet)
```python
from local_engine import LocalEngine
from graphics_engine import GraphicsEngine
engine = LocalEngine()
path = engine.generate("original adult elf ranger, opaque travel outfit", print, seed=42)
# White mask pixels are editable, black stays byte-for-byte unchanged.
candidate = GraphicsEngine("game").edit(
    engine, "reference.png", "embroidered blue coat", print,
    strength=.55, mask="mask.png", seed=42,
    identity="identity_reference.png", control="aligned_canny_map.png",
)
print(engine.last_run, engine.diagnostics())
```
Control map is a precomputed image aligned with the reference; pose extraction is not included.
IP-Adapter is opt-in by passing identity. It is a visual conditioning mechanism, not a guarantee of identical faces.
The alpha silhouette of reference edits is retained by default (set preserve_alpha=False to permit changes);
masked edits composite the original pixels outside the mask. New text-to-image results have no automatic alpha matte;
the existing remove-background tool can be used. Style prompt is a generic original RPG sprite direction,
not a trained style. To generate non-sprite artwork, pass sprite=False to generate/render.

## Tests
`python -m unittest -v test_graphics_generation test_diffusers_contract`
Offline tests cover routing, retry policy, cache, seeds, masks, alpha and file output using fake diffusion.
The separate contract test inspects actual installed Diffusers APIs without weights; CI requires Diffusers.
Neither confirms real GPU inference, trained style, output anatomy or speed. A real image benchmark on the
target Windows GPU and authorized original art dataset are the next milestones.

## Reproducible comparison and dataset preparation
Run `python graphics_benchmark.py benchmark_original_sprites.json results-folder` on the target PC.
It records seed, model, actual inference settings, elapsed time (including cold model load),
device and recovery information, PNG candidates and a comparison contact sheet.
An explicit size is held constant on retries rather than silently reduced. It does not score anatomy
or facial similarity from pixel distances. Use the manual 0–5 rubric in sprite_quality.py and annotate
standing landmarks for rough proportions. A failed generation remains a failed row, not a placeholder.
The tiny SDXL CI test executes actual PyTorch denoising and inpainting with synthetic random weights
and a tiny PEFT adapter; it cannot assess artistic quality. The optional CPU pretrained smoke uses
actual SD 1.5 weights, one seed and reduced inference steps, not a fair artistic benchmark. Run the
full two-model manifest on the target GPU with sufficient RAM, VRAM and disk space.

Layer export: call `sprite_layers.export_layers(source, {"coat": "coat-mask.png"}, output_folder)`.
Masks must be aligned, binary and mutually exclusive. The residual layer retains uncovered visible
pixels; recomposition does not create hidden areas. Do not treat extracted layers as completed
independently changeable outfits without additional original art.

For LoRA, create a JSON list near authorized images:
```json
[{"file":"my-original-sprite.png","caption":"original fantasy sprite, cel-shading, adult elf, coat",
  "group":"elf_design_A","rights":"owned","permission_note":"My own original artwork"}]
```
Use multiple independent groups and authorized images (the example itself is not enough).
`python lora_dataset.py manifest.json dataset-folder` creates train and validation ImageFolder
directories, captions, checksums and an audit manifest. It rejects unknown permissions,
duplicate pixels, too-small images and paths outside the source folder. Group split avoids putting
the same design in training and validation. Do not use unlicensed third-party game assets.
The standard Diffusers 0.32.2 SDXL LoRA trainer can use the prepared `train` directory via
`--train_data_dir`; install its official example requirements in a separate training venv.
A trained LoRA checkpoint is not included. Use the validation set for independent human review.

## Proportion-guided generation and LoRA launch plan
`python pose_guides.py my-pose-test --prompt "original adult elf scout, opaque purple travel outfit"`
creates three original COCO-style colored skeleton maps (neutral, alert, seated) with equal projected
limb lengths, an SDXL OpenPose ControlNet manifest, and a rig JSON. Optionally pass
`--identity original-approved.png` (authorized original character reference) and/or
`--lora my-trained-style.safetensors`. Then run:
`python graphics_benchmark.py my-pose-test/manifest.json my-pose-results`.
The maps are synthetic 2D guides, not pose detection or verified character anatomy. The model may
ignore or misinterpret a guide, and exact character identity still needs manual validation.

`python lora_train_plan.py dataset-folder path/to/train_text_to_image_lora_sdxl.py new-checkpoint-dir`
checks the dataset audit, permission records, dimensions and split before printing an actual command
for the reviewed Diffusers 0.32.2 trainer. It does not auto-download or run the trainer.
The real tiny-model CI test now performs an optimizer step on synthetic noise, exports a
safetensors LoRA adapter and reloads it for inference. This proves the mechanics only, not learned art.

The optional `benchmark_sdxl_cpu.json` is a real SDXL base smoke case with experimental
CPU bfloat16 loading to reduce memory pressure. This is not the production quality benchmark;
CPU support, disk capacity and memory vary. Default CPU precision remains float32.


## Reviewed original-art LoRA input

After a benchmark, manually score the candidate PNGs. Record decisions in a separate
JSON array (not automatic model scores). Each approved record uses the exact image
filename and SHA-256, a reviewer, rights and permission note, character group,
descriptive caption, six integer scores from the sprite rubric, nine integer
art_scores from lora_review.ART_DIMENSIONS, and decision "approved".
Use "rejected" for failed candidates. Generate a manifest with:

    python lora_review.py output/results.json approvals.json output/approved_manifest.json
    python lora_dataset.py output/approved_manifest.json dataset --resolution 1024

The tool refuses altered images, missing rights, failed reviews and mixed profiles.
Training and validation groups remain disjoint. Captions and prepared file hashes
are checked again by lora_train_plan.py. These checks are not evidence of visual
quality or verified legal rights: the reviewer supplies those attestations.
No artistic LoRA trained or approved training corpus included.
Full pretrained jobs are independent of subsequent ordinary CI pushes, so a quick
test run cannot cancel a long-running model download/inference.


## Matched LoRA validation and pending reviews

To compare a local trained LoRA against the base model in the three original pose
guides, with the same seed and parameters:

    python pose_guides.py evaluation --prompt "Original adult courier in opaque travel clothing" --lora path/to/adapter.safetensors --compare-lora
    python graphics_benchmark.py evaluation/manifest.json evaluation_results

This generates the same three cases for the base model and adapter weights
0.5, 0.8 and 1.0. The comparison is not a visual quality verdict; inspect the
results manually. A pose guide is conditioning rather than an anatomy guarantee.
Start the human review without filling in invented scores:

    python lora_review.py evaluation_results/results.json evaluation_results/reviews.json --template

The initial review decisions are pending; none authorizes training. A benchmark
also writes progress.json atomically before inference and at progress callbacks.
If CI inference hits its step timeout, the job has remaining time to upload the
progress record and any completed candidates. No GPU speed or style claim
follows from these changes.

## Full SDXL CPU timeout diagnosis (run 50300125689)

The official SDXL weights downloaded in around 20 seconds and the pipeline
components loaded. The process reached 0/12 denoising iterations but never
finished iteration one before the 40-minute job limit. No PNG was produced.
The logs do not establish whether the bottleneck was BF16 emulation, paging,
or CPU compute. The prior attempt is a failed smoke, not a visual benchmark.

The shortened CPU smoke now probes available RAM, native BF16 flags and a
small matrix operation before downloading the full model. A conservative
memory budget rejects unsuitable hosts instead of repeating a long timeout.
The 256x384 / 4-step test only checks full-weight inference; it cannot establish
production visual quality. Its diagnostic JSON is uploaded even if generation
fails. FP16 is a checkpoint storage variant, not the CPU computation dtype.

For artistic review use a CUDA-capable workstation (not the CI CPU smoke),
with the existing original benchmark manifest. Compare the actual PNGs rather
than treating model loading, automated tests or 4-step smoke as art acceptance.

## Actual SDXL output (run 50325740117)

Artifact 17240211618, PNG sdxl_cpu_smoke_original_dark_elf_42.png.
SHA-256 d90de2f95f6fa98a0bb6cc127b4ac0ffc4b68f43f6deb5fb839259b84c7753e4.
CPU BF16, 256x384, seed 42, 4 steps, 68.435 s including model loading;
denoising itself took about 14 s. Hardware probe reported 14.21 GiB available
RAM, BF16 hardware flag, torch 2.6.0+cpu, no CUDA.
The PNG shows abstract black, white, purple and red blocks, no identifiable
character, anatomy, clothing or pose. No transparent background. **Rejected**
for artistic use and LoRA training. This is only successful execution of the
full-weight pipeline, not successful character artwork.

Next experiment: 640x960, 24 steps, DPM++ 2M Karras, CFG 5.5, seed 42.
This changes multiple variables to obtain a useful candidate rather than
claiming a controlled causal comparison. The original SDXL smoke stays
separate. Neither the four-step failure nor a successful next render alone
proves artistic style fidelity. A GPU-enabled quality trial remains needed.

## Numerical diagnostics and training isolation

Each inference reports a loading duration, pipeline inference duration and
time after the final denoising callback (which includes decoding and other
postprocessing). The callback checks the absolute maximum latent value;
NaN or infinity raises an explicit exception before an invalid PNG can be
accepted. A finite tensor is not evidence of recognizable or high-quality art.
CI benchmark purposes distinguish smoke from art candidates. Smoke images
are excluded from the LoRA review template and cannot be approved into the
artistic training manifest. This includes the known legacy SDXL CPU smoke
and SD 1.5 CPU smoke profile identifiers.

## Actual quality trial (run 50326605238)

Artifact 17238848969: sdxl_quality_original_dark_elf_42.png,
SHA-256 c8e2d97899ff673ff069cf35cd8b9974ea7d99c0731ec965e07ad4466c449d43.
640x960, 24 steps, DPM++ 2M Karras, CFG 5.5, seed 42, CPU BF16,
200.725 seconds including model loading. The output is recognizable original
elf character art with strong outlines and relatively flat colors. The image
contains two views (front/back) rather than a single sprite; the front face
has pale skin, white hair is not a convincing ponytail, the outfit is armor-like,
hands are simplified, and the background is opaque. It is not approved for
production art or training. The next trial explicitly requests a single figure,
centered head-to-feet framing, dark plum-brown skin and a neutral 3/4 pose.
The single-character constraint is opt-in to preserve intentional multi-view
character sheets. The next result must still be visually reviewed.

## Transparent sprite candidate preparation

`python sprite_matte.py input.png output.png --tolerance 28` writes a new
RGBA candidate and checksum-bound .matte.json report. It removes only
border-connected pixels near the median border color, retains enclosed
light-colored details and rejects nonuniform backgrounds. The report
includes a downsampled estimate of substantial disconnected regions,
not a person count. Hard alpha boundaries and any missing edge details
must be visually reviewed. Setting `"matte": true` on a benchmark case
creates this derivative alongside the untouched generated PNG; ambiguity
is recorded as matte_error without pretending the source failed inference.
No automatic sprite installation or LoRA approval occurs.

On the previously reviewed 640x960 two-view artifact (run 50326605238),
the candidate had 41.629% transparent pixels, two substantial disconnected
regions and foreground touching the bottom edge. This agrees with the
visual rejection of the two-view artwork; it does not make the source
acceptable for training.

## Single-character trial (run 50327772302)

Artifact 17241308864: 640x960, seed 42, 24 steps DPM++ 2M Karras, CFG 5.5,
CPU BF16, 599.042 seconds including load; all 24 latent checks finite.
SHA-256 b69580c1117de069da3909a7bf238147ab950dd84d77ec0ac84c9f619e4fcb99.
The new result depicts one dark-skinned elf in opaque clothing. It has
dark rather than silver hair, simplified hands, an ornamental card frame
and landscape. Reject for art and training: it is not an isolated sprite.
Matte removed only the outer 17.501% of the canvas, retaining the card.
The new rectangular silhouette heuristic flags possible_framed_scene
and layout refuses this result. It is not a semantic person detector.
Single-character conditioning now prioritizes a solid background and
negates cards, borders and scenery; artistic improvement remains unverified.

Optional layout=true requires matte=true. A separate transparent candidate
is aligned to a 640x960 canvas with 32 px margin and 912 px baseline.
It preserves aspect ratio, refuses possible panels, touching foreground
and multiple significant alpha regions. Explicit ROI selection is available
through sprite_layout.py --crop x0 y0 x1 y1; no reconstruction occurs.
Neither a successful layout nor a matte constitutes approval.

## Run 50330301047 and training-candidate isolation

The initial quality trial stopped at CPU preflight: 14.2 GiB available,
no native BF16, no CUDA. All 50 CI tests passed, but the 332-byte artifact
contained diagnostics rather than an image. A failed-job rerun was requested;
its preflight succeeded. Do not lower the conservative memory limits or
treat runner availability as an inference failure.
 
For complex backgrounds, use an explicitly drawn/segmented mask:
`python sprite_matte.py source.png subject.png --mask subject_mask.png`.
The mask must match the opaque RGB source, include black and white pixels,
and represent foreground as white. Intermediate alpha is retained, original
RGB is unchanged; the mask hash is recorded. This does not infer anatomy,
and the operator must inspect foreground edges and remaining background.

Benchmark results now record requested matte/layout stages. Review templates
select the last valid derivative, not the raw image, for approved training.
Missing stages, postprocessing errors, warning flags, multiple substantial
regions, rectangle-like silhouettes and broken SHA-256 derivations block
acceptance. Review and training hashes bind to the selected output, with
raw-image provenance retained. Manual visual scores and rights declarations
are still required, including for original externally created examples.
Legacy results without postprocessing metadata require manual inspection.
The previously rejected card scene (run 50327772302) is not a training sample.
No new original artistic training weights produced or third-party artwork
imported in this phase.

### Original artwork intake

For selected project-owned or explicitly ML-licensed artwork outside the
benchmark, `original_lora_intake.py draft ROOT ROOT/review.json example.png`
records exact SHA-256, technical status and blank approval/rights scores.
`original_lora_intake.py approve ROOT/review.json ROOT/manifest.json`
requires explicit approval, origin, rights, reviewer, group, caption and
passing art review. It requires an isolated transparent subject, rejects
changed bytes and duplicates, and validates group-separated dataset
eligibility. No automatic import from game archives. The source origin
is preserved in the dataset audit. A one-image draft is not a trainable
dataset and will not pass the minimum two-character-group gate.
