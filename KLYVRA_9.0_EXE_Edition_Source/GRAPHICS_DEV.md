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
