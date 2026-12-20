# KLYVRA 10.0 — SDXL graphics

Default configuration uses SDXL base, no optional adapters, two bounded sprite candidates,
CPU-based background matting and a technical QA report. On GPUs with limited memory the
pipeline uses CPU offload; on a recoverable CUDA error it retries once at lower resolution.
CPU-only rendering is supported but can take a long time. First generation downloads models.
No game file is changed by generation.

A user can create `%USERPROFILE%/KLYVRA-data/graphics.json`, or specify its path in
`KLYVRA_GRAPHICS_CONFIG` before launching. Restart KLYVRA after changing the configuration.
Only use compatible and authorized SDXL model weights. Example (replace placeholders):

```json
{
  "model": "stabilityai/stable-diffusion-xl-base-1.0",
  "ip_adapter": {
    "model": "h94/IP-Adapter",
    "subfolder": "sdxl_models",
    "weight_name": "ip-adapter-plus_sdxl_vit-h.safetensors",
    "image_encoder_folder": "models/image_encoder",
    "scale": 0.55
  },
  "controlnet": "<compatible SDXL ControlNet repository or local directory>",
  "controlnet_scale": 0.65,
  "lora": "D:/KLYVRA_Runtime/Models/approved_original.safetensors",
  "lora_scale": 0.8
}
```

Omit optional keys not yet configured. The IP-Adapter is used only with a reference image.
ControlNet expects an already prepared conditioning image matched to the selected ControlNet
(e.g. a pose or edge map); the app does not infer a pose map from a photo. A second attached image
is consent to use it as a control map. Optional adapter integration is not claimed GPU-verified.
The local LoRA must be a compatible safetensors file. No LoRA is bundled.

## Original training dataset

Create a local approval manifest next to your permitted source images, with entries such as:

```json
[
  {
    "path": "original/elf.png",
    "sha256": "<SHA-256 of approved image>",
    "approved": true,
    "rights": "own_original",
    "caption": "full body adult elf, original approved costume, cel shaded"
  }
]
```

Use `python lora_dataset.py approval.json training_dataset`. The tool checks paths,
file hashes, required affirmative approval, training rights, uniqueness, dimensions and captions.
It prepares PNGs and metadata.jsonl for an SDXL training tool. It does not train any weights,
does not use scraped art and does not accept generated candidates automatically. Ten unique
approved images are a minimum input check, not a claim of sufficient training quality.
