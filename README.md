# BEN3 Background Removal

Local, high-resolution neural background removal for PhotoCraft using the BEN3 segmentation
model (1024 px) via ONNX Runtime. No cloud calls, no uploads — inference runs on your machine.

## Use Cases

- Cut out products, portraits and objects from busy backgrounds at high resolution.
- Create a non-destructive layer mask instead of deleting pixels (use the "Create Layer Mask" sub-action).
- Prepare e-commerce or catalogue images with clean alpha edges.

## How It Works

The active layer is resized to 1024×1024, normalized to 0–1, and passed through a single ONNX
graph that outputs a soft alpha mask. The mask is resized back to the document and applied as an
alpha cutout (or loaded as a layer mask). Batch size is dynamic; inference processes one layer per run.

Ce plugin ne fonctionne pas avec le PhotoCraft Companion d'origine (v2.2.6 standard). Vous devez impérativement utiliser le Companion modifié qui inclut le support de AiTask::FaceRestoration.

    Dépôt du Companion modifié : https://github.com/mohvfx/photocraft-companion-ai-plugins
## Model Weights

- File: `ben3.onnx`
- Size: 456 MiB (477,779,410 bytes), fp32, opset 17, single file (no external data).
- SHA-256: `96a68785f07b4122ff4d2c3d6d638386f7db4cd175420c1a4df6454778bf3897`
- Download: https://huggingface.co/mohvfx/ben3-onnx/resolve/d2e61d34b92b33fbe9272a3eb5742a49f95c81d0/ben3.onnx

The download button in Plugin Manager fetches the file into `plugins/ben3_remove_bg/models/` and
verifies the SHA-256. You can also place `ben3.onnx` there manually.

The model is hosted exclusively on Hugging Face: https://huggingface.co/mohvfx/ben3-onnx

## Performance

- 1024 px on CPU: ~10–12 s per image on a 6-core desktop CPU (i7-8700 class).

## Requirements

- PhotoCraft Companion 2.2.6 or newer (native AI plugin support).
- `onnxruntime.dll` as shipped with the Companion.
- DirectML is used automatically when available; the engine falls back to CPU if a run fails.

## License and Attribution

- BEN3: https://github.com/PramaLLC/BEN3
- Hugging Face: https://huggingface.co/PramaLLC/BEN3
- **Built with DINOv3.**
- DINOv3 License: `LICENSE-DINOv3.md`
- Notice: `NOTICE.md`

The BEN3 implementation and publicly released hypothesis generator are identified as MIT-licensed,
subject to applicable third-party licensing terms.

The DINOv3 encoder weights remain subject to the DINOv3 license and the applicable export-control
and trade restrictions.

Redistribution conditions described in `NOTICE.md` and the DINOv3 license apply; no permission
beyond the published licenses has been granted.
