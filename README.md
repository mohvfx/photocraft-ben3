# BEN3 Background Removal — Official PhotoCraft Plugin

This is the official PhotoCraft BEN3 background removal plugin repository.

Local, high-resolution neural background removal for PhotoCraft, powered by the BEN3 segmentation model.

- Plugin ID: `ai.photocraft.plugins.ben3_remove_bg`
- Version: `1.0.0`
- Plugin type: `native_ai`
- Model input size: 1024 px

## What it does

Removes backgrounds from images - products, portraits, objects - using a locally executed neural
segmentation model. There are no cloud calls and no uploads: inference runs on the user's machine.

Two sub-actions:

- **Remove Background (Cutout)** - removes the background and hides the source layer to avoid a
  visual duplicate.
- **Create Layer Mask** - loads the alpha channel into a selection and applies a non-destructive
  layer mask on the original source layer.

## Model

- Model: `ben3.onnx`
- Format: ONNX IR 8, opset 17, fp32, single file, 1024x1024 input.
- SHA-256: `96a68785f07b4122ff4d2c3d6d638386f7db4cd175420c1a4df6454778bf3897`
- Download size: 477,779,410 bytes (455.6 MiB)

The model is distributed exclusively via Hugging Face: https://huggingface.co/mohvfx/ben3-onnx
The Companion plugin downloader fetches and verifies the model from the official Hugging Face source:
https://huggingface.co/mohvfx/ben3-onnx/resolve/d2e61d34b92b33fbe9272a3eb5742a49f95c81d0/ben3.onnx

Hugging Face is the only authoritative model source. No model binaries are hosted in this repository.

See the release notes for I/O contract, verification numbers and performance.

## PhotoCraft Companion compatibility

- PhotoCraft Companion 2.2.6 or newer (`native_ai` plugin support).
- `onnxruntime.dll` as shipped with the Companion.
- DirectML is used automatically when available; the engine falls back to CPU if a run fails.

## License and attribution

- BEN3: https://github.com/PramaLLC/BEN3 - Hugging Face: https://huggingface.co/PramaLLC/BEN3
- **Built with DINOv3**.
- DINOv3 License: `LICENSE-DINOv3.md`
- Notice: `NOTICE.md`

The BEN3 implementation and the publicly released hypothesis generator are identified as
MIT-licensed, subject to applicable third-party licensing terms.

This plugin uses a converted ONNX representation of the publicly released BEN3 checkpoint; the
conversion preserves the validated architecture and weights, and the model is distributed separately
from the plugin package.

Redistribution conditions described in `NOTICE.md` and the DINOv3 license apply; no permission
beyond the published licenses has been granted. The DINOv3 encoder weights remain subject to the
DINOv3 license and the applicable export-control and trade restrictions.

## License status

BEN3 code is MIT. The encoder weights derive from DINOv3 and remain subject to their upstream terms.
Public redistribution of the model is approved with conditions (`APPROVED WITH CONDITIONS`); the
conditions are implemented and documented in `NOTICE.md` and `LICENSE-DINOv3.md`.

## Known limitations

- CPU inference: ~10-12 s per 1024 px image on a 6-core desktop CPU.
- DirectML coverage unverified; the engine falls back to CPU if a run fails.
- The 512 px export is documentation only.
- Interactive GUI validation of the Cutout and Layer Mask actions has not been executed in this
  environment.

## Links

- [Hugging Face model repository](https://huggingface.co/mohvfx/ben3-onnx)
- [GitHub release v1.0.0](https://github.com/mohvfx/photocraft-ben3/releases/tag/v1.0.0)
- [Release notes](RELEASE_NOTES_v1.0.0.md)
- [Plugin documentation](plugin/ben3_remove_bg/README.md)
- [DINOv3 license](LICENSE-DINOv3.md)
- [Notice](NOTICE.md)
