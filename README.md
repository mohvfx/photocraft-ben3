# BEN3 Background Removal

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

## PhotoCraft Companion compatibility

- PhotoCraft Companion 2.2.6 or newer (`native_ai` plugin support).
- `onnxruntime.dll` as shipped with the Companion.
- DirectML is used automatically when available; the engine falls back to CPU if a run fails.

## Model

- File: `ben3.onnx`
- Size: 477,779,410 bytes (455.6 MiB)
- SHA-256: `96a68785f07b4122ff4d2c3d6d638386f7db4cd175420c1a4df6454778bf3897`
- Format: ONNX IR 8, opset 17, fp32, single file, no external data
- Download: <https://github.com/mohvfx/photocraft-ben3/releases/download/v1.0.0/ben3.onnx>

The download button in the Plugin Manager fetches the file into `plugins/ben3_remove_bg/models/` and
verifies the SHA-256 above; the file can also be placed there manually.

## Installation

- Install the plugin through the PhotoCraft Companion plugin manager, or
- Download the `ben3_remove_bg.pcpl` package from the
  [v1.0.0 release](https://github.com/mohvfx/photocraft-ben3/releases/tag/v1.0.0) and install it via
  the Companion plugin package installer.

See the [v1.0.0 release](https://github.com/mohvfx/photocraft-ben3/releases/tag/v1.0.0) for assets
and the [release notes](RELEASE_NOTES_v1.0.0.md).

## License and attribution

- BEN3: <https://github.com/PramaLLC/BEN3> - Hugging Face: <https://huggingface.co/PramaLLC/BEN3>
- **Built with DINOv3**.
- DINOv3 License: [`LICENSE-DINOv3.md`](LICENSE-DINOv3.md)
- Notice: [`NOTICE.md`](NOTICE.md)

The BEN3 implementation and the publicly released hypothesis generator are identified as
MIT-licensed, subject to applicable third-party licensing terms.

This plugin uses a converted ONNX representation of the publicly released BEN3 checkpoint; the
conversion preserves the validated architecture and weights, and the model is distributed separately
from the plugin package.

Redistribution conditions described in [`NOTICE.md`](NOTICE.md) and the DINOv3 license apply; no
permission beyond the published licenses has been granted. The DINOv3 encoder weights remain subject
to the DINOv3 license and the applicable export-control and trade restrictions.

Public redistribution of the model is approved with conditions (`APPROVED WITH CONDITIONS`).

## Known limitations

- CPU inference: ~10-12 s per 1024 px image on a 6-core desktop CPU.
- DirectML coverage unverified; the engine falls back to CPU if a run fails.
- The 512 px export is documentation only.
- Interactive GUI validation of the Cutout and Layer Mask actions has not been executed in this
  environment.

## Links

- [GitHub release v1.0.0](https://github.com/mohvfx/photocraft-ben3/releases/tag/v1.0.0)
- [Release notes](RELEASE_NOTES_v1.0.0.md)
- [Plugin documentation](plugin/ben3_remove_bg/README.md)
- [DINOv3 license](LICENSE-DINOv3.md)
- [Notice](NOTICE.md)
