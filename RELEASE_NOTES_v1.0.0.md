# BEN3 Background Removal ONNX 1024 — v1.0.0

## Identity

- Plugin: BEN3 Background Removal
- Plugin ID: `ai.photocraft.plugins.ben3_remove_bg`
- Version: `1.0.0`
- Plugin type: `native_ai`

## PhotoCraft Companion compatibility

- PhotoCraft Companion 2.2.6 or newer.

## Features

- **Remove Background (Cutout)** — removes the background and hides the source layer to avoid a
  visual duplicate.
- **Create Layer Mask** — loads the alpha channel into a selection and applies a non-destructive
  layer mask on the original source layer.

## Model

- File: `ben3.onnx`
- Size: 477779410 bytes (455.6 MiB)
- SHA-256: `96a68785f07b4122ff4d2c3d6d638386f7db4cd175420c1a4df6454778bf3897`
- Format: ONNX IR 8, opset 17, fp32, single file, no external data
- Download: https://huggingface.co/mohvfx/ben3-onnx/resolve/d2e61d34b92b33fbe9272a3eb5742a49f95c81d0/ben3.onnx

## Attribution and license

- BEN3 © Prama LLC. The BEN3 implementation and publicly released hypothesis generator are identified
  as MIT-licensed, subject to applicable third-party licensing terms.
- This plugin uses a converted ONNX representation of the publicly released BEN3 checkpoint; the
  conversion preserves the validated architecture and weights, and the model is distributed separately
  from the plugin package.
- **Built with DINOv3**.
- DINOv3 License: `LICENSE-DINOv3.md` (canonical DINOv3 License, August 14, 2025).
- NOTICE: `NOTICE.md`.
- Provenance: `ben3.pth`, `PramaLLC/BEN3`, HF revision `7b3e49e2b12e5ea3fc18ca52a410dc9fe3e9f538`.

## Verification

- ONNX vs official PyTorch checkpoint: raw forward max abs diff 1.69e-06; uint8 mask differing pixels 0;
  mask IoU 1.000; batch-of-2 consistency 0.0; re-exports at 224² and 512² IoU 1.000.
- Host pipeline parity: 768×768 mean alpha diff 0.125 / IoU 0.99940; 1600×1200 mean alpha diff 0.045 / IoU 0.99988.

## Known limitations

- CPU inference ≈10–12 s per 1024² image.
- DirectML coverage unverified; the engine falls back to CPU on failure.
- The 512² export is documentation only.
- Interactive GUI validation of the Cutout and Layer Mask buttons has not been executed in this
  environment.

## Export control and use restrictions

Use of the DINOv3 materials is subject to the DINOv3 License and applicable export-control, sanctions,
and trade restrictions.

## License status

Public redistribution is approved with conditions (`APPROVED WITH CONDITIONS`). The conditions are:
supply the DINOv3 License with the weights, display "Built with DINOv3", attribute BEN3, create a notice,
and state export-control restrictions. The GitHub release `v1.0.0` remains a draft until the owner gives
an explicit publication instruction.
