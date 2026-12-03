# NOTICE — BEN3 Background Removal

## Model identity

- Name: BEN3 Background Removal
- Plugin ID: `ai.photocraft.plugins.ben3_remove_bg`
- Version: `1.0.0`

## Provenance

- Original checkpoint: `ben3.pth`
- Repository: `PramaLLC/BEN3`
- Hugging Face revision: `7b3e49e2b12e5ea3fc18ca52a410dc9fe3e9f538`
- BEN3 source commit: `852e1a702beec9ab1d2fed2f09c9e36899f14c4e`
- DINOv3 source commit: `6876159a11b4df116f30f667f8c9888617df0751`

## Conversion

- The official BEN3 PyTorch checkpoint (`ben3.pth`) was converted to ONNX.
- The exported model uses ONNX opset 17.
- The validated input is RGB float32 `[B,3,1024,1024]`.
- The output is alpha float32 `[B,1,1024,1024]`.
- The conversion was validated against the official PyTorch implementation and the validated model
  SHA-256 is `96a68785f07b4122ff4d2c3d6d638386f7db4cd175420c1a4df6454778bf3897`.

## Artifact identity

- File: `ben3.onnx`
- Size: 477779410 bytes
- SHA-256: `96a68785f07b4122ff4d2c3d6d638386f7db4cd175420c1a4df6454778bf3897`

## Attribution

- BEN3: https://github.com/PramaLLC/BEN3
- Hugging Face: https://huggingface.co/PramaLLC/BEN3
- DINOv3: https://github.com/facebookresearch/dinov3
- DINOv3 License: https://ai.meta.com/resources/models-and-libraries/dinov3-license

**Built with DINOv3.**

The notice and license files required by the decision are shipped alongside the distribution.

## License

- BEN3 implementation and publicly released hypothesis generator: MIT, subject to applicable third-party licensing terms.
- DINOv3-derived encoder weights: DINOv3 License (canonical text, August 14, 2025).
- PhotoCraft integration: this plugin.

The model and weights are subject to the applicable licenses and conditions described in
`LICENSE-DINOv3.md` and this notice. No permission beyond the published licenses has been granted.

## Export control and use restrictions

Use of the DINOv3 materials is subject to the terms of the DINOv3 License, including applicable trade
controls and end-use restrictions. Users must comply with all applicable export-control, sanctions, and
trade restrictions.
