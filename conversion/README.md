# BEN3 → ONNX conversion

Reproducible export of the open BEN3 generator (`PramaLLC/BEN3`, checkpoint
`ben3.pth`) to `ben3.onnx`, plus a parity harness against the official PyTorch
code. This environment is independent of PhotoCraft.

## Contract

| | |
|---|---|
| input `image` | `float32 [batch, 3, 1024, 1024]`, RGB in `[0,1]` (ImageNet normalization is inside the graph) |
| output `mask` | `float32 [batch, 1, 1024, 1024]`, alpha in `[0,1]`, best of the 3 hypotheses |
| opset / IR | 17 / 8, fp32, no control flow |
| spatial size | fixed at export time (1024 default); batch is dynamic |

The app resizes its image to 1024×1024 (cv2 `INTER_LANCZOS4` matches BEN3), feeds
the tensor, then bilinearly resizes the mask back to the source size.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r conversion\requirements.txt
```

`transformers` is pinned to 4.56.2 on purpose (see `REPORT.md`, Phase 0).

## Export

```powershell
python conversion\export_ben3_onnx.py --checkpoint ben3.pth --output ben3.onnx --size 1024
```

Writes `ben3.onnx` and `ben3.export.json` (hashes, opset, size). Re-run with a
different `--size` to get a smaller/faster graph; the size is baked in.

## Validate

```powershell
python conversion\verify_ben3_onnx.py --checkpoint ben3.pth --onnx ben3.onnx
```

Asserts raw parity (<1e-4), end-to-end mask parity (mean <1/255, IoU ≥ 0.995)
and dynamic-batch consistency, then writes `conversion/verification_report.json`.

## Try an image

```powershell
python conversion\run_onnx_example.py --input photo.jpg --output out
```

Produces `out_foreground.png` (RGBA) and `out_mask.png`.

## Files

- `export_ben3_onnx.py` – model wrapper + ONNX export + graph finalization
- `verify_ben3_onnx.py` – PyTorch vs ONNX parity gates
- `ben3_io.py` – preprocessing / mask postprocessing shared by both
- `run_onnx_example.py` – minimal inference runner
- `requirements.txt`, `verification_report.json`
