"""Validate ben3.onnx against the official PyTorch implementation.

Gates (asserted, non-zero exit on failure):
  * raw forward parity on random input          max |diff| < 1e-4
  * full pipeline parity on a synthetic photo   mean |diff| < 1.0 (of 255)
                                                 IoU >= 0.995
  * dynamic batch: batch-of-2 matches per-sample
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw

from ben3_io import alpha_to_uint8, preprocess
from export_ben3_onnx import BEN3ONNX, build_core, sha256


def onnx_session(path: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def synthetic_photo(size: int = 768) -> Image.Image:
    """Deterministic test image: gradient sky, sun, and a foreground subject."""
    y = np.mgrid[0:size, 0:size][0].astype(np.float32) / size
    rgb = np.stack(
        [90 + 120 * (1 - y), 130 + 90 * (1 - y), 200 - 60 * y], axis=-1
    ).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, "RGB")
    d = ImageDraw.Draw(img)
    d.ellipse((0.72 * size, 0.08 * size, 0.9 * size, 0.26 * size), fill=(255, 225, 120))
    d.rounded_rectangle(
        (0.28 * size, 0.34 * size, 0.72 * size, 0.98 * size),
        radius=int(0.04 * size),
        fill=(200, 60, 70),
    )
    d.ellipse((0.4 * size, 0.18 * size, 0.6 * size, 0.42 * size), fill=(240, 200, 170))
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="ben3.pth")
    ap.add_argument("--onnx", default="ben3.onnx")
    ap.add_argument("--report", default="conversion/verification_report.json")
    args = ap.parse_args()

    sess = onnx_session(args.onnx)
    input_name = sess.get_inputs()[0].name
    size = int(sess.get_inputs()[0].shape[2])
    core = build_core(args.checkpoint)
    reference = BEN3ONNX(core).eval()

    report: dict = {"onnx": args.onnx, "onnx_sha256": sha256(args.onnx), "size": size}

    # 1. Raw parity on random input.
    rng = np.random.default_rng(0)
    x = rng.random((1, 3, size, size), dtype=np.float32)
    with torch.inference_mode():
        ref = reference(torch.from_numpy(x)).numpy()
    got = sess.run(None, {input_name: x})[0]
    raw_max = float(np.abs(ref - got).max())
    report["raw_max_abs_diff"] = raw_max
    assert raw_max < 1e-4, f"raw parity failed: {raw_max}"

    # 2. Full pipeline on a synthetic photo (official BEN3 preprocessing + postprocessing).
    from ben3 import BEN3

    api = BEN3(args.checkpoint, image_size=size, device="cpu", use_fp16=False)
    photo = synthetic_photo()
    t = time.time()
    pt_mask = api.predict_masks([photo])[0]
    pt_secs = time.time() - t

    t = time.time()
    onnx_out = sess.run(None, {input_name: preprocess(photo, size)})[0]
    onnx_secs = time.time() - t
    onnx_mask = alpha_to_uint8(torch.from_numpy(onnx_out), (photo.height, photo.width))[0]

    diff = np.abs(pt_mask.astype(np.int16) - onnx_mask.astype(np.int16))
    mean_diff, max_diff = float(diff.mean()), int(diff.max())
    pt_bin, onnx_bin = pt_mask >= 128, onnx_mask >= 128
    iou = float((pt_bin & onnx_bin).sum() / max(1, (pt_bin | onnx_bin).sum()))
    report.update(
        mean_abs_diff_0_255=mean_diff,
        max_abs_diff_0_255=max_diff,
        mask_iou=iou,
        foreground_fraction_pt=float(pt_bin.mean()),
        pytorch_seconds=pt_secs,
        onnx_seconds=onnx_secs,
    )
    assert mean_diff < 1.0, f"pipeline mean diff too high: {mean_diff}"
    assert iou >= 0.995, f"mask IoU too low: {iou}"

    # 3. Dynamic batch.
    x2 = rng.random((2, 3, size, size), dtype=np.float32)
    batched = sess.run(None, {input_name: x2})[0]
    singles = np.concatenate(
        [sess.run(None, {input_name: x2[i: i + 1]})[0] for i in range(2)]
    )
    batch_max = float(np.abs(batched - singles).max())
    report["batch_consistency_max_abs_diff"] = batch_max
    assert batch_max < 1e-6, f"dynamic batch mismatch: {batch_max}"

    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
